"""Action-conditioned meshability risk prediction for plan4."""

from collections import deque
from pathlib import Path

import numpy as np
import torch as th
from torch import nn
from stable_baselines3.common.callbacks import BaseCallback


class MeshabilityRiskHead(nn.Module):
    """Predict whether an action will lead to failure within a fixed horizon."""

    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super().__init__()
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.hidden_dim = int(hidden_dim)
        self.state_encoder = nn.Sequential(
            nn.LayerNorm(self.state_dim),
            nn.Linear(self.state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.action_encoder = nn.Sequential(
            nn.Linear(self.action_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU(),
        )
        self.risk_mlp = nn.Sequential(
            nn.Linear(hidden_dim + 32, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, states, actions):
        state_latent = self.state_encoder(states)
        action_latent = self.action_encoder(actions)
        return self.risk_mlp(th.cat([state_latent, action_latent], dim=-1))

    def probabilities(self, states, actions):
        return th.sigmoid(self(states, actions))

    def save(self, path, horizon=20):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        th.save({
            "state_dict": self.state_dict(),
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "hidden_dim": self.hidden_dim,
            "horizon": int(horizon),
        }, path)

    @classmethod
    def load(cls, path, device="cpu"):
        checkpoint = th.load(path, map_location=device)
        model = cls(
            checkpoint["state_dim"],
            checkpoint["action_dim"],
            checkpoint.get("hidden_dim", 128),
        )
        model.load_state_dict(checkpoint["state_dict"])
        model.to(device)
        model.eval()
        return model, checkpoint.get("horizon", 20)


class RiskReplayBuffer:
    """Small balanced replay buffer dedicated to risk supervision."""

    def __init__(self, capacity=200000):
        self.samples = deque(maxlen=int(capacity))

    def __len__(self):
        return len(self.samples)

    def add_episode(self, trajectory, horizon=20):
        failures = [bool(item["failure_event"]) for item in trajectory]
        for index, transition in enumerate(trajectory):
            stop = min(index + int(horizon), len(trajectory))
            label = float(any(failures[index:stop]))
            self.samples.append((
                np.asarray(transition["state"], dtype=np.float32),
                np.asarray(transition["action"], dtype=np.float32),
                label,
            ))

    def sample(self, batch_size):
        samples = list(self.samples)
        positive = [item for item in samples if item[2] > 0.5]
        negative = [item for item in samples if item[2] <= 0.5]
        half = int(batch_size) // 2

        if positive and negative:
            pos_indices = np.random.randint(0, len(positive), size=half)
            neg_indices = np.random.randint(0, len(negative), size=int(batch_size) - half)
            batch = [positive[i] for i in pos_indices]
            batch.extend(negative[i] for i in neg_indices)
            np.random.shuffle(batch)
        else:
            indices = np.random.randint(0, len(samples), size=int(batch_size))
            batch = [samples[i] for i in indices]

        states, actions, labels = zip(*batch)
        return (
            np.stack(states),
            np.stack(actions),
            np.asarray(labels, dtype=np.float32).reshape(-1, 1),
        )


class MeshabilityRiskCallback(BaseCallback):
    """Backfill episode labels and train the risk head beside SAC."""

    def __init__(
        self,
        risk_head,
        save_path,
        horizon=20,
        buffer_capacity=200000,
        warmup_samples=5000,
        batch_size=256,
        train_freq=100,
        gradient_steps=1,
        learning_rate=3e-4,
        positive_weight=5.0,
        verbose=0,
    ):
        super().__init__(verbose)
        self.risk_head = risk_head
        self.save_path = Path(save_path)
        self.horizon = int(horizon)
        self.risk_buffer = RiskReplayBuffer(buffer_capacity)
        self.warmup_samples = int(warmup_samples)
        self.batch_size = int(batch_size)
        self.train_freq = int(train_freq)
        self.gradient_steps = int(gradient_steps)
        self.positive_weight = float(positive_weight)
        self.optimizer = th.optim.Adam(self.risk_head.parameters(), lr=learning_rate)
        self.episode_trajectories = None
        self.last_loss = None

    def _on_training_start(self):
        self.risk_head.to(self.model.device)
        self.episode_trajectories = [[] for _ in range(self.training_env.num_envs)]

    def _on_step(self):
        states = np.asarray(self.model._last_obs)
        actions = np.asarray(self.locals["action"])
        dones = np.asarray(self.locals["done"])
        infos = self.locals["infos"]

        for env_index in range(len(dones)):
            info = infos[env_index]
            terminal_failure = bool(dones[env_index] and not info.get("is_complete", False))
            self.episode_trajectories[env_index].append({
                "state": states[env_index].copy(),
                "action": actions[env_index].copy(),
                "failure_event": bool(info.get("action_failed", False) or terminal_failure),
            })
            if dones[env_index]:
                self.risk_buffer.add_episode(
                    self.episode_trajectories[env_index],
                    horizon=self.horizon,
                )
                self.episode_trajectories[env_index] = []

        if (
            len(self.risk_buffer) >= max(self.warmup_samples, self.batch_size)
            and self.num_timesteps % self.train_freq == 0
        ):
            self.last_loss = self._train_risk_head()
            self.logger.record("train/risk_loss", self.last_loss)
            self.logger.record("train/risk_buffer_size", len(self.risk_buffer))
        return True

    def _train_risk_head(self):
        self.risk_head.train()
        losses = []
        pos_weight = th.tensor([self.positive_weight], device=self.model.device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        for _ in range(self.gradient_steps):
            states, actions, labels = self.risk_buffer.sample(self.batch_size)
            states = th.as_tensor(states, device=self.model.device)
            actions = th.as_tensor(actions, device=self.model.device)
            labels = th.as_tensor(labels, device=self.model.device)
            loss = criterion(self.risk_head(states, actions), labels)

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.risk_head.parameters(), max_norm=5.0)
            self.optimizer.step()
            losses.append(float(loss.detach().cpu()))

        self.risk_head.eval()
        return float(np.mean(losses))

    def _on_training_end(self):
        self.risk_head.save(self.save_path, horizon=self.horizon)


class RiskAwareActionSelector:
    """Select a geometrically valid, high-Q, low-risk SAC candidate."""

    def __init__(
        self,
        model,
        risk_head,
        env,
        candidate_count=16,
        risk_threshold=0.5,
        risk_weight=0.5,
        geometry_weight=0.1,
    ):
        self.model = model
        self.risk_head = risk_head.to(model.device).eval()
        self.env = env
        self.candidate_count = int(candidate_count)
        self.risk_threshold = float(risk_threshold)
        self.risk_weight = float(risk_weight)
        self.geometry_weight = float(geometry_weight)

    def select(self, observation):
        observation = np.asarray(observation, dtype=np.float32)
        batched_observation = np.repeat(
            observation.reshape(1, -1),
            self.candidate_count,
            axis=0,
        )
        candidates, _ = self.model.predict(batched_observation, deterministic=False)
        candidates = np.asarray(candidates, dtype=np.float32)

        previews = [self.env.preview_action(action) for action in candidates]
        valid = np.asarray([item["valid"] for item in previews], dtype=bool)
        geometry = np.asarray([item["quality"] for item in previews], dtype=np.float32)

        with th.no_grad():
            obs_tensor = th.as_tensor(batched_observation, device=self.model.device)
            action_tensor = th.as_tensor(candidates, device=self.model.device)
            risks = self.risk_head.probabilities(obs_tensor, action_tensor).squeeze(-1)

            scaled_actions = self.model.policy.scale_action(candidates)
            scaled_action_tensor = th.as_tensor(scaled_actions, device=self.model.device)
            q_values = self.model.critic(obs_tensor, scaled_action_tensor)
            q_values = th.min(th.cat(q_values, dim=1), dim=1).values

            eps = 1e-6
            risk_logits = th.logit(risks.clamp(eps, 1.0 - eps))
            scores = (
                q_values
                - self.risk_weight * risk_logits
                + self.geometry_weight * th.as_tensor(geometry, device=self.model.device)
            )

        risks_np = risks.cpu().numpy()
        scores_np = scores.cpu().numpy()
        safe = valid & (risks_np <= self.risk_threshold)
        pool = np.flatnonzero(safe)
        if pool.size == 0:
            pool = np.flatnonzero(valid)
        if pool.size == 0:
            pool = np.arange(len(candidates))

        selected = int(pool[np.argmax(scores_np[pool])])
        diagnostics = {
            "risk": float(risks_np[selected]),
            "q_value": float(q_values[selected].cpu()),
            "geometry_quality": float(geometry[selected]),
            "valid_candidates": int(valid.sum()),
            "safe_candidates": int(safe.sum()),
        }
        return candidates[selected], diagnostics
