"""Train plan4: joint state SAC plus an action-conditioned risk head."""

from pathlib import Path
import configparser
import importlib.util
import sys

import torch as th
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import CallbackList, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

PLAN_DIR = Path(__file__).resolve().parent
REPO_ROOT = PLAN_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(PLAN_DIR) not in sys.path:
    sys.path.insert(0, str(PLAN_DIR))

from meshability_risk import MeshabilityRiskCallback, MeshabilityRiskHead


def load_plan_environment():
    spec = importlib.util.spec_from_file_location(
        "plan_boundary_env",
        PLAN_DIR / "boundary_env.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.BoudaryEnv, module.read_polygon


BoudaryEnv, read_polygon = load_plan_environment()

config = configparser.ConfigParser()
config.read(REPO_ROOT / "config")

VERSION = "mrrl"
TOTAL_TIMESTEPS = 1_200_000
SEED = 999
DOMAIN_PATH = config["domains"]["random1_1"]
LOG_DIR = Path(config["default"]["sac_log"]) / VERSION / "T1"
TENSORBOARD_DIR = Path(config["default"]["sac_tensorboard_log"]) / VERSION
DEVICE = "cuda:0" if th.cuda.is_available() else "cpu"


def make_env(domain_path):
    return BoudaryEnv(read_polygon(domain_path))


def train(
    domain_path=DOMAIN_PATH,
    total_timesteps=TOTAL_TIMESTEPS,
    model_path=None,
):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    TENSORBOARD_DIR.mkdir(parents=True, exist_ok=True)

    train_env = DummyVecEnv([lambda: Monitor(make_env(domain_path))])
    eval_env = DummyVecEnv([lambda: Monitor(make_env(domain_path))])
    state_dim = train_env.observation_space.shape[0]
    action_dim = train_env.action_space.shape[0]

    if model_path:
        model = SAC.load(model_path, env=train_env, device=DEVICE)
    else:
        model = SAC(
            "MlpPolicy",
            train_env,
            seed=SEED,
            learning_rate=3e-4,
            learning_starts=10_000,
            batch_size=256,
            policy_kwargs=dict(
                activation_fn=th.nn.ReLU,
                net_arch=[256, 256],
            ),
            tensorboard_log=str(TENSORBOARD_DIR),
            device=DEVICE,
        )

    risk_head = MeshabilityRiskHead(state_dim, action_dim, hidden_dim=128)
    risk_callback = MeshabilityRiskCallback(
        risk_head=risk_head,
        save_path=LOG_DIR / "meshability_risk.pt",
        horizon=20,
        warmup_samples=5_000,
        batch_size=256,
        train_freq=100,
        gradient_steps=1,
        learning_rate=3e-4,
        positive_weight=5,
    )
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(LOG_DIR),
        log_path=str(LOG_DIR),
        eval_freq=5_000,
        n_eval_episodes=5,
        deterministic=False,
        render=False,
    )

    model.learn(
        total_timesteps=int(total_timesteps),
        callback=CallbackList([risk_callback, eval_callback]),
    )
    model.save(LOG_DIR / "mesh")
    risk_head.save(LOG_DIR / "meshability_risk.pt", horizon=20)
    return model, risk_head


if __name__ == "__main__":
    train()
