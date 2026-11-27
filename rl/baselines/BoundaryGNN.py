import torch as th
from torch import nn
from gym import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class BoundaryGNNFeaturesExtractor(BaseFeaturesExtractor):
    """
    Geometry-aware feature extractor for FreeMesh-RL's fixed-length boundary state.

    The original observation is a flattened list of local boundary/radius
    features. In FreeMesh-RL these pairs are not pure Cartesian coordinates;
    they are closer to [normalized distance, angle/progress] descriptors.

    Plan2 keeps that original environment state unchanged, but encodes it as a
    small boundary graph before SAC's actor/critic MLPs see it:
        B_t -> Boundary Encoder -> z_t
        SAC Actor/Critic([z_t, raw_observation, rho_t])

    The raw observation residual is intentional. The graph topology is only an
    inductive bias over the local boundary descriptor order; keeping the raw
    state visible prevents the encoder from becoming an information bottleneck
    when the hand-built graph is imperfect.

    No torch-geometric dependency is required; message passing is implemented
    with a fixed dense adjacency matrix because the local observation length is
    fixed by the environment.
    """

    def __init__(self, observation_space: spaces.Box, node_feature_dim=2,
                 latent_dim=128, message_passing_steps=2,
                 use_raw_residual=True, use_node_identity=True):
        obs_dim = int(observation_space.shape[0])
        if obs_dim % node_feature_dim != 0:
            raise ValueError(
                f"Observation dim {obs_dim} is not divisible by node_feature_dim={node_feature_dim}."
            )

        self.node_feature_dim = node_feature_dim
        self.node_num = obs_dim // node_feature_dim
        self.latent_dim = latent_dim
        self.message_passing_steps = message_passing_steps
        self.use_raw_residual = use_raw_residual
        self.use_node_identity = use_node_identity

        # z_t plus optional raw state residual plus rho_t.
        # In the original state, rho_t is stored in obs[:, 1].
        features_dim = latent_dim + 1 + (obs_dim if use_raw_residual else 0)
        super().__init__(observation_space, features_dim=features_dim)

        self.node_encoder = nn.Sequential(
            nn.Linear(node_feature_dim, latent_dim),
            nn.ReLU(),
            nn.Linear(latent_dim, latent_dim),
            nn.ReLU(),
        )
        self.self_update = nn.Linear(latent_dim, latent_dim)
        self.neighbor_update = nn.Linear(latent_dim, latent_dim)
        self.graph_projection = nn.Sequential(
            nn.Linear(latent_dim * 2, latent_dim),
            nn.ReLU(),
            nn.Linear(latent_dim, latent_dim),
            nn.ReLU(),
        )

        self.register_buffer('adjacency', self._build_normalized_adjacency(self.node_num))
        if self.use_node_identity:
            self.node_identity = nn.Parameter(th.zeros(1, self.node_num, latent_dim))
            nn.init.normal_(self.node_identity, mean=0.0, std=0.02)
        else:
            self.node_identity = None

    @staticmethod
    def _build_normalized_adjacency(node_num):
        adjacency = th.eye(node_num, dtype=th.float32)

        # Local boundary state has a natural order. Chain edges preserve local
        # topology; extra fan edges let radius-sector points talk to the
        # reference neighborhood.
        for i in range(node_num - 1):
            adjacency[i, i + 1] = 1.0
            adjacency[i + 1, i] = 1.0

        center = node_num // 2
        for i in range(node_num):
            adjacency[center, i] = 1.0
            adjacency[i, center] = 1.0

        degree = adjacency.sum(dim=1, keepdim=True).clamp(min=1.0)
        return adjacency / degree

    def forward(self, observations):
        batch_size = observations.shape[0]
        nodes = observations.view(batch_size, self.node_num, self.node_feature_dim)
        h = self.node_encoder(nodes)
        if self.node_identity is not None:
            h = h + self.node_identity

        adjacency = self.adjacency.to(observations.device)
        for _ in range(self.message_passing_steps):
            neighbor_h = th.einsum('ij,bjh->bih', adjacency, h)
            h = th.relu(self.self_update(h) + self.neighbor_update(neighbor_h))

        pooled_mean = h.mean(dim=1)
        pooled_max = h.max(dim=1).values
        z_t = self.graph_projection(th.cat([pooled_mean, pooled_max], dim=1))

        rho_t = observations[:, 1:2]
        if self.use_raw_residual:
            return th.cat([z_t, observations, rho_t], dim=1)
        return th.cat([z_t, rho_t], dim=1)
