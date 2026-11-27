import torch as th
from torch import nn
from gym import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class GeometryMLPFeaturesExtractor(BaseFeaturesExtractor):
    """
    Plan3 boundary encoder: original local coordinates + handcrafted geometry.

    Environment observation:
        [s_local(14), h_geometry(12)]

    Network structure:
        [s_local, h_geometry] -> MLP Boundary Encoder -> z_t
        SAC Actor/Critic([z_t, rho_t])

    The progress scalar rho_t is kept as a direct skip feature so the actor and
    critic retain an explicit sense of how much region remains to be meshed.
    """

    def __init__(self, observation_space: spaces.Box, local_state_dim=14,
                 handcrafted_feature_dim=12, latent_dim=128):
        obs_dim = int(observation_space.shape[0])
        expected_dim = local_state_dim + handcrafted_feature_dim
        if obs_dim != expected_dim:
            raise ValueError(
                f"Plan3 expects observation dim {expected_dim}, but got {obs_dim}."
            )

        self.local_state_dim = local_state_dim
        self.handcrafted_feature_dim = handcrafted_feature_dim
        self.latent_dim = latent_dim
        super().__init__(observation_space, features_dim=latent_dim + 1)

        self.encoder = nn.Sequential(
            nn.Linear(expected_dim, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim),
            nn.ReLU(),
        )

    def forward(self, observations):
        z_t = self.encoder(observations)
        # Original local state stores rho_t at index 1 when static=False.
        rho_t = observations[:, 1:2]
        return th.cat([z_t, rho_t], dim=1)
