"""Small policies implementing the Berkeley BasePolicy interface.

The governing project loss divides squared error by 2K (the number of action
coordinates). Thus a mean over all action coordinates, then examples, is exact.
"""

from __future__ import annotations

import abc
from typing import Literal, TypeAlias

import torch
from torch import nn


def mlp(input_dim: int, output_dim: int, hidden_dims: tuple[int, ...]) -> nn.Sequential:
    layers: list[nn.Module] = []
    for width in hidden_dims:
        layers.extend([nn.Linear(input_dim, width), nn.ReLU()])
        input_dim = width
    layers.append(nn.Linear(input_dim, output_dim))
    return nn.Sequential(*layers)


class BasePolicy(nn.Module, metaclass=abc.ABCMeta):
    """Berkeley policy interface, extended with optional explicit RNG control."""

    def __init__(self, state_dim: int, action_dim: int, chunk_size: int) -> None:
        super().__init__()
        if min(state_dim, action_dim, chunk_size) < 1:
            raise ValueError("Policy dimensions must be positive.")
        self.state_dim, self.action_dim, self.chunk_size = state_dim, action_dim, chunk_size

    @abc.abstractmethod
    def compute_loss(self, state: torch.Tensor, action_chunk: torch.Tensor) -> torch.Tensor:
        """Return a scalar minibatch loss."""

    @abc.abstractmethod
    def sample_actions(self, state: torch.Tensor, *, num_steps: int = 10) -> torch.Tensor:
        """Return (batch, K, action_dim) normalized action coordinates."""


class MSEPolicy(BasePolicy):
    def __init__(self, state_dim=5, action_dim=2, chunk_size=8,
                 hidden_dims=(128, 128, 128)) -> None:
        super().__init__(state_dim, action_dim, chunk_size)
        self.net = mlp(state_dim, chunk_size * action_dim, hidden_dims)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state).reshape(-1, self.chunk_size, self.action_dim)

    def compute_loss(self, state, action_chunk, *, generator=None) -> torch.Tensor:
        return (self(state) - action_chunk).square().flatten(1).mean(1).mean()

    @torch.no_grad()
    def sample_actions(self, state, *, num_steps=10, generator=None) -> torch.Tensor:
        return self(state)


def flow_example(action_chunk: torch.Tensor, noise: torch.Tensor,
                 tau: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Straight path: at tau=0 return noise; at tau=1 return expert actions."""
    time = tau.reshape(-1, 1, 1)
    return (1 - time) * noise + time * action_chunk, action_chunk - noise


class FlowMatchingPolicy(BasePolicy):
    def __init__(self, state_dim=5, action_dim=2, chunk_size=8,
                 hidden_dims=(128, 128, 128)) -> None:
        super().__init__(state_dim, action_dim, chunk_size)
        coordinates = chunk_size * action_dim
        self.net = mlp(state_dim + coordinates + 1, coordinates, hidden_dims)

    def forward(self, state, noisy_chunk, tau) -> torch.Tensor:
        inputs = torch.cat([state, noisy_chunk.flatten(1), tau.reshape(-1, 1)], dim=1)
        return self.net(inputs).reshape(-1, self.chunk_size, self.action_dim)

    def compute_loss(self, state, action_chunk, *, generator=None) -> torch.Tensor:
        noise = torch.randn(action_chunk.shape, device=action_chunk.device,
                            dtype=action_chunk.dtype, generator=generator)
        tau = torch.rand(len(state), device=state.device, dtype=state.dtype, generator=generator)
        noisy_chunk, target = flow_example(action_chunk, noise, tau)
        return (self(state, noisy_chunk, tau) - target).square().flatten(1).mean(1).mean()

    @torch.no_grad()
    def sample_actions(self, state, *, num_steps=10, generator=None) -> torch.Tensor:
        if num_steps < 1:
            raise ValueError("Euler integration needs at least one step.")
        z = torch.randn((len(state), self.chunk_size, self.action_dim),
                        device=state.device, dtype=state.dtype, generator=generator)
        # Observation stays fixed; Euler time is unrelated to physical simulator time.
        for n in range(num_steps):
            tau = state.new_full((len(state),), n / num_steps)
            z = z + self(state, z, tau) / num_steps
        return z


PolicyType: TypeAlias = Literal["mse", "flow"]


def build_policy(policy_type: PolicyType, *, state_dim=5, action_dim=2, chunk_size=8,
                 hidden_dims=(128, 128, 128)) -> BasePolicy:
    policies = {"mse": MSEPolicy, "flow": FlowMatchingPolicy}
    if policy_type not in policies:
        raise ValueError(f"Unknown policy type: {policy_type}")
    return policies[policy_type](state_dim, action_dim, chunk_size, hidden_dims)
