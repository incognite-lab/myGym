"""
Networks of the GPU runner: a Gaussian actor-critic MLP with separate actor and critic (the
layout of Stable-Baselines3's MlpPolicy, so weights convert one to one, see checkpoint.py) and a
running observation normaliser.
"""
import math
from typing import Optional, Sequence

import torch
from torch import nn

ACTIVATIONS = {"tanh": nn.Tanh, "relu": nn.ReLU, "elu": nn.ELU}
LOG_2PI = math.log(2 * math.pi)


class EmpiricalNormalization(nn.Module):
    """Running mean and variance of the observations; forward() standardises with them."""

    def __init__(self, num_features: int, eps: float = 1e-8):
        super().__init__()
        self.eps = eps
        self.register_buffer("mean", torch.zeros(num_features))
        self.register_buffer("var", torch.ones(num_features))
        self.register_buffer("count", torch.zeros(()))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / (torch.sqrt(self.var) + self.eps)

    @torch.no_grad()
    def update(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> None:
        """Add a batch (rows of x, those with mask > 0 if a mask is given). Works without host sync."""
        if mask is None:
            batch = torch.as_tensor(float(x.shape[0]), device=x.device)
            batch_mean = x.mean(dim=0)
            batch_var = x.var(dim=0, unbiased=False)
        else:
            weights = mask.to(x.dtype).unsqueeze(1)
            batch = weights.sum()
            safe = batch.clamp(min=1.0)
            batch_mean = (weights * x).sum(dim=0) / safe
            batch_var = (weights * (x - batch_mean) ** 2).sum(dim=0) / safe
        self.count += batch
        rate = batch / self.count.clamp(min=1.0)  # 0 for an empty batch: nothing changes
        delta = batch_mean - self.mean
        self.mean += rate * delta
        self.var += rate * (batch_var - self.var + delta * (batch_mean - self.mean))


def mlp(sizes: Sequence[int], activation: str) -> nn.Sequential:
    """Linear layers of the given sizes with the activation between them (none after the last)."""
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(ACTIVATIONS[activation]())
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    """
    :param num_obs: size of the observation vector
    :param num_actions: size of the action vector
    :param hidden: sizes of the hidden layers of the actor and of the critic
    :param activation: "tanh", "relu" or "elu"
    :param init_log_std: initial log standard deviation of the actions (one free parameter per action)
    :param normalize_obs: standardise observations with running statistics
    :param ortho_init: orthogonal initialisation with the gains Stable-Baselines3 uses
    """

    def __init__(self, num_obs: int, num_actions: int, hidden: Sequence[int] = (64, 64), activation: str = "tanh",
                 init_log_std: float = 0.0, normalize_obs: bool = False, ortho_init: bool = True):
        super().__init__()
        self.num_obs, self.num_actions = num_obs, num_actions
        self.hidden, self.activation = tuple(hidden), activation
        self.obs_norm = EmpiricalNormalization(num_obs) if normalize_obs else None
        self.actor = mlp([num_obs, *hidden, num_actions], activation)
        self.critic = mlp([num_obs, *hidden, 1], activation)
        self.log_std = nn.Parameter(torch.full((num_actions,), float(init_log_std)))
        if ortho_init:
            for net, last_gain in ((self.actor, 0.01), (self.critic, 1.0)):
                linears = [m for m in net if isinstance(m, nn.Linear)]
                for layer in linears:
                    nn.init.orthogonal_(layer.weight, gain=last_gain if layer is linears[-1] else math.sqrt(2))
                    nn.init.zeros_(layer.bias)

    def settings(self) -> dict:
        """Constructor arguments, stored in checkpoints."""
        return {"num_obs": self.num_obs, "num_actions": self.num_actions, "hidden": list(self.hidden),
                "activation": self.activation, "normalize_obs": self.obs_norm is not None}

    def normalize(self, obs: torch.Tensor) -> torch.Tensor:
        return obs if self.obs_norm is None else self.obs_norm(obs)

    def update_normalization(self, obs: torch.Tensor, mask: Optional[torch.Tensor] = None) -> None:
        if self.obs_norm is not None:
            self.obs_norm.update(obs, mask)

    def forward(self, obs: torch.Tensor):
        """Mean and standard deviation of the action distribution, and the value."""
        obs = self.normalize(obs)
        mean = self.actor(obs)
        return mean, self.log_std.exp().expand_as(mean), self.critic(obs).squeeze(-1)

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(self.normalize(obs)).squeeze(-1)

    def evaluate(self, obs: torch.Tensor, actions: torch.Tensor):
        """Value, log-probability and entropy for given actions, plus mean and std of the distribution."""
        mean, std, value = self(obs)
        return value, gaussian_log_prob(actions, mean, self.log_std), gaussian_entropy(self.log_std, mean), mean, std


def gaussian_log_prob(actions: torch.Tensor, mean: torch.Tensor, log_std: torch.Tensor) -> torch.Tensor:
    """Log-density of a diagonal Gaussian, summed over the action dimensions."""
    return (-0.5 * ((actions - mean) / log_std.exp()) ** 2 - log_std - 0.5 * LOG_2PI).sum(dim=-1)


def gaussian_entropy(log_std: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """Entropy of a diagonal Gaussian, one value per row of `like`."""
    return (0.5 + 0.5 * LOG_2PI + log_std).expand_as(like).sum(dim=-1)
