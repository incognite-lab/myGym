"""
Several networks in one training (MultiPPO, MultiACKTR): each world is served by the network that
its owner index names, and each network is trained on the transitions it produced.

Acting evaluates all K networks on all worlds and picks each world's row by index. For the small
MLPs used here that costs less than splitting the batch, and it needs no copy to the host.
Training selects each network's transitions by index (storage.indices_of), so a transition can
never reach another network.
"""
from typing import Dict, List, Optional, Sequence

import torch
from torch import nn

from myGym.gpu.networks import LOG_2PI, ActorCritic
from myGym.gpu.storage import RolloutStorage

BATCH_FIELDS = ("obs", "actions", "log_probs", "values", "returns", "advantages", "means", "stds")


class MultiPolicy(nn.Module):
    """K actor-critics behind one interface. K = 1 is the ordinary single-network case."""

    def __init__(self, networks: Sequence[ActorCritic]):
        super().__init__()
        self.networks = nn.ModuleList(networks)

    def __len__(self):
        return len(self.networks)

    def _select(self, outputs: List[torch.Tensor], owner: torch.Tensor) -> torch.Tensor:
        return torch.stack(outputs)[owner, torch.arange(owner.shape[0], device=owner.device)]

    def distribution(self, obs: torch.Tensor, owner: Optional[torch.Tensor]):
        """Mean and std of each world's action distribution and its value, from the world's network."""
        if len(self.networks) == 1:
            return self.networks[0](obs)
        means, stds, values = zip(*(network(obs) for network in self.networks))
        return self._select(means, owner), self._select(stds, owner), self._select(values, owner)

    @torch.no_grad()
    def act(self, obs: torch.Tensor, owner: Optional[torch.Tensor] = None, deterministic: bool = False):
        """Actions (sampled, or the mean), their log-probability, the value, and mean and std."""
        mean, std, value = self.distribution(obs, owner)
        actions = mean if deterministic else mean + std * torch.randn_like(mean)
        log_prob = (-0.5 * ((actions - mean) / std) ** 2 - std.log() - 0.5 * LOG_2PI).sum(dim=-1)
        return actions, log_prob, value, mean, std

    @torch.no_grad()
    def values(self, obs: torch.Tensor, owner: Optional[torch.Tensor] = None) -> torch.Tensor:
        if len(self.networks) == 1:
            return self.networks[0].value(obs)
        return self._select([network.value(obs) for network in self.networks], owner)

    def update_normalization(self, obs: torch.Tensor, owner: Optional[torch.Tensor] = None) -> None:
        for k, network in enumerate(self.networks):
            network.update_normalization(obs, None if len(self.networks) == 1 else owner == k)


class MultiAlgorithm:
    """
    :param algorithms: one PPO or ACKTR object per network
    :param frozen: indices of networks that are used for acting but not trained
    """

    def __init__(self, algorithms: Sequence, frozen: Sequence[int] = ()):
        self.algorithms = list(algorithms)
        self.frozen = set(frozen)

    def update(self, storage: RolloutStorage, progress_remaining: float = 1.0) -> Dict[int, dict]:
        """Train every network on its transitions of the rollout. Returns {network: statistics}."""
        flat = {name: storage.flat(name) for name in BATCH_FIELDS}
        statistics = {}
        for k, algorithm in enumerate(self.algorithms):
            if k in self.frozen:
                continue
            if len(self.algorithms) == 1:
                batch = flat
            else:
                index = storage.indices_of(k)
                if index.numel() < 2:  # this network did not act in the rollout
                    continue
                batch = {name: tensor[index] for name, tensor in flat.items()}
            statistics[k] = algorithm.update(batch, progress_remaining)
        return statistics
