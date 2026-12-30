"""
Several networks in one training (MultiPPO, MultiACKTR): each world is served by the network that
its owner index names, and each network is trained on the transitions it produced.

Acting evaluates all K networks on all worlds and picks each world's row by index. For the small
MLPs used here that costs less than splitting the batch, and it needs no copy to the host.
Training selects each network's transitions by index (storage.indices_of), so a transition can
never reach another network.

The networks of one chain may differ in size: a network reads the first num_obs numbers of the
observation and gives num_actions numbers. Observations, actions and the stored distribution have
the largest of these sizes; what lies beyond a network's own action numbers is zero in the actions,
does not count in the log-probability and is cut away before the network is trained.
"""
from typing import Dict, List, Optional, Sequence

import torch
from torch import nn
from torch.nn import functional

from myGym.gpu.networks import LOG_2PI, ActorCritic
from myGym.gpu.storage import RolloutStorage

BATCH_FIELDS = ("obs", "actions", "log_probs", "values", "returns", "advantages", "means", "stds")


class MultiPolicy(nn.Module):
    """K actor-critics behind one interface. K = 1 is the ordinary single-network case."""

    def __init__(self, networks: Sequence[ActorCritic]):
        super().__init__()
        self.networks = nn.ModuleList(networks)
        self.num_obs = max(network.num_obs for network in networks)
        self.num_actions = max(network.num_actions for network in networks)
        self.uniform = all(network.num_obs == self.num_obs and network.num_actions == self.num_actions for network in networks)
        self.register_buffer("action_sizes", torch.tensor([network.num_actions for network in networks]), persistent=False)
        self.register_buffer("_columns", torch.arange(self.num_actions), persistent=False)

    def __len__(self):
        return len(self.networks)

    def _forward(self, network: ActorCritic, obs: torch.Tensor):
        """Mean, std and value of one network for all worlds, filled up to the common action size."""
        mean, std, value = network(obs if obs.shape[1] == network.num_obs else obs[:, :network.num_obs])
        missing = self.num_actions - network.num_actions
        if missing:
            mean, std = functional.pad(mean, (0, missing)), functional.pad(std, (0, missing), value=1.0)
        return mean, std, value

    def _value(self, network: ActorCritic, obs: torch.Tensor) -> torch.Tensor:
        return network.value(obs if obs.shape[1] == network.num_obs else obs[:, :network.num_obs])

    def _select(self, outputs: List[torch.Tensor], owner: torch.Tensor) -> torch.Tensor:
        return torch.stack(outputs)[owner, torch.arange(owner.shape[0], device=owner.device)]

    def distribution(self, obs: torch.Tensor, owner: Optional[torch.Tensor]):
        """Mean and std of each world's action distribution and its value, from the world's network."""
        if len(self.networks) == 1:
            return self._forward(self.networks[0], obs)
        means, stds, values = zip(*(self._forward(network, obs) for network in self.networks))
        return self._select(means, owner), self._select(stds, owner), self._select(values, owner)

    @torch.no_grad()
    def act(self, obs: torch.Tensor, owner: Optional[torch.Tensor] = None, deterministic: bool = False):
        """Actions (sampled, or the mean), their log-probability, the value, and mean and std."""
        mean, std, value = self.distribution(obs, owner)
        actions = mean if deterministic else mean + std * torch.randn_like(mean)
        terms = -0.5 * ((actions - mean) / std) ** 2 - std.log() - 0.5 * LOG_2PI
        if not self.uniform:
            sizes = self.action_sizes[owner] if owner is not None else self.action_sizes[:1]
            own = self._columns < sizes.unsqueeze(-1)
            actions, terms = actions * own, terms * own
        return actions, terms.sum(dim=-1), value, mean, std

    @torch.no_grad()
    def values(self, obs: torch.Tensor, owner: Optional[torch.Tensor] = None) -> torch.Tensor:
        if len(self.networks) == 1:
            return self._value(self.networks[0], obs)
        return self._select([self._value(network, obs) for network in self.networks], owner)

    def update_normalization(self, obs: torch.Tensor, owner: Optional[torch.Tensor] = None) -> None:
        for k, network in enumerate(self.networks):
            if network.obs_norm is not None:
                network.update_normalization(obs[:, :network.num_obs], None if len(self.networks) == 1 else owner == k)


class MultiAlgorithm:
    """
    :param algorithms: one PPO or ACKTR object per network
    :param frozen: indices of networks that are used for acting but not trained
    """

    def __init__(self, algorithms: Sequence, frozen: Sequence[int] = ()):
        self.algorithms = list(algorithms)
        self.frozen = set(frozen)

    def update(self, storage: RolloutStorage, progress_remaining=1.0) -> Dict[int, dict]:
        """
        Train every network on its transitions of the rollout. Returns {network: statistics}.

        :param progress_remaining: 1 at the start of the training, 0 at its end; one number, or one per network
        """
        flat = {name: storage.flat(name) for name in BATCH_FIELDS}
        statistics = {}
        for k, algorithm in enumerate(self.algorithms):
            if k in self.frozen:
                continue
            if len(self.algorithms) == 1:
                batch = dict(flat)
            else:
                index = storage.indices_of(k)
                if index.numel() < 2:  # this network did not act in the rollout
                    continue
                batch = {name: tensor[index] for name, tensor in flat.items()}
            network = getattr(algorithm, "actor_critic", None)
            if network is not None and batch["obs"].shape[1] != network.num_obs:
                batch["obs"] = batch["obs"][:, :network.num_obs]
            if network is not None and batch["actions"].shape[1] != network.num_actions:
                for name in ("actions", "means", "stds"):
                    batch[name] = batch[name][:, :network.num_actions]
            progress = progress_remaining[k] if isinstance(progress_remaining, (list, tuple)) else progress_remaining
            statistics[k] = algorithm.update(batch, progress)
        return statistics
