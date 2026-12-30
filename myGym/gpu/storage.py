"""
Rollout storage on the device: T steps of N worlds, preallocated as (T, N, ...) tensors.
Every transition keeps the index of the network that produced it ("owner"), so each network can
later be trained on exactly its own transitions, selected by index.
"""
import torch


class RolloutStorage:
    def __init__(self, num_envs: int, num_steps: int, num_obs: int, num_actions: int, device):
        self.num_envs, self.num_steps, self.device = num_envs, num_steps, device
        T, N = num_steps, num_envs
        self.obs = torch.zeros(T, N, num_obs, device=device)
        self.actions = torch.zeros(T, N, num_actions, device=device)
        self.means = torch.zeros(T, N, num_actions, device=device)
        self.stds = torch.zeros(T, N, num_actions, device=device)
        self.rewards = torch.zeros(T, N, device=device)
        self.dones = torch.zeros(T, N, device=device)
        self.values = torch.zeros(T, N, device=device)
        self.log_probs = torch.zeros(T, N, device=device)
        self.returns = torch.zeros(T, N, device=device)
        self.advantages = torch.zeros(T, N, device=device)
        self.owners = torch.zeros(T, N, dtype=torch.long, device=device)
        self.step = 0

    def add(self, obs, actions, rewards, dones, values, log_probs, means, stds, owners) -> None:
        """
        One step of all worlds. `rewards` already contain the bootstrapped value of episodes cut
        by the step limit; `dones` marks the worlds whose episode ended with this step.
        """
        t = self.step
        if t >= self.num_steps:
            raise RuntimeError("RolloutStorage is full, call clear()")
        self.obs[t] = obs
        self.actions[t] = actions
        self.rewards[t] = rewards
        self.dones[t] = dones
        self.values[t] = values
        self.log_probs[t] = log_probs
        self.means[t] = means
        self.stds[t] = stds
        self.owners[t] = owners
        self.step += 1

    def clear(self) -> None:
        self.step = 0

    @torch.no_grad()
    def compute_returns(self, last_values: torch.Tensor, gamma: float, lam: float) -> None:
        """
        Generalized Advantage Estimation along time.

        :param last_values: (N,) values of the observations that follow the last stored step
        """
        advantage = torch.zeros(self.num_envs, device=self.device)
        for t in reversed(range(self.num_steps)):
            next_values = last_values if t == self.num_steps - 1 else self.values[t + 1]
            not_done = 1.0 - self.dones[t]
            delta = self.rewards[t] + gamma * next_values * not_done - self.values[t]
            advantage = delta + gamma * lam * not_done * advantage
            self.advantages[t] = advantage
        self.returns[:] = self.advantages + self.values

    def flat(self, name: str) -> torch.Tensor:
        """A stored quantity as (T * N, ...)."""
        return getattr(self, name).flatten(0, 1)

    def indices_of(self, owner: int) -> torch.Tensor:
        """Positions (in the flat layout) of the transitions that network `owner` produced."""
        return (self.flat("owners") == owner).nonzero(as_tuple=True)[0]
