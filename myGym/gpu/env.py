"""
Interface of a batched environment. The names are those of rsl_rl's VecEnv, so its PPO can serve
as a reference implementation.

All tensors live on `device`; N = num_envs worlds are stepped together and a world that ends its
episode is reset inside `step`, so the returned observation is already the first one of the next
episode.

    obs = {"policy": (N, num_obs) float, "owner": (N,) long}
        "owner" is the index of the network that acts in each world (always 0 for one network).

    step(actions) -> obs, rewards (N,), dones (N,) bool, extras
        extras["time_outs"]  (N,) bool  the episode ended only because of the step limit
        extras["final_obs"]  optional, same layout as obs: the last observation of the episodes
                             that ended in this step (rows of the other worlds are arbitrary).
                             With it the value of a timed-out episode is bootstrapped from its real
                             last state, without it from the state before the step.
        extras["episode"]    optional, {name: (N,) tensor} statistics of the episodes that ended in
                             this step (rows of the other worlds are ignored), e.g. "success",
                             "subgoals" (number of finished subgoals).

Actions are passed as the policy produced them; clipping to the action range is the
environment's job (as Stable-Baselines3 does before env.step).
"""
from typing import Dict, List, Tuple

import torch


class VecEnv:
    num_envs: int
    num_obs: int
    num_actions: int
    max_episode_length: int
    device: torch.device
    #: steps done in the running episode of every world, (N,) long
    episode_length_buf: torch.Tensor
    #: names of the networks of the task's chain; one entry for tasks without a chain
    network_names: List[str] = ["policy"]

    @property
    def num_networks(self) -> int:
        return len(self.network_names)

    def get_observations(self) -> Dict[str, torch.Tensor]:
        raise NotImplementedError

    def reset(self) -> Dict[str, torch.Tensor]:
        """Start a new episode in every world."""
        raise NotImplementedError

    def step(self, actions: torch.Tensor) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor, dict]:
        raise NotImplementedError

    def randomize_episode_starts(self) -> None:
        """
        Pretend that every world is a random number of steps into its episode, so that the worlds do
        not all run into the step limit in the same step (they start together, and without this a
        rollout holds either no episode end or thousands).
        """
        self.episode_length_buf = torch.randint_like(self.episode_length_buf, high=max(int(self.max_episode_length), 1))

    def seed(self, seed: int) -> None:
        pass

    def close(self) -> None:
        pass
