"""
Pure-torch test task for the runner and the algorithms: no simulator, any number of worlds.

A point in a D-dimensional box has to visit K targets one after another; target k belongs to
network k. Reward: progress towards the current target and 1 for each target reached.

    stages=1                          a plain reach task
    dim=1, stages=2, random=False     the TwoStageEnv of unittest/test_multiacktr.py
                                      (from about 0 to +1, then back to -1; best return 5)
"""
import torch

from myGym.gpu.env import VecEnv


class ToyChainEnv(VecEnv):
    """
    :param num_envs: number of worlds
    :param device: device of all tensors
    :param dim: dimension of the space
    :param stages: number of targets (and of networks)
    :param max_episode_length: step limit of an episode
    :param threshold: distance at which a target counts as reached
    :param step_size: distance moved by an action of size 1
    :param random: targets drawn anew for every episode from [-1, 1]^D; otherwise they alternate
        between +1 and -1 on the first axis
    """

    def __init__(self, num_envs: int, device="cpu", dim: int = 2, stages: int = 1, max_episode_length: int = 100,
                 threshold: float = 0.1, step_size: float = 0.1, random: bool = True, seed: int = 0):
        self.num_envs, self.device = num_envs, torch.device(device)
        self.dim, self.stages, self.random = dim, stages, random
        self.num_obs, self.num_actions = 2 * dim, dim
        self.max_episode_length, self.threshold, self.step_size = max_episode_length, threshold, step_size
        self.network_names = [f"stage{k}" for k in range(stages)] if stages > 1 else ["policy"]
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(seed)
        self.position = torch.zeros(num_envs, dim, device=self.device)
        self.targets = torch.zeros(num_envs, stages, dim, device=self.device)
        self.stage = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self._rows = torch.arange(num_envs, device=self.device)
        self._reset(torch.ones(num_envs, dtype=torch.bool, device=self.device))

    def seed(self, seed: int) -> None:
        self.generator.manual_seed(seed)

    def _uniform(self, *shape, low, high):
        return low + (high - low) * torch.rand(*shape, device=self.device, generator=self.generator)

    def _reset(self, mask: torch.Tensor) -> None:
        """New episode in the worlds selected by the mask (computed for all, kept where selected)."""
        start = self._uniform(self.num_envs, self.dim, low=-0.2, high=0.2)
        if self.random:
            targets = self._uniform(self.num_envs, self.stages, self.dim, low=-1.0, high=1.0)
        else:
            targets = torch.zeros(self.num_envs, self.stages, self.dim, device=self.device)
            targets[:, 0::2, 0], targets[:, 1::2, 0] = 1.0, -1.0
        self.position = torch.where(mask.unsqueeze(1), start, self.position)
        self.targets = torch.where(mask.view(-1, 1, 1), targets, self.targets)
        self.stage = torch.where(mask, torch.zeros_like(self.stage), self.stage)
        self.episode_length_buf = torch.where(mask, torch.zeros_like(self.episode_length_buf), self.episode_length_buf)

    def _current_target(self) -> torch.Tensor:
        return self.targets[self._rows, self.stage.clamp(max=self.stages - 1)]

    def get_observations(self):
        return {"policy": torch.cat([self.position, self._current_target()], dim=1),
                "owner": self.stage.clamp(max=self.stages - 1)}

    def reset(self):
        self._reset(torch.ones(self.num_envs, dtype=torch.bool, device=self.device))
        return self.get_observations()

    def step(self, actions: torch.Tensor):
        target = self._current_target()
        before = (self.position - target).norm(dim=1)
        self.position = (self.position + self.step_size * actions.clamp(-1, 1)).clamp(-5, 5)
        after = (self.position - target).norm(dim=1)
        reached = after < self.threshold
        rewards = before - after + reached.float()
        self.stage = self.stage + reached.long()
        self.episode_length_buf = self.episode_length_buf + 1
        success = self.stage >= self.stages
        time_outs = (self.episode_length_buf >= self.max_episode_length) & ~success
        dones = success | time_outs
        extras = {"time_outs": time_outs, "final_obs": self.get_observations(),
                  "episode": {"success": success.float(), "subgoals": self.stage.float(), "distance_error": after}}
        self._reset(dones)
        return self.get_observations(), rewards, dones, extras
