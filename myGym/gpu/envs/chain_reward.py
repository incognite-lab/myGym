"""
myGym's protorewards for N worlds at once: a tensor port of envs/rewards.py (Rewarder and
UniversalReward.calculate) with the parameters of envs/protorewards.json.

Every subgoal of the chain (approach, grasp, move, ...) has a reward that is built from the
distance between two points (which two depends on the subgoal) and from the state of the gripper.
The subgoal is solved when the distance has shrunk to 15 % of the distance at the start of the
episode and the gripper is open or closed as the subgoal asks; then the next subgoal's network
takes over, and after the last one the episode is a success.

The port keeps the original's behaviour as it is: the distance scale is set once per episode from
the first subgoal, and when the subgoal changes, the new one starts from its own distance and with
empty reward windows (Rewarder._start_stage).

Not ported yet: rewards with rotation (rotate, transform), the gripper orientation reward and
predicates of the config.
"""
import json
import os
from typing import Dict, List, Sequence, Tuple

import torch

PROTOREWARDS = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "envs", "protorewards.json")
LETTERS = {"A": "approach", "G": "grasp", "M": "move", "D": "drop", "W": "withdraw", "R": "rotate", "T": "transform", "F": "follow"}
#: the points a protoreward can measure between, by their path in myGym's observation dictionary
POINTS = [("actual_state",), ("goal_state",), ("additional_obs", "endeff_6D"), ("additional_obs", "init_6D")]


def subgoals_of(task_type: str) -> List[str]:
    """'AGM' -> ['approach', 'grasp', 'move'] (Task.get_subgoals_from_task_type)."""
    return [LETTERS[letter.upper()] for letter in task_type if letter.upper() in LETTERS]


def gripper_metric(angles: torch.Tensor, close: torch.Tensor, open_: torch.Tensor) -> torch.Tensor:
    """Robot.check_gripper_status: 0 for a closed gripper, 1 for an open one, from the gripper joint angles (N, g)."""
    span = open_ - close
    if bool((span.abs() < 1e-8).all()):
        return torch.zeros(angles.shape[0], device=angles.device)
    return ((angles - close) / span).clamp(0.0, 1.0).mean(dim=-1)


class ChainReward:
    """
    :param subgoals: names of the subgoals of the chain, in order (they are also the network names)
    :param num_envs: number of worlds
    :param protorewards: path of the JSON file with the parameters of the protorewards
    :param window_size: steps of the sliding window of the temporal reward
    :param solved_threshold: progress in per cent at which the arm part or the gripper part counts as solved
    :param switch_penalty: False (as envs/rewards.py): a new subgoal starts from its own distance. True: the
        reward as it was before Rewarder._start_stage: the "previous distance" carries over, so the first reward
        of a new subgoal is the previous subgoal's last distance minus the new subgoal's first one. From grasp
        (end-effector to object, a few centimetres) to move (object to goal, tens of centimetres) that is a
        penalty as large as everything the move can earn back, and the networks learn not to finish the grasp.
        Kept to show that effect.
    """

    def __init__(self, subgoals: Sequence[str], num_envs: int, device="cpu", protorewards: str = PROTOREWARDS,
                 window_size: int = 10, solved_threshold: float = 85.0, switch_penalty: bool = False):
        with open(protorewards, encoding="utf-8") as file:
            config = json.load(file)
        self.network_names = list(subgoals)
        self.num_networks = len(self.network_names)
        self.num_envs, self.device = num_envs, torch.device(device)
        self.window_size, self.solved_threshold, self.switch_penalty = window_size, solved_threshold, bool(switch_penalty)
        params = [config[LETTERS.get(name, name)] for name in self.network_names]
        for name, entry in zip(self.network_names, params):
            if entry["rot"]:
                raise NotImplementedError(f"protoreward '{name}' uses rotation, which the GPU port does not have yet")
            if entry.get("grip_orient_reward", 0) > 0 and entry.get("grip_type", "any") != "any":
                raise NotImplementedError(f"protoreward '{name}' uses the gripper orientation reward, which the GPU port does not have yet")
        tensor = lambda values, dtype=torch.float32: torch.tensor(values, dtype=dtype, device=self.device)
        point = lambda entry, key: POINTS.index(tuple(entry.get(key, [key])))
        self._actual = tensor([point(entry, "actual_state") for entry in params], torch.long)
        self._goal = tensor([point(entry, "goal_state") for entry in params], torch.long)
        self._open = tensor([entry["gripper"] == "open" for entry in params], torch.bool)
        weight = lambda a, b: tensor([entry[a] * entry[b] for entry in params])
        self._arm_absolute, self._arm_relative = weight("armweight", "absoluteweight"), weight("armweight", "relativeweight")
        self._arm_temporal = weight("armweight", "temporalweight")
        self._grip_absolute, self._grip_relative = weight("gripperweight", "absoluteweight"), weight("gripperweight", "relativeweight")
        self._grip_temporal = weight("gripperweight", "temporalweight")
        self._temporal = bool((self._arm_temporal != 0).any() or (self._grip_temporal != 0).any())
        zeros = lambda *shape, dtype=torch.float32: torch.zeros(*shape, dtype=dtype, device=self.device)
        self.owner = zeros(num_envs, dtype=torch.long)
        self.max_distance, self.previous_distance, self.previous_gripper = zeros(num_envs), zeros(num_envs), zeros(num_envs)
        self.distance, self.gripper = zeros(num_envs), zeros(num_envs)   # of the last step, for statistics
        self._history = zeros(4, num_envs, window_size)   # arm absolute, arm relative, gripper absolute, gripper relative
        self._history_length = zeros(num_envs, dtype=torch.long)
        self._rows = torch.arange(num_envs, device=self.device)

    def _calculate(self, points: torch.Tensor, gripper: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """UniversalReward.calculate for the active subgoal of every world -> (reward, solved)."""
        owner = self.owner
        distance = (points[self._rows, self._actual[owner]] - points[self._rows, self._goal[owner]]).norm(dim=-1)
        scale = self.max_distance
        arm_absolute = torch.where(scale > 0, 1.0 - distance / scale.clamp_min(1e-12), torch.zeros_like(distance))
        arm_relative = self.previous_distance - distance
        arm_progress = torch.where(scale > 0, ((1.0 - distance / scale.clamp_min(1e-12)) * 100.0).clamp(0.0, 100.0),
                                   torch.full_like(distance, 100.0))
        opening = self._open[owner]
        grip_absolute = (1.0 - gripper) * 2.0 - 1.0
        grip_relative = self.previous_gripper - gripper
        grip_progress = ((1.0 - gripper) * 100.0).clamp(0.0, 100.0)
        grip_absolute = torch.where(opening, -grip_absolute, grip_absolute)
        grip_relative = torch.where(opening, -grip_relative, grip_relative)
        grip_progress = torch.where(opening, 100.0 - grip_progress, grip_progress)
        reward = (arm_absolute * self._arm_absolute[owner] + arm_relative * self._arm_relative[owner]
                  + grip_absolute * self._grip_absolute[owner] + grip_relative * self._grip_relative[owner])
        if self._temporal:
            # mean of the last window_size absolute and relative rewards, of the arm and of the gripper
            new = torch.stack((arm_absolute, arm_relative, grip_absolute, grip_relative))
            self._history = torch.cat((self._history[:, :, 1:], new.unsqueeze(-1)), dim=-1)
            self._history_length = (self._history_length + 1).clamp(max=self.window_size)
            valid = (torch.arange(self.window_size, device=self.device) >= self.window_size - self._history_length.unsqueeze(-1))
            means = (self._history * valid).sum(-1) / self._history_length.clamp_min(1)
            reward = reward + (means[0] + means[1]) / 2.0 * self._arm_temporal[owner] + (means[2] + means[3]) / 2.0 * self._grip_temporal[owner]
        solved = (arm_progress >= self.solved_threshold) & (grip_progress >= self.solved_threshold)
        self.previous_distance, self.previous_gripper = distance, gripper
        self.distance, self.gripper = distance, gripper
        return reward, solved

    def reset(self, mask: torch.Tensor, points: torch.Tensor, gripper: torch.Tensor, first_gripper: torch.Tensor = None) -> None:
        """
        Start a new episode in the worlds of mask (Rewarder.reset).

        :param points: (N, 4, 3) positions in the order of POINTS, of the first observation
        :param gripper: (N,) gripper metric of the first observation
        :param first_gripper: (N,) the value the original takes as the previous gripper metric before its
            first calculation (it only matters for the temporal reward); default: gripper
        """
        self.owner = torch.where(mask, torch.zeros_like(self.owner), self.owner)
        distance = (points[self._rows, self._actual[self.owner]] - points[self._rows, self._goal[self.owner]]).norm(dim=-1)
        self.max_distance = torch.where(mask, distance, self.max_distance)
        self.previous_distance = torch.where(mask, distance, self.previous_distance)
        self.previous_gripper = torch.where(mask, gripper if first_gripper is None else first_gripper, self.previous_gripper)
        if self._temporal:
            self._history = torch.where(mask[None, :, None], torch.zeros_like(self._history), self._history)
            self._history_length = torch.where(mask, torch.zeros_like(self._history_length), self._history_length)
        # the original calculates one reward at reset, which fills the histories and the previous values
        keep = (self.previous_distance, self.previous_gripper, self.distance, self.gripper, self._history, self._history_length)
        self._calculate(points, gripper)
        new = (self.previous_distance, self.previous_gripper, self.distance, self.gripper, self._history, self._history_length)
        merged = []
        for old, value in zip(keep, new):
            selector = mask[None, :, None] if value.dim() == 3 else mask
            merged.append(torch.where(selector, value, old))
        self.previous_distance, self.previous_gripper, self.distance, self.gripper, self._history, self._history_length = merged

    def compute(self, points: torch.Tensor, gripper: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Rewarder.compute for all worlds.

        :param points: (N, 4, 3) positions in the order of POINTS, after the step
        :param gripper: (N,) gripper metric after the step
        :return: reward (N,) of the step for the network that acted, finished (N,) bool: the last subgoal is solved
        """
        reward, solved = self._calculate(points, gripper)
        last = self.owner >= self.num_networks - 1
        finished = solved & last
        switched = solved & ~last
        self.owner = torch.where(switched, self.owner + 1, self.owner)
        if not self.switch_penalty:
            # Rewarder._start_stage: the distance and the reward windows refer to the subgoal that takes over
            own = (points[self._rows, self._actual[self.owner]] - points[self._rows, self._goal[self.owner]]).norm(dim=-1)
            self.previous_distance = torch.where(switched, own, self.previous_distance)
            if self._temporal:
                self._history = torch.where(switched[None, :, None], torch.zeros_like(self._history), self._history)
                self._history_length = torch.where(switched, torch.zeros_like(self._history_length), self._history_length)
        return reward, finished

    def state(self) -> Dict[str, torch.Tensor]:
        return {"owner": self.owner, "max_distance": self.max_distance, "previous_distance": self.previous_distance,
                "previous_gripper": self.previous_gripper}
