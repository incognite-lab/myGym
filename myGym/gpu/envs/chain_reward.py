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

Subgoals that turn the object (rotate, transform) also measure the rotation between the object and
the goal. A protoreward with a "tolerance" counts both distances in tolerances, costs "error_cost"
times the error that is left at every step, pays "goal_bonus" once when the object is within the
tolerances, and is solved there instead of at 85 % of the way.

Not ported yet: the gripper orientation reward. The predicates of the config are not evaluated
here; the environment can pass their verdict as `allowed`.
"""
import json
import math
import os
from typing import Dict, List, Optional, Sequence, Tuple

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
    :param goal_test: the goal test of the environment ({"position": metres, "orientation_deg": degrees}) or
        None. As in UniversalReward.stage_tolerance, a protoreward with tolerances that measures from the
        object to the goal takes the numbers of the goal test, so that it is solved where the episode succeeds.
    """

    def __init__(self, subgoals: Sequence[str], num_envs: int, device="cpu", protorewards: str = PROTOREWARDS,
                 window_size: int = 10, solved_threshold: float = 85.0, switch_penalty: bool = False,
                 goal_test: Optional[dict] = None):
        if not os.path.isabs(protorewards):
            protorewards = os.path.join(os.path.dirname(PROTOREWARDS), protorewards)
        with open(protorewards, encoding="utf-8") as file:
            config = json.load(file)
        self.network_names = list(subgoals)
        self.num_networks = len(self.network_names)
        self.num_envs, self.device = num_envs, torch.device(device)
        self.window_size, self.solved_threshold, self.switch_penalty = window_size, solved_threshold, bool(switch_penalty)
        params = [config[LETTERS.get(name, name)] for name in self.network_names]
        for name, entry in zip(self.network_names, params):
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
        self._arm_weight = tensor([float(entry["armweight"]) for entry in params])
        # rotation and tolerances (UniversalReward.stage_tolerance)
        position_tolerance, rotation_tolerance = [], []
        for entry in params:
            tolerance = entry.get("tolerance")
            if not tolerance:
                position_tolerance.append(0.0)
                rotation_tolerance.append(0.0)
                continue
            object_to_goal = entry.get("actual_state", ["actual_state"]) == ["actual_state"] and entry.get("goal_state", ["goal_state"]) == ["goal_state"]
            numbers = goal_test if goal_test and object_to_goal else tolerance
            position_tolerance.append(float(numbers["position"]))
            degrees = numbers.get("orientation_deg", tolerance.get("orientation_deg"))
            rotation_tolerance.append(math.radians(float(degrees)) / 2.0 if entry["rot"] else 0.0)
        self._rot = tensor([bool(entry["rot"]) for entry in params], torch.bool)
        self._position_tolerance, self._rotation_tolerance = tensor(position_tolerance), tensor(rotation_tolerance)
        self._error_cost = tensor([float(entry.get("error_cost", 0)) for entry in params])
        self._goal_bonus = tensor([float(entry.get("goal_bonus", 0)) for entry in params])
        self._any_rot = bool(self._rot.any())
        self._any_tolerance = bool((self._position_tolerance > 0).any())
        zeros = lambda *shape, dtype=torch.float32: torch.zeros(*shape, dtype=dtype, device=self.device)
        self.owner = zeros(num_envs, dtype=torch.long)
        self.max_distance, self.previous_distance, self.previous_gripper = zeros(num_envs), zeros(num_envs), zeros(num_envs)
        self.distance, self.gripper = zeros(num_envs), zeros(num_envs)   # of the last step, for statistics
        self.max_rotation, self.previous_rotation = zeros(num_envs), zeros(num_envs)
        self.bonus_paid = zeros(num_envs, dtype=torch.bool)
        self._history = zeros(4, num_envs, window_size)   # arm absolute, arm relative, gripper absolute, gripper relative
        self._history_length = zeros(num_envs, dtype=torch.long)
        self._rows = torch.arange(num_envs, device=self.device)

    def _calculate(self, points: torch.Tensor, gripper: torch.Tensor,
                   rotation: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """UniversalReward.calculate for the active subgoal of every world -> (reward, solved)."""
        owner = self.owner
        distance = (points[self._rows, self._actual[owner]] - points[self._rows, self._goal[owner]]).norm(dim=-1)
        scale = self.max_distance
        arm_absolute = torch.where(scale > 0, 1.0 - distance / scale.clamp_min(1e-12), torch.zeros_like(distance))
        relative_position = self.previous_distance - distance
        arm_relative = relative_position
        arm_progress = torch.where(scale > 0, ((1.0 - distance / scale.clamp_min(1e-12)) * 100.0).clamp(0.0, 100.0),
                                   torch.full_like(distance, 100.0))
        zero = torch.zeros_like(distance)
        turning = self._rot[owner]
        rotation_distance, relative_rotation = zero, zero
        if self._any_rot:
            if rotation is None:
                raise ValueError("a chain with rotate or transform needs the rotation distance between object and goal")
            rotation_distance = torch.where(turning, rotation, zero)
            rotation_scale = self.max_rotation
            relative_rotation = self.previous_rotation - rotation_distance
            rotation_absolute = torch.where(rotation_scale > 0, 1.0 - rotation_distance / rotation_scale.clamp_min(1e-12), zero)
            rotation_progress = torch.where(rotation_scale > 0, ((1.0 - rotation_distance / rotation_scale.clamp_min(1e-12)) * 100.0).clamp(0.0, 100.0),
                                            torch.full_like(distance, 100.0))
            arm_absolute = torch.where(turning, (arm_absolute + rotation_absolute) / 2.0, arm_absolute)
            arm_relative = torch.where(turning, relative_position + relative_rotation, relative_position)
            arm_progress = torch.where(turning, (arm_progress + rotation_progress) / 2.0, arm_progress)
        arm_solved = arm_progress >= self.solved_threshold
        extra = zero
        if self._any_tolerance:
            # distances counted in tolerances, cost of the error that is left, bonus for reaching the goal
            position_tolerance, rotation_tolerance = self._position_tolerance[owner], self._rotation_tolerance[owner]
            with_tolerance = position_tolerance > 0
            with_rotation = with_tolerance & turning
            safe_position = torch.where(with_tolerance, position_tolerance, torch.ones_like(distance))
            safe_rotation = torch.where(with_rotation, rotation_tolerance, torch.ones_like(distance))
            error = distance / safe_position + torch.where(with_rotation, rotation_distance / safe_rotation, zero)
            counted = relative_position / safe_position + torch.where(with_rotation, relative_rotation / safe_rotation, zero)
            within = (distance <= position_tolerance) & (~with_rotation | (rotation_distance <= rotation_tolerance))
            arm_relative = torch.where(with_tolerance, counted, arm_relative)
            pay = with_tolerance & within & (self._goal_bonus[owner] > 0) & ~self.bonus_paid
            self.bonus_paid = self.bonus_paid | pay
            extra = (torch.where(with_tolerance, -self._error_cost[owner] * error, zero)
                     + torch.where(pay, self._goal_bonus[owner], zero)) * self._arm_weight[owner]
            arm_solved = torch.where(with_tolerance, within, arm_solved)
        opening = self._open[owner]
        grip_absolute = (1.0 - gripper) * 2.0 - 1.0
        grip_relative = self.previous_gripper - gripper
        grip_progress = ((1.0 - gripper) * 100.0).clamp(0.0, 100.0)
        grip_absolute = torch.where(opening, -grip_absolute, grip_absolute)
        grip_relative = torch.where(opening, -grip_relative, grip_relative)
        grip_progress = torch.where(opening, 100.0 - grip_progress, grip_progress)
        reward = (arm_absolute * self._arm_absolute[owner] + arm_relative * self._arm_relative[owner] + extra
                  + grip_absolute * self._grip_absolute[owner] + grip_relative * self._grip_relative[owner])
        if self._temporal:
            # mean of the last window_size absolute and relative rewards, of the arm and of the gripper
            new = torch.stack((arm_absolute, arm_relative, grip_absolute, grip_relative))
            self._history = torch.cat((self._history[:, :, 1:], new.unsqueeze(-1)), dim=-1)
            self._history_length = (self._history_length + 1).clamp(max=self.window_size)
            valid = (torch.arange(self.window_size, device=self.device) >= self.window_size - self._history_length.unsqueeze(-1))
            means = (self._history * valid).sum(-1) / self._history_length.clamp_min(1)
            reward = reward + (means[0] + means[1]) / 2.0 * self._arm_temporal[owner] + (means[2] + means[3]) / 2.0 * self._grip_temporal[owner]
        solved = arm_solved & (grip_progress >= self.solved_threshold)
        self.previous_distance, self.previous_gripper = distance, gripper
        self.previous_rotation = rotation_distance
        self.distance, self.gripper = distance, gripper
        return reward, solved

    def reset(self, mask: torch.Tensor, points: torch.Tensor, gripper: torch.Tensor, first_gripper: torch.Tensor = None,
              rotation: Optional[torch.Tensor] = None) -> None:
        """
        Start a new episode in the worlds of mask (Rewarder.reset).

        :param points: (N, 4, 3) positions in the order of POINTS, of the first observation
        :param gripper: (N,) gripper metric of the first observation
        :param first_gripper: (N,) the value the original takes as the previous gripper metric before its
            first calculation (it only matters for the temporal reward); default: gripper
        :param rotation: (N,) rotation distance between object and goal (kinematics.rotation_distance) of the
            first observation; needed for chains with rotate or transform
        """
        self.owner = torch.where(mask, torch.zeros_like(self.owner), self.owner)
        distance = (points[self._rows, self._actual[self.owner]] - points[self._rows, self._goal[self.owner]]).norm(dim=-1)
        self.max_distance = torch.where(mask, distance, self.max_distance)
        self.previous_distance = torch.where(mask, distance, self.previous_distance)
        self.previous_gripper = torch.where(mask, gripper if first_gripper is None else first_gripper, self.previous_gripper)
        if self._temporal:
            self._history = torch.where(mask[None, :, None], torch.zeros_like(self._history), self._history)
            self._history_length = torch.where(mask, torch.zeros_like(self._history_length), self._history_length)
        if self._any_rot:
            first = torch.where(self._rot[self.owner], rotation, torch.zeros_like(distance))
            self.max_rotation = torch.where(mask, first, self.max_rotation)
            self.previous_rotation = torch.where(mask, first, self.previous_rotation)
        untouched = self.bonus_paid & ~mask
        self.bonus_paid = untouched.clone()
        # the original calculates one reward at reset, which fills the histories and the previous values
        keep = (self.previous_distance, self.previous_gripper, self.distance, self.gripper, self._history, self._history_length,
                self.previous_rotation, untouched)
        self._calculate(points, gripper, rotation)
        new = (self.previous_distance, self.previous_gripper, self.distance, self.gripper, self._history, self._history_length,
               self.previous_rotation, self.bonus_paid)
        merged = []
        for old, value in zip(keep, new):
            selector = mask[None, :, None] if value.dim() == 3 else mask
            merged.append(torch.where(selector, value, old))
        (self.previous_distance, self.previous_gripper, self.distance, self.gripper, self._history, self._history_length,
         self.previous_rotation, self.bonus_paid) = merged

    def compute(self, points: torch.Tensor, gripper: torch.Tensor, rotation: Optional[torch.Tensor] = None,
                allowed: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Rewarder.compute for all worlds.

        :param points: (N, 4, 3) positions in the order of POINTS, after the step
        :param gripper: (N,) gripper metric after the step
        :param rotation: (N,) rotation distance between object and goal after the step (chains that turn the object)
        :param allowed: (N,) bool, the verdict of the predicates of the active subgoal: a solved subgoal hands
            over (or the chain ends) only where it is True; default: everywhere
        :return: reward (N,) of the step for the network that acted, finished (N,) bool: the last subgoal is solved
        """
        reward, solved = self._calculate(points, gripper, rotation)
        if allowed is not None:
            solved = solved & allowed
        last = self.owner >= self.num_networks - 1
        finished = solved & last
        self.advance(solved & ~last, points, rotation)
        return reward, finished

    def rewards(self, points: torch.Tensor, gripper: torch.Tensor, rotation: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        The protoreward of the step for the active subgoal of every world, without any switch. For environments
        that decide by themselves when a subgoal is over (envs/composition_task.py) and then call advance().
        """
        return self._calculate(points, gripper, rotation)[0]

    def advance(self, switched: torch.Tensor, points: torch.Tensor, rotation: Optional[torch.Tensor] = None) -> None:
        """
        The worlds of `switched` go on to their next subgoal.

        :param points, rotation: as in compute(), as the subgoal that takes over sees them (its target may differ)
        """
        self.owner = torch.where(switched, self.owner + 1, self.owner)
        if not self.switch_penalty:
            # Rewarder._start_stage: the distance and the reward windows refer to the subgoal that takes over
            own = (points[self._rows, self._actual[self.owner]] - points[self._rows, self._goal[self.owner]]).norm(dim=-1)
            self.previous_distance = torch.where(switched, own, self.previous_distance)
            if self._any_rot:
                started = switched & self._rot[self.owner]
                self.max_rotation = torch.where(started, rotation, self.max_rotation)
                self.previous_rotation = torch.where(started, rotation, self.previous_rotation)
            self.bonus_paid = self.bonus_paid & ~switched
            if self._temporal:
                self._history = torch.where(switched[None, :, None], torch.zeros_like(self._history), self._history)
                self._history_length = torch.where(switched, torch.zeros_like(self._history_length), self._history_length)

    def state(self) -> Dict[str, torch.Tensor]:
        return {"owner": self.owner, "max_distance": self.max_distance, "previous_distance": self.previous_distance,
                "previous_gripper": self.previous_gripper}
