"""
The hand-written reward of the single-network baselines for N worlds at once: a tensor port of
envs/rewards.py::HandcraftedReward (see there for where the terms come from).

    potential = - reach * |gripper - object|
                + close * closedness of the gripper (within grasp range, or anywhere with "close_anywhere")
                + grasp * 1 while the object is held
                - move  * |object - goal|
                + turn  * the rotation term of the task
    reward    = potential now - potential one step ago (+ success when the goal test passes)

Rotation term: AGM none; AGR -rotation distance from the start, or with "turn_while_held"
(pi/2 - rotation distance) while the object is held; AGMR (pi/2 - rotation distance) * nearness to
the target position, where nearness grows from 0 at TURN_ZONE metres to 1 at the target.
"""
import math
from typing import Optional

import torch


class HandcraftedReward:
    WEIGHTS = {"reach": 1.0, "close": 0.5, "grasp": 1.0, "move": 10.0, "turn": 4.0, "success": 5.0}
    GRASP_RANGE = 0.1
    TURN_ZONE = 0.1
    VARIANTS = ("AGM", "AGR", "AGMR")

    def __init__(self, variant: str, num_envs: int, device="cpu", settings: Optional[dict] = None):
        if variant not in self.VARIANTS:
            raise ValueError(f"No hand-crafted reward is written for the task {variant}. Written ones: {', '.join(self.VARIANTS)}")
        settings = settings or {}
        unknown = (set(settings) - {"weights", "close_anywhere", "turn_while_held"}
                   | set(settings.get("weights", {})) - set(self.WEIGHTS))
        if unknown:
            raise ValueError(f"Unknown settings of the hand-crafted reward: {', '.join(sorted(unknown))}")
        self.variant = variant
        self.weights = dict(self.WEIGHTS, **settings.get("weights", {}))
        self.close_anywhere = bool(settings.get("close_anywhere", False))
        self.turn_while_held = bool(settings.get("turn_while_held", False))
        self.previous = torch.zeros(num_envs, device=device)

    def potential(self, gripper_to_object: torch.Tensor, object_to_goal: torch.Tensor, openness: torch.Tensor,
                  held: torch.Tensor, rotation: torch.Tensor) -> torch.Tensor:
        """
        :param gripper_to_object, object_to_goal: (N,) distances in metres
        :param openness: (N,) gripper metric, 0 closed ... 1 open
        :param held: (N,) bool, the magnet holds the object
        :param rotation: (N,) rotation distance between object and goal (half the angle, as Task.calc_rot_quat)
        """
        weights, grasp = self.weights, held.float()
        close = 1.0 - openness
        if not self.close_anywhere:
            close = close * (gripper_to_object <= self.GRASP_RANGE).float()
        if self.variant == "AGR" and self.turn_while_held:
            turn = (math.pi / 2 - rotation) * grasp
        elif self.variant == "AGR":
            turn = -rotation
        elif self.variant == "AGMR":
            turn = (math.pi / 2 - rotation) * (1.0 - object_to_goal / self.TURN_ZONE).clamp_min(0.0)
        else:
            turn = torch.zeros_like(rotation)
        return (-weights["reach"] * gripper_to_object + weights["close"] * close + weights["grasp"] * grasp
                - weights["move"] * object_to_goal + weights["turn"] * turn)

    def reset(self, mask: torch.Tensor, *state) -> None:
        """Start a new episode in the worlds of mask; state as in potential()."""
        self.previous = torch.where(mask, self.potential(*state), self.previous)

    def compute(self, *state, goal_reached: torch.Tensor) -> torch.Tensor:
        """The reward of the step that led to this state; state as in potential()."""
        potential = self.potential(*state)
        reward = potential - self.previous + self.weights["success"] * goal_reached.float()
        self.previous = potential
        return reward


class StagedHandcrafted:
    """
    The hand-written reward of a single network for a chain of any length (envs/composition_task.py).
    The chain is cut at its milestones; every part has a potential written for it, and the reward of a
    step is the change of the potential of the part the step was made in, plus "milestone" for every
    milestone passed and "success" when the last one is passed.

        approach   - reach * |gripper - object|                        + close * openness
        grasp      - reach * |gripper - object|                        + close * closedness
        move       - move  * |object - target|                         + close * closedness
        drop       - move  * |object - target|                         + close * openness
        withdraw   - reach * |gripper - start| - move * |object - target| + close * openness
        rotate     - move  * |object - target| - turn * rotation       + close * closedness

    :param chain: the letters of the chain, e.g. "AGMDWAGR"
    """
    WEIGHTS = {"reach": 1.0, "close": 0.5, "move": 10.0, "turn": 4.0, "milestone": 1.0, "success": 5.0}
    #: per letter: weights of (gripper-object, object-target, gripper-start, rotation), and whether the gripper is to be open
    TERMS = {"A": (("reach", None, None, None), True), "G": (("reach", None, None, None), False),
             "M": ((None, "move", None, None), False), "D": ((None, "move", None, None), True),
             "W": ((None, "move", "reach", None), True), "R": ((None, "move", None, "turn"), False),
             "T": ((None, "move", None, "turn"), False), "F": ((None, "move", None, None), False)}

    def __init__(self, chain: str, num_envs: int, device="cpu", settings: Optional[dict] = None):
        settings = settings or {}
        unknown = set(settings) - {"weights"} | set(settings.get("weights", {})) - set(self.WEIGHTS)
        if unknown:
            raise ValueError(f"Unknown settings of the staged hand-written reward: {', '.join(sorted(unknown))}")
        missing = [letter for letter in chain if letter not in self.TERMS]
        if missing:
            raise ValueError(f"No hand-written potential for the ProtoActions {missing}")
        self.chain = chain
        self.weights = dict(self.WEIGHTS, **settings.get("weights", {}))
        weight = lambda name: 0.0 if name is None else self.weights[name]
        self._distance = torch.tensor([[weight(name) for name in self.TERMS[letter][0]] for letter in chain], device=device)
        self._open = torch.tensor([self.TERMS[letter][1] for letter in chain], dtype=torch.bool, device=device)
        self.previous = torch.zeros(num_envs, device=device)

    def potential(self, stage: torch.Tensor, gripper_to_object: torch.Tensor, object_to_goal: torch.Tensor,
                  gripper_to_start: torch.Tensor, rotation: torch.Tensor, openness: torch.Tensor) -> torch.Tensor:
        """
        :param stage: (N,) long, the part of the chain every world is in
        :param gripper_to_object, object_to_goal, gripper_to_start: (N,) distances in metres
        :param rotation: (N,) rotation distance between object and target
        :param openness: (N,) gripper metric, 0 closed ... 1 open
        """
        weights = self._distance[stage]
        distances = torch.stack((gripper_to_object, object_to_goal, gripper_to_start, rotation), dim=1)
        gripper = torch.where(self._open[stage], openness, 1.0 - openness)
        return -(weights * distances).sum(dim=1) + self.weights["close"] * gripper

    def start(self, mask: torch.Tensor, stage: torch.Tensor, *state) -> None:
        """The worlds of mask start a part of the chain (a new episode, or the part after a milestone); state as in potential()."""
        self.previous = torch.where(mask, self.potential(stage, *state), self.previous)

    def compute(self, stage: torch.Tensor, *state, passed: torch.Tensor, success: torch.Tensor) -> torch.Tensor:
        """
        The reward of the step that led to this state.

        :param stage: the part of the chain the step was made in
        :param passed: (N,) bool, the milestone of that part was passed in this step
        :param success: (N,) bool, it was the last one
        """
        potential = self.potential(stage, *state)
        reward = potential - self.previous + self.weights["milestone"] * passed.float() + self.weights["success"] * success.float()
        self.previous = potential
        return reward
