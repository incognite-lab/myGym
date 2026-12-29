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
