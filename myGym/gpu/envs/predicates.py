"""
The predicates of myGym/envs/predicates.py as tensors: one verdict per world, for N worlds at once.

A GPU task describes its worlds as a Scene (the gripper, and bodies by name: the object, the target,
the table), and TensorPredicates checks lists of predicates written exactly as in a PyBullet config
on it:

    checks = TensorPredicates({"subgoal1": ["GripperAt(apple1): True"],
                               "goal": ["GripperAt(apple1): True", "IsHolding(apple1): True"]},
                              names={"apple1": "object"}, bodies=("object", "target", "table"))
    holds = checks.check("goal", scene)                 # (N,) bool

Every predicate of the simulator is here under the same name (PREDICATES), with the same test on the
same quantities: positions, orientations, and boxes along the world's axes around each body, as
PyBullet's getAABB gives them. What differs:

    Touching    boxes only; the PyBullet check also asks the simulator for contact points
    Empty       looks at the bodies of the Scene, not at everything in the simulator
    AtRest      "carried" is the task's own record of the held object (the magnet)

unittest/test_predicate_layers.py runs both versions on the same random scenes and compares them.
"""
import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import torch

from myGym.gpu.sim.kinematics import quat_to_matrix, rotation_distance

# the values of myGym/envs/predicates.py and of Robot.check_gripper_status
TOLERANCE = 0.02            # touching boxes
TOLERANCE_DEG = 15          # Upright
CLOSE = 0.02                # Near, ObjectAt, GripperAt without a distance of the task
FAR = 2                     # Far
POSE_TOLERANCE_DEG = 15     # ObjectAtPose without a tolerance of the task
LIFT_HEIGHT = 0.03          # Lifted
REST_SPEED = 0.05           # AtRest, m/s
REST_TURN = 0.5             # AtRest, rad/s
AWAY = 0.1                  # GripperAway
HOLDING_DISTANCE = 0.15     # IsHolding
GRIPPER_CLOSED, GRIPPER_OPEN = 0.15, 0.85

_CALL = re.compile(r"\s*(\w+)\s*\((.*)\)\s*(?::\s*(True|False))?\s*")


@dataclass
class Body:
    """
    One body in every world.

    :param position: (N, 3) its origin
    :param orientation: (N, 4) quaternion x, y, z, w
    :param half: (N, 3) or (3,) half the sizes of the box around its shape, in its own frame; zeros
        for a body that is a pose only (a target without a collision shape)
    :param centre: (N, 3) or (3,) the centre of that box in its own frame
    :param velocity: (N, 6) linear and angular velocity, None for a body that never moves
    :param start: (N, 7) its pose when the episode started, None if that is not recorded
    :param held: (N,) bool, carried by the gripper now; None for a body that is never carried
    :param solid: it has a collision shape
    """
    position: torch.Tensor
    orientation: torch.Tensor
    half: Optional[torch.Tensor] = None
    centre: Optional[torch.Tensor] = None
    velocity: Optional[torch.Tensor] = None
    start: Optional[torch.Tensor] = None
    held: Optional[torch.Tensor] = None
    solid: bool = True

    def box(self):
        """Lowest and highest corner (N, 3) of the box along the world's axes around the body."""
        if self.half is None:
            return self.position, self.position
        rotation = quat_to_matrix(self.orientation)
        half = self.half.expand_as(self.position)
        centre = self.position if self.centre is None else \
            self.position + (rotation @ self.centre.expand_as(self.position).unsqueeze(-1)).squeeze(-1)
        extent = (rotation.abs() @ half.unsqueeze(-1)).squeeze(-1)
        return centre - extent, centre + extent


def table_body(num_envs: int, device, top: float = 0.0, size: float = 10.0) -> Body:
    """A table whose top is the plane at height `top`, as wide as the scene needs."""
    position = torch.tensor([0.0, 0.0, top - size], device=device).expand(num_envs, 3)
    orientation = torch.tensor([0.0, 0.0, 0.0, 1.0], device=device).expand(num_envs, 4)
    return Body(position, orientation, half=torch.full((3,), size, device=device))


@dataclass
class Scene:
    """
    What the predicates read.

    :param bodies: the bodies by the names the predicates can use
    :param gripper_position: (N, 3) the end-effector
    :param gripper_metric: (N,) 0 for a closed gripper, 1 for an open one (Robot.check_gripper_status)
    :param reachable: (6,) x_min, x_max, y_min, y_max, z_min, z_max the robot reaches (IsReachable)
    :param gripper_at_distance: metres within which the gripper is at an object (GripperAt)
    :param pose_tolerance_deg: degrees within which two orientations are the same (ObjectAtPose)
    """
    bodies: Dict[str, Body]
    gripper_position: torch.Tensor
    gripper_metric: torch.Tensor
    reachable: Optional[torch.Tensor] = None
    gripper_at_distance: float = CLOSE
    pose_tolerance_deg: float = POSE_TOLERANCE_DEG


# ---------- geometry ----------

def _overlap(low_a, high_a, low_b, high_b, dims: int = 3, tolerance: float = 0.0) -> torch.Tensor:
    return ((low_a[:, :dims] <= high_b[:, :dims] + tolerance) & (high_a[:, :dims] >= low_b[:, :dims] - tolerance)).all(dim=-1)


def _box_distance(low_a, high_a, low_b, high_b) -> torch.Tensor:
    """Smallest distance between two boxes (N,), 0 where they overlap."""
    return torch.maximum(torch.maximum(low_b - high_a, low_a - high_b), torch.zeros_like(low_a)).norm(dim=-1)


def _inside(point, low, high) -> torch.Tensor:
    return ((low <= point) & (point <= high)).all(dim=-1)


def _bottom_centre(low, high) -> torch.Tensor:
    return torch.cat(((low[:, :2] + high[:, :2]) / 2.0, low[:, 2:3]), dim=-1)


def _gap(scene: Scene, body: Body) -> torch.Tensor:
    return (scene.gripper_position - body.position).norm(dim=-1)


# ---------- the predicates ----------

def is_reachable(scene: Scene, a: Body) -> torch.Tensor:
    if scene.reachable is None:
        raise ValueError("IsReachable needs the area the robot reaches (Scene.reachable)")
    area = scene.reachable.reshape(3, 2)
    return _inside(a.position, area[:, 0], area[:, 1])


def gripper_at(scene: Scene, a: Body) -> torch.Tensor:
    return _gap(scene, a) < scene.gripper_at_distance


def gripper_away(scene: Scene, a: Body) -> torch.Tensor:
    return _gap(scene, a) > AWAY


def gripper_open(scene: Scene) -> torch.Tensor:
    return scene.gripper_metric >= GRIPPER_OPEN


def gripper_closed(scene: Scene) -> torch.Tensor:
    return scene.gripper_metric <= GRIPPER_CLOSED


def is_holding(scene: Scene, a: Body) -> torch.Tensor:
    return gripper_closed(scene) & (_gap(scene, a) <= HOLDING_DISTANCE)


def upright(scene: Scene, a: Body) -> torch.Tensor:
    if a.start is None:
        raise ValueError("Upright needs the orientation the body started the episode with (Body.start)")
    up_then = quat_to_matrix(a.start[:, 3:7])[:, :, 2]
    up_now = quat_to_matrix(a.orientation)[:, :, 2]
    angle = torch.acos((up_then * up_now).sum(dim=-1).clamp(-1.0, 1.0))
    return torch.rad2deg(angle) <= TOLERANCE_DEG


def empty(scene: Scene, a: Body) -> torch.Tensor:
    low, high = a.box()
    verdict = torch.ones(a.position.shape[0], dtype=torch.bool, device=a.position.device)
    for other in scene.bodies.values():
        if other is a or not other.solid:
            continue
        verdict = verdict & ~_inside(_bottom_centre(*other.box()), low, high)
    return verdict


def lifted(scene: Scene, a: Body) -> torch.Tensor:
    if a.start is None:
        raise ValueError("Lifted needs the height the body started the episode at (Body.start)")
    return a.position[:, 2] - a.start[:, 2] > LIFT_HEIGHT


def at_rest(scene: Scene, a: Body) -> torch.Tensor:
    still = torch.ones(a.position.shape[0], dtype=torch.bool, device=a.position.device)
    if a.velocity is not None:
        still = (a.velocity[:, :3].norm(dim=-1) < REST_SPEED) & (a.velocity[:, 3:6].norm(dim=-1) < REST_TURN)
    return still if a.held is None else still & ~a.held


def touching(scene: Scene, a: Body, b: Body) -> torch.Tensor:
    return _overlap(*a.box(), *b.box(), tolerance=TOLERANCE)


def above(scene: Scene, a: Body, b: Body) -> torch.Tensor:
    low_a, high_a = a.box()
    low_b, high_b = b.box()
    return (low_a[:, 2] + TOLERANCE > high_b[:, 2]) & _overlap(low_a, high_a, low_b, high_b, dims=2)


def below(scene: Scene, a: Body, b: Body) -> torch.Tensor:
    return above(scene, b, a)


def on_top(scene: Scene, a: Body, b: Body) -> torch.Tensor:
    if not a.solid:                     # a target without a shape cannot rest on anything: it is above it
        return above(scene, a, b)
    low_a, high_a = a.box()
    low_b, high_b = b.box()
    centre = (low_a[:, :2] + high_a[:, :2]) / 2.0
    return ((low_a[:, 2] - high_b[:, 2]).abs() < TOLERANCE) & _inside(centre, low_b[:, :2], high_b[:, :2])


def inside(scene: Scene, a: Body, b: Body) -> torch.Tensor:
    return _inside(_bottom_centre(*a.box()), *b.box())


def near(scene: Scene, a: Body, b: Body) -> torch.Tensor:
    return _box_distance(*a.box(), *b.box()) < CLOSE


def far(scene: Scene, a: Body, b: Body) -> torch.Tensor:
    return _box_distance(*a.box(), *b.box()) > FAR


def object_at(scene: Scene, a: Body, b: Body) -> torch.Tensor:
    return (a.position - b.position).norm(dim=-1) < CLOSE


def object_at_pose(scene: Scene, a: Body, b: Body) -> torch.Tensor:
    return torch.rad2deg(2.0 * rotation_distance(a.orientation, b.orientation)) <= scene.pose_tolerance_deg


def left_of(scene: Scene, a: Body, b: Body) -> torch.Tensor:
    return a.box()[0][:, 1] >= b.box()[1][:, 1] - TOLERANCE


def right_of(scene: Scene, a: Body, b: Body) -> torch.Tensor:
    return left_of(scene, b, a)


def in_front_of(scene: Scene, a: Body, b: Body) -> torch.Tensor:
    return a.box()[1][:, 0] <= b.box()[0][:, 0] + TOLERANCE


def behind(scene: Scene, a: Body, b: Body) -> torch.Tensor:
    return in_front_of(scene, b, a)


def next_to(scene: Scene, a: Body, b: Body) -> torch.Tensor:
    low_a, high_a = a.box()
    low_b, high_b = b.box()
    similar_height = (low_a[:, 2] <= high_b[:, 2] + TOLERANCE) & (low_b[:, 2] <= high_a[:, 2] + TOLERANCE)
    return similar_height & (_box_distance(low_a, high_a, low_b, high_b) < 3 * CLOSE)


# name in a config -> (number of arguments, check(scene, *bodies) -> (N,) bool)
PREDICATES = {
    "IsReachable": (1, is_reachable), "GripperAt": (1, gripper_at), "GripperAway": (1, gripper_away),
    "GripperOpen": (0, gripper_open), "GripperClosed": (0, gripper_closed), "IsHolding": (1, is_holding),
    "Upright": (1, upright), "Empty": (1, empty), "Lifted": (1, lifted), "AtRest": (1, at_rest),
    "Touching": (2, touching), "OnTop": (2, on_top), "Inside": (2, inside), "Near": (2, near), "Far": (2, far),
    "ObjectAt": (2, object_at), "ObjectAtPose": (2, object_at_pose), "Above": (2, above), "Below": (2, below),
    "LeftOf": (2, left_of), "RightOf": (2, right_of), "InFrontOf": (2, in_front_of), "Behind": (2, behind),
    "NextTo": (2, next_to),
}
PREDICATE_ALIASES = {"Reachable": "IsReachable"}
PREDICATE_NAMES = tuple(PREDICATES)
# "GripperOpen(): False" asks for a closed gripper and the other way round (the gripper has a neutral state)
_GRIPPER_OPPOSITE = {"GripperOpen": "GripperClosed", "GripperClosed": "GripperOpen"}


@dataclass(frozen=True)
class Call:
    """One predicate of a list: its name in PREDICATES, the bodies it is about, and whether it has to be false."""
    name: str
    bodies: tuple
    negated: bool
    text: str = field(compare=False, default="")

    def holds(self, scene: Scene) -> torch.Tensor:
        """(N,) bool: the predicate has the asked value in each world."""
        missing = [body for body in self.bodies if body not in scene.bodies]
        if missing:
            raise ValueError(f"{self.text}: the scene has no body named {', '.join(missing)}; it has: {', '.join(scene.bodies)}")
        verdict = PREDICATES[self.name][1](scene, *(scene.bodies[body] for body in self.bodies))
        return ~verdict if self.negated else verdict


def parse(text: str, names: Optional[dict] = None, bodies: Optional[Sequence[str]] = None) -> Call:
    """
    Read one predicate written as in a config: "Near(apple1,banana1): True".

    :param names: the scene's name for an object named otherwise in the config, e.g. {"apple1": "object"}
    :param bodies: the names the scene has; with them an unknown object is an error here, not at the first check
    """
    match = _CALL.fullmatch(text)
    if match is None:
        raise ValueError(f"Invalid predicate format: {text}")
    name = PREDICATE_ALIASES.get(match.group(1), match.group(1))
    negated = match.group(3) == "False"
    if negated and name in _GRIPPER_OPPOSITE:
        name, negated = _GRIPPER_OPPOSITE[name], False
    if name not in PREDICATES:
        raise ValueError(f"Unknown predicate: {match.group(1)}; known: {', '.join(PREDICATE_NAMES)}")
    arguments = tuple((names or {}).get(argument.strip(), argument.strip()) for argument in match.group(2).split(",") if argument.strip())
    if len(arguments) != PREDICATES[name][0]:
        raise ValueError(f"{match.group(1)} expects {PREDICATES[name][0]} argument(s), got {list(arguments)}")
    unknown = [argument for argument in arguments if bodies is not None and argument not in bodies]
    if unknown:
        raise ValueError(f"{text.strip()}: no body named {', '.join(unknown)} in the scene; there are: {', '.join(bodies)}")
    return Call(name, arguments, negated, text.strip())


class TensorPredicates:
    """
    The predicate lists of a task ("init", "subgoal1", ..., "goal"), checked on a Scene.

    :param predicates: the lists by their key, as the "predicates" entry of a config holds them (that
        entry itself, a list with one dictionary, is taken too)
    :param names: the scene's name for an object named otherwise in the lists
    :param bodies: the names the scene has, to refuse unknown objects at once
    """

    def __init__(self, predicates, names: Optional[dict] = None, bodies: Optional[Sequence[str]] = None):
        if isinstance(predicates, (list, tuple)):
            if len(predicates) != 1:
                raise ValueError("the predicates of one task are expected (a dictionary, or a list holding one)")
            predicates = predicates[0]
        self.lists: Dict[str, List[Call]] = {key: [parse(text, names, bodies) for text in texts]
                                             for key, texts in (predicates or {}).items()}

    def check(self, key: str, scene: Scene) -> torch.Tensor:
        """(N,) bool: every predicate of the list holds; true everywhere for a list that is missing or empty."""
        verdict = torch.ones(scene.gripper_metric.shape[0], dtype=torch.bool, device=scene.gripper_metric.device)
        for call in self.lists.get(key, ()):
            verdict = verdict & call.holds(scene)
        return verdict

    def failed(self, key: str, scene: Scene) -> Dict[str, torch.Tensor]:
        """For each predicate of the list, as written: (N,) bool, true where it does not hold."""
        return {call.text: ~call.holds(scene) for call in self.lists.get(key, ())}

    @staticmethod
    def key_of(stage: int, stages: int) -> str:
        """The list that is checked after the ProtoAction at position `stage` of a chain of `stages`."""
        return "goal" if stage == stages - 1 else f"subgoal{stage + 1}"

    def after(self, stage: torch.Tensor, stages: int, scene: Scene) -> torch.Tensor:
        """
        (N,) bool: the list of the ProtoAction each world is in holds.

        :param stage: (N,) long, the position in the chain every world is at
        :param stages: the length of the chain
        """
        verdict = torch.ones_like(stage, dtype=torch.bool)
        for position in range(stages):
            key = self.key_of(position, stages)
            if self.lists.get(key):
                verdict = torch.where(stage == position, self.check(key, scene), verdict)
        return verdict


def names_of(config: dict) -> dict:
    """The scene names of a config's objects: its manipulated object is "object", its goal object "target"."""
    objects = config["task_objects"][0]
    return {objects["init"]["obj_name"]: "object", objects["goal"]["obj_name"]: "target"}
