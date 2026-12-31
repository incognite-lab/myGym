from time import time
from typing import Callable, Optional, TypeVar

import numpy as np

from rddl import Operand, Variable


def time_function(f: Callable, *args, **kwargs):
    start = time()
    result = f(*args, **kwargs)
    end = time()
    return end - start, result


def euclidean_distance(point_A: np.ndarray, point_B: np.ndarray) -> float:
    return np.linalg.norm(np.array(point_A) - np.array(point_B))


def is_holding(gripper, obj) -> bool:
    return bool(np.linalg.norm(gripper.location - obj.location) < NEAR_THRESHOLD)


NEAR_THRESHOLD = 0.1

mapping = {
    "is_holding": is_holding,
    "euclidean_distance": euclidean_distance,
    "is_reachable": lambda g, o: True,
    "near_threshold": NEAR_THRESHOLD,
    "gripper_at": lambda g, o: g.location == o.location,
    "gripper_open": lambda g: np.random.random() < 0.5,
    "object_at": lambda g, o: g.location == o.location,
    "object_at_pose": lambda o, a: True,
    "exists": lambda e: True,
    "on_top": lambda a, b: np.random.random() < 0.5,
    # the other predicates of the myGym simulator, here on the positions of the toy objects (x, y, z)
    "gripper_closed": lambda g: np.random.random() < 0.5,
    "gripper_away": lambda g, o: bool(np.linalg.norm(g.location - o.location) > NEAR_THRESHOLD),
    "upright": lambda o: True,
    "empty": lambda o: True,
    "lifted": lambda o: bool(o.location[2] > NEAR_THRESHOLD),
    "at_rest": lambda o: True,
    "touching": lambda a, b: bool(np.linalg.norm(a.location - b.location) < NEAR_THRESHOLD),
    "inside": lambda a, b: bool(np.linalg.norm(a.location - b.location) < NEAR_THRESHOLD),
    "far": lambda a, b: bool(np.linalg.norm(a.location - b.location) > 10 * NEAR_THRESHOLD),
    "above": lambda a, b: bool(a.location[2] > b.location[2]),
    "below": lambda a, b: bool(a.location[2] < b.location[2]),
    "left_of": lambda a, b: bool(a.location[1] > b.location[1]),
    "right_of": lambda a, b: bool(a.location[1] < b.location[1]),
    "in_front_of": lambda a, b: bool(a.location[0] < b.location[0]),
    "behind": lambda a, b: bool(a.location[0] > b.location[0]),
    "next_to": lambda a, b: bool(np.linalg.norm(a.location - b.location) < 3 * NEAR_THRESHOLD),
    "distance_reward": lambda g, o: np.random.random(),
    "gripper_open_reward": lambda g: np.random.random(),
    "gripper_close_reward": lambda g: np.random.random(),
    "rotate_reward": lambda g, o: np.random.random(),
}

Operand.set_mapping(mapping)

from rddl import AtomicAction, Entity, Reward
from rddl.actions import Approach
from rddl.entities import GraspableObject, Gripper, Location, ObjectEntity
from rddl.operators import NotOp
from rddl.predicates import IsHolding, Near

# CONSTANTS

# END OF CUSTOM FUNCTIONS & VARIABLES


class EnvObjectProxy:  # This should be replaced by EnvObject from myGym

    def __init__(self, **kwds):
        super().__init__()
        self._name = self.reference
        self._position = np.random.randn(3)
        self._orientation = np.random.randn(3)

    def set_position(self, position: np.ndarray):
        self._position = position

    def set_orientation(self, orientation: np.ndarray):
        self._orientation = orientation

    def get_position(self) -> np.ndarray:
        return self._position

    def get_orientation(self) -> np.ndarray:
        return self._orientation

    def get_position_and_orientation(self) -> tuple[np.ndarray, np.ndarray]:
        return self.get_position(), self.get_orientation()

    def get_name(self) -> str:
        return self._name

    def get_uuid(self) -> str:
        return self.name + "_uuid"


class EnvSimulator:  # This should be replaced by actual env from myGym
    """Simulates the simulation environment"""

    def __init__(self, list_of_objects: list[EnvObjectProxy]):
        self._objects = list_of_objects

    def reset(self):
        pass

    def step(self, action):
        # generate observation
        obs = {}
        for obj in self._objects:
            obj.set_position(np.random.randn(3))  # randomly jiggle the object about
            obj.set_orientation(np.random.randn(3))
            obs[obj.get_name()] = obj
        return obs


class Observer:  # This class serves merely as a container & memory for current observation

    def __init__(self):
        self.obs = None

    def set_observation(self, obs):
        self.obs = obs

    def get_observation(self):
        return self.obs


Entity.set_observation_getter(lambda self: self)
Location.monkey_patch(Location._get_location, lambda self: self.get_position())


class Apple(GraspableObject, EnvObjectProxy):

    def __init__(self, reference: Optional[str] = None, kind: str = "RedDelicious"):
        super().__init__(self._get_generic_reference() if reference is None else reference, "apple")
        self._kind = kind


class Bowl(GraspableObject, EnvObjectProxy):

    def __init__(self, reference: Optional[str] = None):
        super().__init__(self._get_generic_reference() if reference is None else reference, "bowl")


class Orange(GraspableObject, EnvObjectProxy):

    def __init__(self, reference: Optional[str] = None):
        super().__init__(self._get_generic_reference() if reference is None else reference, "orange")


class Can(GraspableObject, EnvObjectProxy):

    def __init__(self, reference: Optional[str] = None):
        super().__init__(self._get_generic_reference() if reference is None else reference, "can")


class Tuna_Can(GraspableObject, EnvObjectProxy):

    def __init__(self, reference: Optional[str] = None):
        super().__init__(self._get_generic_reference() if reference is None else reference, "tuna_can")


class Banana(GraspableObject, EnvObjectProxy):

    def __init__(self, reference: Optional[str] = None):
        super().__init__(self._get_generic_reference() if reference is None else reference, "banana")


class Kostka(GraspableObject, EnvObjectProxy):

    def __init__(self, reference: Optional[str] = None):
        super().__init__(self._get_generic_reference() if reference is None else reference, "kostka")


class CerealBox(GraspableObject, EnvObjectProxy):

    def __init__(self, reference: Optional[str] = None):
        super().__init__(self._get_generic_reference() if reference is None else reference, "cereal_box")


class TiagoGripper(Gripper, EnvObjectProxy):

    def __init__(self, reference: Optional[str] = None):
        super().__init__("gripper_tiago" if reference is None else reference)
        # self._is_holding_predicate = IsHolding(self)


# @pytest.fixture
def create_approach_action() -> AtomicAction:
    a = Approach()
    return a


# @pytest.fixture
def create_gripper_and_apple() -> dict[str, Entity]:
    gripper_name = "tiago_gripper"
    apple_name = "apple_01"

    t_gripper = TiagoGripper(gripper_name)
    apple = Apple(apple_name)
    objects_for_approach = {
        "gripper": t_gripper,
        "object": apple
    }

    return objects_for_approach
