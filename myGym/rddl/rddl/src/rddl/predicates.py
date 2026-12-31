"""Concrete predicates over domain entities.

Each predicate declares its typed arguments in `_VARIABLES`, registers one or
more simulator capabilities via `_0_*` string keys (resolved to callables at
class definition; see SPECIFICATION section 3.5), and implements `__call__`
returning a bool. Only `decide()` (the cached `__call__`) is a legal evaluation
channel for predicates; `evaluate()` is not used here.

Some predicates pass resolved `.location` coordinates to their external
function (`Near`, `ObjectAt`); others pass the entity objects themselves
(`GripperAt`, `IsHolding`, ...) and rely on the simulator function to resolve
them.

The second half of the file holds the other predicates the myGym simulator can
check (myGym/envs/predicates.py), so that actions and domains can use every one
of them: `GripperClosed`, `GripperAway`, `Upright`, `Empty`, `Lifted`, `AtRest`,
`Touching`, `Inside`, `Far`, `Above`, `Below`, `LeftOf`, `RightOf`, `InFrontOf`,
`Behind`, `NextTo`. A domain written before they existed does not map their
simulator functions; they then get a stand-in that only fails when it is called,
which symbolic sampling never does.
"""
from typing import Any, Callable, ClassVar, Union

from rddl import Operand, Predicate, Variable
from rddl.core import Entity
from rddl.entities import (AbstractRotation, GraspableObject, Gripper, Location, LocationType,
                           ObjectEntity)


class SpatialPredicate(Predicate):
    """Semantic marker base for predicates about spatial relations (adds no behavior)."""

    def __init__(self, **kwds) -> None:
        """Forward to `Predicate`."""
        super().__init__(**kwds)


class Near(SpatialPredicate):
    """True when two locations are within `near_threshold` Euclidean distance."""

    _0_EDISTANCE_DISTANCE: ClassVar[Union[Callable, str]] = "euclidean_distance"
    _0_NEAR_THRESHOLD: ClassVar[Union[float, str]] = "near_threshold"
    _VARIABLES = {"object_A": Location, "object_B": Location}

    # def __init__(self, object_A: Variable[LocationType], object_B: Variable[LocationType]) -> None:
    def __init__(self, **kwds) -> None:
        """Bind `object_A`, `object_B` via `Predicate`."""
        super().__init__(**kwds)

    def __call__(self):
        """Return ``dist(object_A.location, object_B.location) < near_threshold``."""
        return Near._0_EDISTANCE_DISTANCE(self.object_A.location, self.object_B.location) < Near._0_NEAR_THRESHOLD


class GripperAt(SpatialPredicate):
    """True when the gripper is positioned at the given graspable object."""

    _0_GRIPPER_AT_CHECK: ClassVar[Union[Callable, str]] = "gripper_at"
    _VARIABLES = {"gripper": Gripper, "object": GraspableObject}

    def __init__(self, **kwds) -> None:
        """Bind `gripper`, `object` via `Predicate`."""
        super().__init__(**kwds)

    def __call__(self):
        """Return ``gripper_at(gripper, object)`` (entities passed through)."""
        return GripperAt._0_GRIPPER_AT_CHECK(self.gripper, self.object)


class GripperOpen(Predicate):
    """True when the gripper is open."""

    _0_GRIPPER_OPEN_CHECK: ClassVar[Union[Callable, str]] = "gripper_open"
    _VARIABLES = {"gripper": Gripper}

    def __init__(self, **kwds) -> None:
        """Bind `gripper` via `Predicate`."""
        super().__init__(**kwds)

    def __call__(self):
        """Return ``gripper_open(gripper)``."""
        return GripperOpen._0_GRIPPER_OPEN_CHECK(self.gripper)


class IsReachable(SpatialPredicate):
    """True when the location is within the gripper's reach."""

    _0_REACHABLE_TEST: ClassVar[Union[Callable, str]] = "is_reachable"
    _VARIABLES = {"gripper": Gripper, "location": Location}

    def __init__(self, **kwds) -> None:
        """Bind `gripper`, `location` via `Predicate`."""
        super().__init__(**kwds)

    def __call__(self):
        """Return ``is_reachable(gripper, location)`` (entities passed through)."""
        return IsReachable._0_REACHABLE_TEST(self.gripper, self.location)


class IsHolding(Predicate):
    """True when the gripper is holding the object."""

    _0_IS_HOLDING_FUNCTION: ClassVar[Union[Callable, str]] = "is_holding"
    _VARIABLES = {"gripper": Gripper, "object": ObjectEntity}

    def __init__(self, **kwds) -> None:
        """Bind `gripper`, `object` via `Predicate`."""
        super().__init__(**kwds)

    def __call__(self) -> Any:
        """Return ``is_holding(gripper, object)`` (entities passed through)."""
        return IsHolding._0_IS_HOLDING_FUNCTION(self.gripper, self.object)


class ObjectAt(SpatialPredicate):
    """True when the object is at the given location."""

    _0_OBJECT_AT_CHECK: ClassVar[Union[Callable, str]] = "object_at"
    _VARIABLES = {"object": ObjectEntity, "location": Location}

    def __init__(self, **kwds) -> None:
        """Bind `object`, `location` via `Predicate`."""
        super().__init__(**kwds)

    def __call__(self):
        """Return ``object_at(object, location)`` (entities passed through)."""
        return ObjectAt._0_OBJECT_AT_CHECK(self.object, self.location)


class ObjectAtPose(SpatialPredicate):
    """True when the object is at the given rotation/pose."""

    _0_OBJECT_AT_POSE_CHECK: ClassVar[Union[Callable, str]] = "object_at_pose"
    _VARIABLES = {"object": ObjectEntity, "angle": AbstractRotation}

    def __init__(self, **kwds) -> None:
        """Bind `object`, `angle` via `Predicate`."""
        super().__init__(**kwds)

    def __call__(self):
        """Return ``object_at_pose(object, angle)`` (entities passed through)."""
        return ObjectAtPose._0_OBJECT_AT_POSE_CHECK(self.object, self.angle)


class Exists(Predicate):
    """True when the given entity exists in the world."""

    _0_EXISTS_CHECK: ClassVar[Union[Callable, str]] = "exists"
    _VARIABLES = {"entity": Entity}

    def __init__(self, **kwds) -> None:
        """Bind `entity` via `Predicate`."""
        super().__init__(**kwds)

    def __call__(self):
        """Return ``exists(self.entity)``."""
        return Exists._0_EXISTS_CHECK(self.entity)


class OnTop(SpatialPredicate):
    """True when `object_A` rests on top of `object_B`."""

    _0_ON_TOP_CHECK: ClassVar[Union[Callable, str]] = "on_top"
    _VARIABLES = {"object_A": ObjectEntity, "object_B": ObjectEntity}

    def __init__(self, **kwds) -> None:
        """Bind `object_A`, `object_B` via `Predicate`."""
        super().__init__(**kwds)

    def __call__(self):
        """Return ``on_top(object_A, object_B)`` (entities passed through)."""
        return OnTop._0_ON_TOP_CHECK(self.object_A, self.object_B)


# ---------- the other predicates of the simulator ----------

def _simulator_predicate(name: str, key: str, variables: dict, doc: str, base: type = Predicate) -> type:
    """Create a predicate class that asks the simulator function mapped to `key`.

    The function gets the entities bound to `variables`, in their order. A domain that does
    not map `key` gets a stand-in that raises when it is called.
    """
    def missing(*args, **kwargs):
        raise NotImplementedError(f"the domain maps no simulator function '{key}' (needed by the predicate {name})")

    if key not in getattr(Operand, "_Operand__MAPPING", {}):
        Operand.set_mapping({key: missing})
    hook = f"_0_{key.upper()}_CHECK"

    def call(self):
        return getattr(type(self), hook)(*(getattr(self, argument) for argument in variables))

    call.__doc__ = f"Return ``{key}({', '.join(variables)})`` (entities passed through)."
    return type(name, (base,), {"__doc__": doc, "__module__": __name__, "__qualname__": name,
                                "_VARIABLES": dict(variables), hook: key, "__call__": call})


_OF_GRIPPER = {"gripper": Gripper}
_OF_GRIPPER_AND_OBJECT = {"gripper": Gripper, "object": ObjectEntity}
_OF_OBJECT = {"object": ObjectEntity}
_OF_TWO_OBJECTS = {"object_A": ObjectEntity, "object_B": ObjectEntity}

GripperClosed = _simulator_predicate(
    "GripperClosed", "gripper_closed", _OF_GRIPPER,
    "True when the gripper is closed. Not the negation of `GripperOpen`: a gripper can be neither.")
GripperAway = _simulator_predicate(
    "GripperAway", "gripper_away", _OF_GRIPPER_AND_OBJECT,
    "True when the gripper has left the object by a clear gap (stronger than NOT `GripperAt`).", SpatialPredicate)
Upright = _simulator_predicate(
    "Upright", "upright", _OF_OBJECT, "True when the object has not been tipped over.")
Empty = _simulator_predicate(
    "Empty", "empty", _OF_OBJECT, "True when no other object is inside the object.")
Lifted = _simulator_predicate(
    "Lifted", "lifted", _OF_OBJECT, "True when the object is raised above the height it started at.")
AtRest = _simulator_predicate(
    "AtRest", "at_rest", _OF_OBJECT, "True when the object lies still and is not carried by a gripper.")
Touching = _simulator_predicate(
    "Touching", "touching", _OF_TWO_OBJECTS, "True when the two objects touch.", SpatialPredicate)
Inside = _simulator_predicate(
    "Inside", "inside", _OF_TWO_OBJECTS, "True when `object_A` is inside `object_B`.", SpatialPredicate)
Far = _simulator_predicate(
    "Far", "far", _OF_TWO_OBJECTS, "True when the two objects are far apart.", SpatialPredicate)
Above = _simulator_predicate(
    "Above", "above", _OF_TWO_OBJECTS, "True when `object_A` is above `object_B`.", SpatialPredicate)
Below = _simulator_predicate(
    "Below", "below", _OF_TWO_OBJECTS, "True when `object_A` is below `object_B`.", SpatialPredicate)
LeftOf = _simulator_predicate(
    "LeftOf", "left_of", _OF_TWO_OBJECTS, "True when `object_A` is to the left of `object_B`.", SpatialPredicate)
RightOf = _simulator_predicate(
    "RightOf", "right_of", _OF_TWO_OBJECTS, "True when `object_A` is to the right of `object_B`.", SpatialPredicate)
InFrontOf = _simulator_predicate(
    "InFrontOf", "in_front_of", _OF_TWO_OBJECTS, "True when `object_A` is in front of `object_B`.", SpatialPredicate)
Behind = _simulator_predicate(
    "Behind", "behind", _OF_TWO_OBJECTS, "True when `object_A` is behind `object_B`.", SpatialPredicate)
NextTo = _simulator_predicate(
    "NextTo", "next_to", _OF_TWO_OBJECTS, "True when the two objects are close at a similar height.", SpatialPredicate)
