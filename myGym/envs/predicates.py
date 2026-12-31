"""
this file contains
1. geometry helpers
2. predicate classes
3. predicate parsing/resolving


The implemented predicates are:
 predicates of the gripper (the gripper itself is not written in a config: GripperAt(obj)):
    IsReachable (G)   (old name: Reachable)
    GripperAt
     -see ObjectAt
    GripperAway
    GripperStatus
     -GripperClosed, GripperOpen
    IsHolding

 predicates of one object:
    Upright
    Empty
    Lifted
    AtRest

 predicates of two objects:
    Touching
    OnTop     (G)
    Inside    (G)
    Near
    Far
    ObjectAt  (G)
    ObjectAtPose
    Above     (G)
    Below     (G)
    LeftOf    (G)
    RightOf   (G)
    InFrontOf (G)
    Behind    (G)
    NextTo    (G)

 - (G) = able to generate sampling area for placing objects
 - PREDICATES is the table of all of them by the name used in a config; PREDICATE_NAMES lists the names.
   The same names exist in the task generator (rddl/rddl/src/rddl/predicates.py), in the translation of
   generated tasks (rddl/rddl_to_mygym.py) and as tensors for the GPU tasks (gpu/envs/predicates.py);
   unittest/test_predicate_layers.py checks that the four agree.

Predicate checkers:
 PredicateResolver and its child classes:
    InitPredicateResolver
     -able to generate area for placing objects
    GoalPredicateResolver
    SubgoalPredicateResolver
"""

"""
Problems with the current logic:
  Any area can only be rectangular
    - objs represented as bounding boxes
    - reachable area not accurate
    - negation cannot be represented mathematically (cannot substract inner rectangle
      from area because the area can be only represented as full rectangle)
    - position of already sampled objects cannot be excluded form sampling area
        -> hight chance of collision from sampling NextTo(obj1, obj2), it is solved
           by randomly selecting side, but in cost of big limitation (see NextTo)
"""

import os
import numpy as np
import random
import re
from dataclasses import dataclass
from abc import ABC, abstractmethod
from functools import partial

from myGym.envs import env_object
from myGym.utils.helpers import get_workspace_dict, get_robot_dict


# Area format: [x_min, x_max, y_min, y_max, z_min, z_max]
Area = list[float]

# Point/corner point format: [x, y, z] | (x, y, z)
Point3D = list[float] | tuple[float, float, float]

# Bounding box format: ((x_min, y_min, z_min), (x_max, y_max, z_max))
BBox = tuple[Point3D, Point3D]

# TODO might need tuning
TOLERANCE = 0.02       # tolerance for touching bounding boxes
TOLERANCE_DEG = 15     # rotation tolerance for upright position
CLOSE = 0.02           # max dist to be close enough
FAR = 2                # min dist to be far enough
MAX_HEIGHT = 0.5         # max sampling height for above predicate
POSE_TOLERANCE_DEG = 15  # ObjectAtPose: largest angle between the two orientations
LIFT_HEIGHT = 0.03       # Lifted: metres above the height the object started the episode at
REST_SPEED = 0.05        # AtRest: largest speed of the object in m/s ...
REST_TURN = 0.5          # ... and largest turning speed in rad/s
AWAY = 0.1               # GripperAway: the gripper is further than this from the object (m)


# ---------- area / geometry helpers ----------

def get_unconstrained_area() -> Area:
    """
    Return an unconstrained 3D area for sampling objects
    """
    return [-2, 2,
            -2, 2,
            -2, 2]

def get_range_intersection(area_a: Area, area_b: Area) -> Area|None:
    """
    Return intersection of two 3D areas, None if no overlap
    """
    intersection = []

    for i in range(0, 6, 2):
        min_val = max(area_a[i], area_b[i])
        max_val = min(area_a[i + 1], area_b[i + 1])

        if min_val > max_val:
            # No overlap for this axis
            return None

        intersection.extend([min_val, max_val])

    return intersection

def aabb_overlap(min_a: Point3D, max_a: Point3D, min_b: Point3D, max_b: Point3D,
                 dims: int = 3, tolerance: float = 0.0) -> bool:
    """
    Return True if two AABBs overlap (or are within tolerance)

    dims=2 checks overlap only in x, y
    dims=3 checks overlap in x, y, and z
    """
    return all(
        min_a[i] <= max_b[i] + tolerance and
        max_a[i] >= min_b[i] - tolerance
        for i in range(dims)
    )

def get_aabb_distance(min_a: Point3D, max_a: Point3D,
    min_b: Point3D, max_b: Point3D,) -> float:
    """
    Return min Euclidean distance between two AABBs, 0 if overlap
    """
    dx = max(min_b[0] - max_a[0], min_a[0] - max_b[0], 0.0)
    dy = max(min_b[1] - max_a[1], min_a[1] - max_b[1], 0.0)
    dz = max(min_b[2] - max_a[2], min_a[2] - max_b[2], 0.0)

    return float(np.sqrt(dx * dx + dy * dy + dz * dz))

def get_point_distance(pos1: Point3D, pos2:Point3D) -> float:
    """
    Return Euclidean distance between two 3D points
    """
    pos1 = np.asarray(pos1, dtype=float)
    pos2 = np.asarray(pos2, dtype=float)

    return float(np.linalg.norm(pos1 - pos2))

def pos_inside_area(pos: Point3D, area: Area|BBox) -> bool:
    """
    Return True if a position is inside area
    """
    if isinstance(area[0], (int, float)):
        return (
            area[0] <= pos[0] <= area[1] and
            area[2] <= pos[1] <= area[3] and
            area[4] <= pos[2] <= area[5]
        )
    else:
        return (
            area[0][0] <= pos[0] <= area[1][0] and
            area[0][1] <= pos[1] <= area[1][1] and
            area[0][2] <= pos[2] <= area[1][2]
        )

def get_bounding_box_limits(obj) -> BBox:
    """
    Return AABB min and max corners for object

    For table_complex, manually defined desk area is used instead of
    full object bounding box
    """
    ws_dict = get_workspace_dict()
    if obj.name in ws_dict:
        obj_min, obj_max = get_desk_bounding_box(obj)
    else:
        obj_min, obj_max = obj.get_bounding_box()[0], obj.get_bounding_box()[4]
    return obj_min, obj_max

def get_object_extent_from_urdf(obj1_urdf: str, pybullet_client, env=None) -> tuple[Point3D, Point3D, Point3D]:
    """
    Briefly spawn obj1 to measure its own bounding box and origin position.
    Used by predicates that need to know obj1's size before placing it
    (e.g. to offset a sampling boundary by obj1's own extent).
    Returns (obj_min, obj_max, obj_pos).
    """
    if os.path.splitext(os.path.basename(obj1_urdf))[0] == "towertarget":
        obj1_urdf = env._get_urdf_filename("kostka")

    temp_obj = env_object.EnvObject(
        obj1_urdf,
        position=[0.0, 0.0, 1.0],
        orientation=[0.0, 0.0, 0.0, 1.0],
        pybullet_client=pybullet_client,
        fixed=True,
    )

    obj_min, obj_max = get_bounding_box_limits(temp_obj)
    obj_pos = temp_obj.get_position()
    pybullet_client.removeBody(temp_obj.uid)

    return obj_min, obj_max, obj_pos

def get_edge_offset_from_urdf(obj1_urdf: str, pybullet_client, axis: int, edge: str, env=None) -> float:
    """
    Return the distance from obj1's own origin to one edge of its bounding
    box. axis: 0=X, 1=Y, 2=Z. edge: "min" or "max".
    """
    obj_min, obj_max, obj_pos = get_object_extent_from_urdf(obj1_urdf, pybullet_client, env)
    return (obj_pos[axis] - obj_min[axis]) if edge == "min" else (obj_max[axis] - obj_pos[axis])

def get_desk_area(table_obj) -> Area:
    """
    Return manually defined desk operation area
    The table rotation is not applied.
    """
    ws_dict = get_workspace_dict()
    desk_dim = np.array(ws_dict[table_obj.name]["desk_dim"])
    table_pos = np.repeat(table_obj.get_position(), 2)
    desk_area = table_pos + desk_dim
    return desk_area.tolist()

def get_desk_bounding_box(table_obj) -> BBox:
    """
    Return min and max corners of the manually defined desk area
    """
    desk_area = get_desk_area(table_obj)
    obj_min = (desk_area[0], desk_area[2], desk_area[4])
    obj_max = (desk_area[1], desk_area[3], desk_area[5])
    return obj_min, obj_max

def get_desk_sampling_area(table_obj) -> BBox:
    """
    Return area on top of table desk for sampling
    """
    # TODO sampling border needs tuning
    ws_dict = get_workspace_dict()
    sampling_border = ws_dict[table_obj.name]["desk_sampling_border"]
    obj_min, obj_max = get_desk_bounding_box(table_obj)

    obj_min = np.array(obj_min) + np.array(sampling_border)
    obj_max = np.array(obj_max) - np.array(sampling_border)
    return obj_min, obj_max



# ---------- predicate classes ----------

class Predicate(ABC):
    """
    Base class for predicates
    """

    @abstractmethod
    def check(self, *args) -> bool:
        """
        Return True if the predicate is satisfied
        """
        raise NotImplementedError

class AreaPredicate(Predicate):
    """
    Base class for predicates that can also produce sampling area
    """

    @abstractmethod
    def compute_area(self, *args) -> Area:
        """
        Compute sampling area for the predicate to be satisfied
        """
        raise NotImplementedError



class IsReachable(AreaPredicate):
    """
    Check if object lies inside the precomputed gripper's reachable envelope
    ! does not solve IK and does not check collisions
    """

    def check(self, robot, obj, grip_type: str | None) -> bool:
        """
        Return True if object can be reached
        """
        reachable_area = self.compute_area(robot, grip_type)
        obj_position = obj.get_position()
        return pos_inside_area(obj_position, reachable_area)

    def compute_area(self, robot, grip_type: str | None, neg: bool = False) -> Area:
        """
        Return reachable area for default robot position
        """
        if neg:
            return self._get_unreachable_range(robot, grip_type)
        
        reachable_area = self._get_reachable_range(robot, grip_type)
        return reachable_area

    @staticmethod
    def _get_unreachable_range(robot, grip_type: str | None) -> Area:
        # TODO different for each robot and grip type
        # not that much useful
        return [1, 3, -0.5, 0.5, -0.07, 1]

    @staticmethod
    def _get_reachable_range(robot, grip_type: str | None) -> Area:
        key = IsReachable._reachable_key(grip_type)
        robot_ws = get_robot_dict().get(robot.name, {})

        if key in robot_ws:
            return robot_ws[key]

        if key != "reachable" and "reachable" in robot_ws:
            print(f"Warning: '{key}' not defined for robot '{robot.name}', falling back to 'reachable'")
            return robot_ws["reachable"]

        print(f"Warning: Reachable area not found for robot '{robot.name}'")
        return [0.2, 0.6, -0.4, 0.4, -0.07, 0.4]
    
    @staticmethod
    def _reachable_key(grip_type: str | None) -> str:
        """
        Translate a grip_type keyword from protorewards.json ("top", "left",
        "right", "back", "front", "bottom", "any") into the matching
        reachable_<grip_type> key used in helpers.py's ROBOTS dict.
        """
        if not grip_type or grip_type in ("any", "reachable"):
            return "reachable"

        return f"reachable_{grip_type}"


class Touching(Predicate):
    """
    Check whether two objects are touching
    """

    def check(self, obj1, obj2) -> bool:
        # NOTE: currently not in use, because the PyBullet contacts didn't work well enough
        """
        Return True if AABB overlap (with tolerance)
        """
        obj1_min, obj1_max = get_bounding_box_limits(obj1)
        obj2_min, obj2_max = get_bounding_box_limits(obj2)
        t = TOLERANCE
        if aabb_overlap(obj1_min, obj1_max, obj2_min, obj2_max, tolerance=t):
            return True

        # NOTE: just for double check: doesnt work for some object combinations
        # PyBullet contacts
        contact_points = obj1.p.getContactPoints(
            bodyA=obj1.uid,
            bodyB=obj2.uid,
        )
        return len(contact_points) > 0
        

class OnTop(AreaPredicate):
    """
    Check whether object1 is on top of object2
    """

    def check(self, obj1, obj2) -> bool:
        """
        Return True if obj1 is on top of obj2
        """
        if self.is_target_obj(obj1):
            return Above().check(obj1, obj2)
        
        obj1_min, obj1_max = get_bounding_box_limits(obj1)
        obj2_min, obj2_max = get_bounding_box_limits(obj2)
        obj1_center_x = (obj1_min[0] + obj1_max[0]) / 2
        obj1_center_y = (obj1_min[1] + obj1_max[1]) / 2

        # 1. obj1 bottom close to obj2 top
        bottom_is_near_top = abs(obj1_min[2] - obj2_max[2]) < TOLERANCE

        # 2. obj1 AABB center inside obj2 xy bounds
        center_inside_support_xy = (
            obj2_min[0] <= obj1_center_x <= obj2_max[0] and
            obj2_min[1] <= obj1_center_y <= obj2_max[1]
        )

        return bottom_is_near_top and center_inside_support_xy

    def compute_area(self, obj1_urdf: str, obj2, env=None, neg: bool = False) -> Area:
        """
        Return sampling area for obj1 origin so that obj1 is placed on top of obj2
        """
        if neg:
            return self._compute_negated_area(obj1_urdf, obj2, env)
        
        return self._compute_top_area(obj1_urdf, obj2, env)
        

    @staticmethod
    def _compute_top_area(obj1_urdf: str, obj2, env=None) -> Area:
        ws_dict = get_workspace_dict()
        if obj2.name in ws_dict:
            # place at random pos on top of the table
            xy_min, xy_max = get_desk_sampling_area(obj2)
            placing_height = xy_max[2]

        else:
            # place on top of the object at the xy center
            xy_min = xy_max = obj2.get_position()
            placing_height = obj2.get_bounding_box()[4][2]

        placing_height += get_edge_offset_from_urdf(obj1_urdf, obj2.p, axis=2, edge="min", env=env)
        sampling_area = [xy_min[0], xy_max[0],
                            xy_min[1], xy_max[1],
                            placing_height, placing_height]

        return sampling_area
    
    def _compute_negated_area(self, obj1_urdf: str, obj2, env=None) -> Area:
        ws_dict = get_workspace_dict()

        if obj2.name in ws_dict:
            # obj cannot be on top of table, place it above
            sampling_area = self._compute_top_area(obj1_urdf, obj2, env)
            
            sampling_area[-2] += CLOSE
            sampling_area[-1] += MAX_HEIGHT
            return sampling_area

        else:
            # we dont need placing on top, return unconstrained area
            return get_unconstrained_area()

    @staticmethod
    def is_target_obj(obj):
        """
        Return True if object has no collision shape (i.e. is a target marker object, not a solid object)
        """
        return len(obj.p.getCollisionShapeData(obj.uid, -1)) == 0


class Above(AreaPredicate):
    """
    Check whether object1 is above object2
    """

    def check(self, obj1, obj2) -> bool:
        """
        Return True if obj1 is above obj2
        """
        obj1_min, obj1_max = get_bounding_box_limits(obj1)
        obj2_min, obj2_max = get_bounding_box_limits(obj2)

        # 1. obj1 bottom > obj2 top
        if not (obj1_min[2] + TOLERANCE) > obj2_max[2]:
            return False
    
        # 2. obj XY intersect
        return aabb_overlap(obj1_min, obj1_max, obj2_min, obj2_max, 2)

    def compute_area(self, obj1_urdf: str, obj2, env=None, neg: bool = False) -> Area:
        """
        Return sampling area for obj1 origin so that obj1 is placed above obj2
        """
        if neg:
            return self._compute_negated_area(obj1_urdf, obj2, env)

        sampling_area = OnTop().compute_area(obj1_urdf, obj2, env)
        sampling_area[-1] += MAX_HEIGHT
        return sampling_area


    @staticmethod
    def _compute_negated_area(obj1_urdf: str, obj2, env=None) -> Area:
        """
        WARNING: Use Above(obj2, obj1):True instead of Above(obj1, obj2):False
                 if possible, obj2 is already placed and there migh not be room
                 left under it for placing obj1
        """
        return Below().compute_area(obj1_urdf, obj2, env)


class Below(AreaPredicate):
    """
    Check whether object1 is below object2
    """

    def check(self, obj1, obj2) -> bool:
        """
        Return True if obj1 is below obj2
        """
        return Above().check(obj2, obj1)

    def compute_area(self, obj1_urdf: str, obj2, env=None, neg: bool = False) -> Area:
        """
        Return sampling area for obj1 origin so that obj1 is placed below obj2
        WARNING: use Above(obj2, obj1) + OnTop(obj1, table) instead if possible,
                 there is no logic to leave room on the table for obj1 when placing obj2
        """
        if neg:
            return Above().compute_area(obj1_urdf, obj2, env)

        ws_dict = get_workspace_dict()

        if obj2.name in ws_dict:
            # place at random pos under the table
            xy_min, xy_max = get_desk_sampling_area(obj2)
            placing_height = xy_min[2]

        else:
            # place under the xy center of the object
            xy_min = xy_max = obj2.get_position()
            placing_height = obj2.get_bounding_box()[0][2]

        placing_height -= get_edge_offset_from_urdf(obj1_urdf, obj2.p, axis=2, edge="max", env=env)

        sampling_area = [xy_min[0],  xy_max[0],
                         xy_min[1],  xy_max[1],
                         placing_height-MAX_HEIGHT, placing_height]
        return sampling_area


class Inside(AreaPredicate):
    """
    Check whether object1 is inside of object2
    """

    def check(self, obj1, obj2) -> bool:
        """
        Return True if obj1 bottom is inside of obj2 bounding box
        """
        obj1_min, obj1_max = get_bounding_box_limits(obj1)
        obj2_min, obj2_max = get_bounding_box_limits(obj2)
        obj1_center_x = (obj1_min[0] + obj1_max[0]) / 2
        obj1_center_y = (obj1_min[1] + obj1_max[1]) / 2

        obj1_bottom = [obj1_center_x, obj1_center_y, obj1_min[2]]
        obj2_area = [obj2_min, obj2_max]
        return pos_inside_area(obj1_bottom, obj2_area)

    def compute_area(self, obj1_urdf: str, obj2, env=None, neg: bool = False) -> Area:
        """
        Return sampling area for obj1 so that obj1 is inside obj2,
        obj1 center is at obj2 center
        NOTE: use OnTop() instead for hollow containers (e.g. bowl) to drop obj inside
        """
        if neg:
            # we dont need placing inside, return unconstrained area
            return get_unconstrained_area()

        ws_dict = get_workspace_dict()
        if obj2.name in ws_dict:
            print(f"WARNING: Not possible to place {obj1_urdf} inside workspace {obj2.name}.")
            return None

        # 1. check if obj1 fits inside obj2
        obj1_min, obj1_max = self._get_bounding_box_from_urdf(obj1_urdf, obj2.get_position(), obj2.p, env)
        obj2_min, obj2_max = get_bounding_box_limits(obj2)
        fits = np.all(np.array([obj2_min, obj1_max]) < np.array([obj1_min, obj2_max]))
        if not fits:
            print(f"WARNING: Not able to place {obj1_urdf} inside {obj2.name}.")
            return None

        # 2. return obj2 pos
        return ObjectAt().compute_area(obj2)


    @staticmethod
    def _get_bounding_box_from_urdf(obj1_urdf: str, obj_pos, pybullet_client, env=None) -> float:
        if os.path.splitext(os.path.basename(obj1_urdf))[0] == "towertarget":
            obj1_urdf = env._get_urdf_filename("kostka")

        temp_obj = env_object.EnvObject(
            obj1_urdf,
            position=obj_pos,
            orientation=[0.0, 0.0, 0.0, 1.0],
            pybullet_client=pybullet_client,
            fixed=True,
        )

        obj_min, obj_max = get_bounding_box_limits(temp_obj)
        pybullet_client.removeBody(temp_obj.uid)
        return obj_min, obj_max


class Empty(Predicate):
    """
    Check if obj's interior is empty (no other object is Inside obj)
    """

    def check(self, obj) -> bool:
        """
        Return True if no other body's bottom-center point lies inside obj's bounding box
        """
        obj_min, obj_max = get_bounding_box_limits(obj)
        obj_area = [obj_min, obj_max]

        # broadphase pre-filter: only bodies whose AABB overlaps obj's at all can be Inside it
        overlapping = obj.p.getOverlappingObjects(obj_min, obj_max)
        if not overlapping:
            return True

        other_uids = {uid for uid, _link in overlapping if uid != obj.uid}
        for uid in other_uids:
            other_min, other_max = obj.p.getAABB(uid)
            other_center_x = (other_min[0] + other_max[0]) / 2
            other_center_y = (other_min[1] + other_max[1]) / 2
            other_bottom = [other_center_x, other_center_y, other_min[2]]

            if pos_inside_area(other_bottom, obj_area):
                return False

        return True


class Near(Predicate):
    """
    Check whether obj1 is close to obj2
    """

    def check(self, obj1, obj2) -> bool:
        """
        Return True if obj1 and obj2 are close (BB almost touching)
        """
        obj1_min, obj1_max = get_bounding_box_limits(obj1)
        obj2_min, obj2_max = get_bounding_box_limits(obj2)
        distance = get_aabb_distance(obj1_min, obj1_max, obj2_min, obj2_max)
        return distance < CLOSE


class Far(Predicate):
    """
    Check whether obj1 is far from obj2
    """
    MIN_DIST = 2

    def check(self, obj1, obj2) -> bool:
        """
        Return True if obj1 and obj2 are far apart
        """
        obj1_min, obj1_max = get_bounding_box_limits(obj1)
        obj2_min, obj2_max = get_bounding_box_limits(obj2)
        distance = get_aabb_distance(obj1_min, obj1_max, obj2_min, obj2_max)
        min_dist = self.MIN_DIST
        return distance > min_dist


class ObjectAt(AreaPredicate):
    """
    Check whether obj1/gripper is almost at the same position as obj2
    """

    def check(self, obj, target_obj, distance=None) -> bool:
        """
        Return True if obj1 and obj2 are almost at the same position

        distance: how far apart they may be, in metres; CLOSE when it is not given
        """
        obj1_pos = obj.get_position()
        obj2_pos = target_obj.get_position()
        # separate dist when placing obj for z based on obj height?
        return get_point_distance(obj1_pos, obj2_pos) < (CLOSE if distance is None else distance)

    def compute_area(self, obj2, neg: bool = False) -> Area:
        """
        Return sampling area for obj1 so that obj1 has the same position as obj2
        """
        if neg:
            # we dont need placing at obj2 pos, return unconstrained area
            return get_unconstrained_area()
        
        sampling_area = np.repeat(obj2.get_position(), 2)
        return sampling_area.tolist()



class LeftOf(AreaPredicate):
    """
    Check if obj1 is on the left of obj2
    """

    def check(self, obj1, obj2) -> bool:
        """
        Return True if min obj1 Y >= max obj2 Y: the whole of obj1 lies towards +Y of obj2
        (the robot looks along +X, so +Y is its left). Boxes that overlap along Y are neither
        left nor right of each other, as with InFrontOf and Behind along X.
        """
        obj1_min, _ = get_bounding_box_limits(obj1)
        _, obj2_max = get_bounding_box_limits(obj2)

        return obj1_min[1] >= (obj2_max[1] - TOLERANCE)

    def compute_area(self, obj1_urdf: str, obj2, env=None, neg: bool = False) -> Area:
        """
        Return sampling area for obj1 so that obj1 is on the left of obj2
        """
        if neg:
            # LeftOf(obj1, obj2):False == RightOf(obj1, obj2):True
            return RightOf().compute_area(obj1_urdf, obj2, env)
        
        min_y = obj2.get_bounding_box()[4][1]
        min_y += get_edge_offset_from_urdf(obj1_urdf, obj2.p, axis=1, edge="min", env=env)

        sampling_area = get_unconstrained_area()
        if not min_y < sampling_area[3]:
            sampling_area = get_unconstrained_area()

        sampling_area[2] = min_y
        return sampling_area


class RightOf(AreaPredicate):
    """
    Check if obj1 is on the right of obj2
    """

    def check(self, obj1, obj2) -> bool:
        """
        Return True if max obj1 Y <= min obj2 Y
        """
        return LeftOf().check(obj2, obj1)

    def compute_area(self, obj1_urdf: str, obj2, env=None, neg: bool = False) -> Area:
        """
        Return sampling area for obj1 so that obj1 is on the right of obj2
        """
        if neg:
            # RightOf(obj1, obj2):False == LeftOf(obj1, obj2):True
            return LeftOf().compute_area(obj1_urdf, obj2, env)
        
        max_y = obj2.get_bounding_box()[0][1]
        max_y -= get_edge_offset_from_urdf(obj1_urdf, obj2.p, axis=1, edge="max", env=env)

        sampling_area = get_unconstrained_area()
        if not sampling_area[2] < max_y:
            sampling_area = get_unconstrained_area()

        sampling_area[3] = max_y
        return sampling_area


class InFrontOf(AreaPredicate):
    """
    Check if obj1 is in front of obj2
    """

    def check(self, obj1, obj2) -> bool:
        """
        Return True if max obj1 X <= min obj2 X
        """
        
        _, obj1_max = get_bounding_box_limits(obj1)
        obj2_min, _ = get_bounding_box_limits(obj2)

        # 1. max obj1 X <= min obj2 X
        return obj1_max[0] <= (obj2_min[0] + TOLERANCE)

    def compute_area(self, obj1_urdf: str, obj2, env=None, neg: bool = False) -> Area:
        """
        Return sampling area for obj1 so that obj1 is in front of obj2
        """
        if neg:
            # InFrontOf(obj1, obj2):False == Behind(obj1, obj2):True
            return Behind().compute_area(obj1_urdf, obj2, env)

        max_x = obj2.get_bounding_box()[0][0]
        max_x -= get_edge_offset_from_urdf(obj1_urdf, obj2.p, axis=0, edge="max", env=env)

        sampling_area = get_unconstrained_area()
        if not sampling_area[0] < max_x:
            sampling_area = get_unconstrained_area()

        sampling_area[1] = max_x
        return sampling_area         


class Behind(AreaPredicate):
    """
    Check if obj1 is behind obj2
    """

    def check(self, obj1, obj2) -> bool:
        """
        Return True if min obj1 X >= max obj2 X
        """
        return InFrontOf().check(obj2, obj1)

    def compute_area(self, obj1_urdf: str, obj2, env=None, neg: bool = False) -> Area:
        """
        Return sampling area for obj1 so that obj1 is behind obj2
        """
        if neg:
            # Behind(obj1, obj2):False == InFrontOf(obj1, obj2):True
            return InFrontOf().compute_area(obj1_urdf, obj2, env)
        
        min_x = obj2.get_bounding_box()[4][0]
        min_x += get_edge_offset_from_urdf(obj1_urdf, obj2.p, axis=0, edge="min", env=env)

        sampling_area = get_unconstrained_area()
        if not min_x < sampling_area[1]:
            sampling_area = get_unconstrained_area()

        sampling_area[0] = min_x
        return sampling_area


class NextTo(AreaPredicate):
    """
    objects are close at similar height
    """

    def check(self, obj1, obj2) -> bool:
        """
        Check whether obj1 is next to obj2
        """
        if not InSimilarHeight().check(obj1, obj2):
            return False
        
        obj1_min, obj1_max = get_bounding_box_limits(obj1)
        obj2_min, obj2_max = get_bounding_box_limits(obj2)
        distance = get_aabb_distance(obj1_min, obj1_max, obj2_min, obj2_max)
        return distance < 3*CLOSE

    def compute_area(self, obj1_urdf: str, obj2, env=None, neg: bool = False) -> Area:
        """
        Return base sampling area for obj1 close to obj2, at obj2's own height.
        WARNING: high chance of collision between the objects - meant to be
                 further restricted to one side (LeftOf/RightOf/InFrontOf/Behind,
                 or _apply_on_random_side) before sampling from it
        WARNING2: Not meant to be use negated for obj sampling, uses only randomness
                  - high chance of sampling incorrectly
        """
        if neg:
            print(f"WARNING: Negation of sampling area for NextTo doesnt exist.")
            return get_unconstrained_area()
        
        obj2_min, obj2_max = get_bounding_box_limits(obj2)
        margin = self._get_side_offset_from_urdf(obj1_urdf, obj2.p, env) + 2*TOLERANCE

        return [
            obj2_min[0] - margin,    obj2_max[0] + margin,
            obj2_min[1] - margin,    obj2_max[1] + margin,
            obj2_min[2] - TOLERANCE, obj2_max[2] + TOLERANCE,
        ]

    @staticmethod
    def _get_side_offset_from_urdf(obj1_urdf: str, pybullet_client, env=None) -> float:
        """
        Return the larges offset
        """
        obj_min, obj_max, obj_pos = get_object_extent_from_urdf(obj1_urdf, pybullet_client, env)

        front_offset = obj_pos[0] - obj_min[0]
        back_offset = obj_max[0] - obj_pos[0]
        left_offset = obj_pos[1] - obj_min[1]
        right_offset = obj_max[1] - obj_pos[1]
        return max(front_offset, back_offset, left_offset, right_offset)


class InSimilarHeight():
    """
    Check if objects are at similar height level
    """

    def check(self, obj1, obj2) -> bool:
        """
        Return True if obj1 and obj2 Z ranges overlap
        """
        obj1_min, obj1_max = get_bounding_box_limits(obj1)
        obj2_min, obj2_max = get_bounding_box_limits(obj2)
        return (obj1_min[2] <= obj2_max[2] + TOLERANCE and
                obj2_min[2] <= obj1_max[2] + TOLERANCE)


class Upright(Predicate):
    """
    Check if object is still in its base upright position (i.e. has not been tipped over)
    """

    def check(self, obj) -> bool:
        """
        Return True if obj's local up axis has not tilted away from its spawn orientation
        beyond TOLERANCE_DEG (ignores rotation about the object's own vertical axis)
        """
        init_matrix = np.array(obj.p.getMatrixFromQuaternion(obj.init_orientation)).reshape(3, 3)
        current_matrix = np.array(obj.p.getMatrixFromQuaternion(obj.get_orientation())).reshape(3, 3)

        init_up = init_matrix @ np.array([0, 0, 1])
        current_up = current_matrix @ np.array([0, 0, 1])

        cos_angle = np.clip(np.dot(init_up, current_up), -1.0, 1.0)
        angle_deg = np.degrees(np.arccos(cos_angle))
        return angle_deg <= TOLERANCE_DEG


class GripperStatus(Predicate):
    """
    Check whether the gripper is in the desired state

    Supports predicates GripperOpen() and GripperClosed()

    Note:
        GripperClosed() is not equivalent to not(GripperOpen()),
        because the gripper has also a neutral state
    """

    def check(self, gripper, desired_status) -> bool:
        """
        Return True if gripper status == desired status (open/close)
        """
        gripper_states = gripper.get_gjoints_states()
        status, _ = gripper.check_gripper_status(gripper_states)
        return status == desired_status


class IsHolding(Predicate):
    """
    Check whether gripper is holding object

    Uses gripper joint status + proximity rather than magnetized_objects, because
    magnetize_object has an independent 0.1m distance gate that can fire later than
    the protoreward's arm_solved (85% progress), causing inconsistent results.
    """
    DISTANCE_THRESHOLD = 0.15

    def check(self, gripper, obj) -> bool:
        closed = GripperStatus().check(gripper, "close")
        if not closed:
            return False
        distance = np.linalg.norm(
            np.asarray(gripper.get_position()) - np.asarray(obj.get_position()[:3])
        )
        return distance <= self.DISTANCE_THRESHOLD


class GripperAway(Predicate):
    """
    Check whether the gripper has left the object: further than AWAY from it. GripperAt: False
    already holds a millimetre beyond the GripperAt distance; this asks for a real gap, which is
    what a Withdraw is for.
    """

    def check(self, gripper, obj, distance=None) -> bool:
        gap = get_point_distance(gripper.get_position(), obj.get_position()[:3])
        return gap > (AWAY if distance is None else distance)


class ObjectAtPose(Predicate):
    """
    Check whether obj1 is turned the way obj2 is (the effect of a Rotate): the angle of the one
    rotation that takes the first orientation to the second is within the tolerance. Positions
    are not compared; ObjectAt or Near do that.
    """

    def check(self, obj, target_obj, tolerance_deg=None) -> bool:
        """
        tolerance_deg: largest angle in degrees; POSE_TOLERANCE_DEG when it is not given
        """
        return self.angle_deg(obj.get_orientation(), target_obj.get_orientation()) <= (
            POSE_TOLERANCE_DEG if tolerance_deg is None else tolerance_deg)

    @staticmethod
    def angle_deg(quat_a, quat_b) -> float:
        """Angle in degrees between two orientations given as quaternions (x, y, z, w)."""
        quat_a, quat_b = np.asarray(quat_a, dtype=float), np.asarray(quat_b, dtype=float)
        norms = np.linalg.norm(quat_a) * np.linalg.norm(quat_b)
        if norms == 0:
            return 180.0
        # a quaternion and its negative are the same orientation, so the sign of the dot product is dropped
        return float(np.degrees(2.0 * np.arccos(np.clip(abs(np.dot(quat_a, quat_b)) / norms, 0.0, 1.0))))


class Lifted(Predicate):
    """
    Check whether the object has been raised: more than LIFT_HEIGHT above the height it started
    the episode at. IsHolding is true for an object that lies on the table under a closed gripper;
    together with Lifted it says the object really left the table.
    """

    def check(self, obj) -> bool:
        return obj.get_position()[2] - obj.init_position[2] > LIFT_HEIGHT


class AtRest(Predicate):
    """
    Check whether the object lies still by itself (the end of a Drop): it is not carried by the
    gripper and its speed and its turning speed are below REST_SPEED and REST_TURN. An object in
    the gripper is not at rest, however slowly the gripper moves.
    """

    def check(self, obj, gripper=None) -> bool:
        if gripper is not None and obj in getattr(gripper, "magnetized_objects", {}):
            return False
        linear, angular = obj.p.getBaseVelocity(obj.uid)
        return bool(np.linalg.norm(linear) < REST_SPEED and np.linalg.norm(angular) < REST_TURN)



# ---------- the table of predicates ----------

@dataclass(frozen=True)
class CheckContext:
    """Settings of the environment that some predicates read (None: the predicate's own value)."""
    grip_type: str | None = None                # IsReachable: the kind of grasp
    gripper_at_distance: float | None = None    # GripperAt: metres
    pose_tolerance_deg: float | None = None     # ObjectAtPose: degrees


def _of_objects(predicate_cls):
    """Check of a predicate whose arguments are the objects named in the config, in that order."""
    return lambda objects, args, context: predicate_cls().check(*(objects[name] for name in args))


# name in a config -> (number of arguments, check(objects by name, argument names, CheckContext) -> bool)
PREDICATES = {
    # the gripper; the robot's own gripper is not written among the arguments
    "IsReachable": (1, lambda o, a, c: IsReachable().check(o["robot"], o[a[0]], c.grip_type)),
    "GripperAt": (1, lambda o, a, c: ObjectAt().check(o["gripper"], o[a[0]], distance=c.gripper_at_distance)),
    "GripperAway": (1, lambda o, a, c: GripperAway().check(o["gripper"], o[a[0]])),
    "GripperOpen": (0, lambda o, a, c: GripperStatus().check(o["gripper"], "open")),
    "GripperClosed": (0, lambda o, a, c: GripperStatus().check(o["gripper"], "close")),
    "IsHolding": (1, lambda o, a, c: IsHolding().check(o["gripper"], o[a[0]])),
    # one object
    "Upright": (1, _of_objects(Upright)),
    "Empty": (1, _of_objects(Empty)),
    "Lifted": (1, _of_objects(Lifted)),
    "AtRest": (1, lambda o, a, c: AtRest().check(o[a[0]], o.get("gripper"))),
    # two objects
    "Touching": (2, _of_objects(Touching)),
    "OnTop": (2, _of_objects(OnTop)),
    "Inside": (2, _of_objects(Inside)),
    "Near": (2, _of_objects(Near)),
    "Far": (2, _of_objects(Far)),
    "ObjectAt": (2, _of_objects(ObjectAt)),
    "ObjectAtPose": (2, lambda o, a, c: ObjectAtPose().check(o[a[0]], o[a[1]], c.pose_tolerance_deg)),
    "Above": (2, _of_objects(Above)),
    "Below": (2, _of_objects(Below)),
    "LeftOf": (2, _of_objects(LeftOf)),
    "RightOf": (2, _of_objects(RightOf)),
    "InFrontOf": (2, _of_objects(InFrontOf)),
    "Behind": (2, _of_objects(Behind)),
    "NextTo": (2, _of_objects(NextTo)),
}
# older configs call IsReachable by the name the generator once used
PREDICATE_ALIASES = {"Reachable": "IsReachable"}
PREDICATE_NAMES = tuple(PREDICATES)
# GripperOpen and GripperClosed are not each other's negation (the gripper also has a neutral
# state), so "GripperOpen(): False" asks for a closed gripper and the other way round.
_GRIPPER_OPPOSITE = {"GripperOpen": "GripperClosed", "GripperClosed": "GripperOpen"}



# ---------- predicate parsing / resolving ----------

@dataclass
class PredicateCall:
    predicate: str
    args: list[str]
    negated: bool = False


class PredicateResolver:
    """
    Base class to check if all predicates are satisfied
    """

    predicate_key: str | None = None

    def check(self, placed_objects: dict, env, predicates: dict, grip_type: str | None = None) -> bool:
        """
        Return True if all of the selected predicates are satisfied
        """
        return not self.get_failed_predicates(placed_objects, env, predicates, grip_type, first_only=True)

    def get_failed_predicates(self, placed_objects: dict, env, predicates: dict, grip_type: str | None = None,
                              first_only: bool = False) -> list[str]:
        """
        Return the selected predicates that are not satisfied, written as in the config
        (an empty list when all hold). first_only stops at the first one.
        """
        if self.predicate_key is None:
            raise NotImplementedError("predicate_key must be defined in child class")

        selected_predicates = predicates.get(self.predicate_key, []) if predicates else []

        if not selected_predicates:
            # no restriction for object placement
            return []

        objects_by_name = self._build_object_lookup(env, placed_objects)
        # None unless the environment was given its own distance for GripperAt (GymEnv, gripper_at_distance)
        gripper_at_distance = getattr(env, "gripper_at_distance", None)
        # ObjectAtPose uses the orientation tolerance of the goal test when the environment has one
        pose_tolerance_deg = (getattr(env, "goal_test", None) or {}).get("orientation_deg")
        failed = []
        for text, predicate in zip(selected_predicates, self._parse_predicates(selected_predicates)):
            if not self._check_predicate(predicate, objects_by_name, grip_type, gripper_at_distance, pose_tolerance_deg):
                failed.append(text.strip())
                if first_only:
                    break

        return failed
    
    
    @staticmethod
    def _get_predicate_map(predicate_calls: list[PredicateCall]
                           ) -> dict[str, list[PredicateCall]]:
        """
        Convert list of PredicateCall objects to dict by predicate name
        [PredicateCall("OnTop", ["apple", "table"]), ...] -> {"OnTop": [PredicateCall(...), ...}
        """
        predicate_map = {}

        for predicate_call in predicate_calls:
            predicate_map.setdefault(predicate_call.predicate, []).append(predicate_call)

        return predicate_map
    
    @staticmethod
    def _parse_predicates(predicates: list[str]) -> list[PredicateCall]:
        """ 
        Convert list of predicates strings to list predicates objects
        ['OnTop(apple,table)', ...] -> [PredicateCall(name='OnTop', args=['apple','table']), ...]
        """
        parsed_predicates = []
        for predicate in predicates:
            match = re.fullmatch(r"\s*(\w+)\s*\((.*)\)\s*(?::\s*(True|False))?\s*", predicate)

            if match is None:
                raise ValueError(f"Invalid predicate format: {predicate}")

            name = match.group(1)
            args_text = match.group(2)
            args = [arg.strip() for arg in args_text.split(",") if arg.strip()]
            negated = match.group(3) == "False" if match.group(3) is not None else False

            parsed_predicates.append(PredicateCall(predicate=name, args=args, negated=negated))

        return parsed_predicates
    
    def _filter_obj_predicates(self, predicates, obj_name):
        """
        Select current object predicates
        """
        if not predicates:
            return []

        return [p for p in predicates if self._predicate_has_obj_as_first_arg(p, obj_name)]

    @staticmethod
    def _check_predicate(predicate: PredicateCall, objects_by_name: dict, grip_type: str | None = None,
                         gripper_at_distance: float | None = None,
                         pose_tolerance_deg: float | None = None) -> bool:
        """
        Evaluate predicate and apply negation. Returns the final bool.

        gripper_at_distance: metres within which the gripper counts as being at an object
        (GripperAt); CLOSE when it is not given.
        pose_tolerance_deg: degrees within which two orientations count as the same
        (ObjectAtPose); POSE_TOLERANCE_DEG when it is not given.
        """
        name = PREDICATE_ALIASES.get(predicate.predicate, predicate.predicate)
        negated = predicate.negated
        if negated and name in _GRIPPER_OPPOSITE:
            name, negated = _GRIPPER_OPPOSITE[name], False
        if name not in PREDICATES:
            raise ValueError(f"Unknown predicate: {predicate.predicate}; known: {', '.join(PREDICATE_NAMES)}")

        arity, check = PREDICATES[name]
        if len(predicate.args) != arity:
            raise ValueError(f"{predicate.predicate} expects {arity} argument(s), got {predicate.args}")
        unknown = [arg for arg in predicate.args if arg not in objects_by_name]
        if unknown:
            raise ValueError(f"{predicate.predicate}({', '.join(predicate.args)}): no object named "
                             f"{', '.join(unknown)} in the scene; there are: {', '.join(sorted(objects_by_name))}")

        context = CheckContext(grip_type, gripper_at_distance, pose_tolerance_deg)
        result = bool(check(objects_by_name, predicate.args, context))
        return (not result) if negated else result

    @staticmethod
    def _build_object_lookup(env, placed_objects: dict) -> dict:
        """
        Build {"name": object} lookup for env objects
        """
        objects_by_name = {
            "table": env.static_scene_objects[env.workspace],
            "workspace": env.static_scene_objects[env.workspace],
            "robot": env.robot,
            "gripper": env.robot,
        }

        # Active task objects
        for key in ["actual_state", "goal_state"]:
            obj = placed_objects.get(key)

            if hasattr(obj, "name"):
                objects_by_name[obj.name] = obj
        
        # Other env objects
        for obj in placed_objects.get("env_objects", []):
            if hasattr(obj, "name"):
                objects_by_name[obj.name] = obj

        return objects_by_name

    @staticmethod
    def _predicate_has_obj_as_first_arg(predicate: str, obj_name: str) -> bool:
        """
        Return True if obj_name is the first predicate argument.
        """
        args_start = predicate.find("(")
        args_end = predicate.rfind(")")

        if args_start == -1 or args_end == -1:
            return False

        args_text = predicate[args_start + 1:args_end]
        args = [arg.strip() for arg in args_text.split(",")]

        if not args:
            return False

        return args[0] == obj_name


class InitPredicateResolver(PredicateResolver):
    """
    Resolve predicates describing the initial state
    """

    predicate_key = "init"

    def get_area(self, obj_info, table, robot, predicates, placed_objects=None, env=None, grip_type: str | None = None) -> Area | None:
        """
        Compute object sampling area from init predicates
        """
        predicates = predicates["init"] if predicates else []
        placed_objects = placed_objects or {}
        placed_objects.setdefault("table", table)
        placed_objects.setdefault("workspace", table)
        obj1_urdf = obj_info["urdf"]
        predicates = self._filter_obj_predicates(predicates, obj_info["obj_name"])

        if not predicates:
            # return reachable area on table if not specified
            table_area = OnTop().compute_area(obj1_urdf, table, env)
            reachable_area = IsReachable().compute_area(robot, grip_type)
            reachable_table_area = get_range_intersection(table_area, reachable_area)
            return reachable_table_area if reachable_table_area is not None else table_area

        area = get_unconstrained_area()
        predicate_calls = self._parse_predicates(predicates)
        predicate_map = self._get_predicate_map(predicate_calls)

        # Predicates that share the same call shape
        simple_area_predicates = {
            "OnTop": self._apply_on_top_area,
            "Above": self._apply_above_area,
            "Below": self._apply_under_area,
            "Inside": self._apply_inside_area,
            "LeftOf": partial(self._apply_side_area, LeftOf, "LeftOf"),
            "RightOf": partial(self._apply_side_area, RightOf, "RightOf"),
            "InFrontOf": partial(self._apply_side_area, InFrontOf, "InFrontOf"),
            "Behind": partial(self._apply_side_area, Behind, "Behind"),
        }
        for predicate_name, apply_fn in simple_area_predicates.items():
            for p in predicate_map.get(predicate_name, []):
                area = apply_fn(area, p, table, obj1_urdf, placed_objects, env)

        for next_to_predicate in predicate_map.get("NextTo", []):
            # base reference: narrow to close to obj2 first, then pick a side
            area = self._apply_nextto_area(
                current_area=area,
                predicate=next_to_predicate,
                table=table,
                obj1_urdf=obj1_urdf,
                placed_objects=placed_objects,
                env=env,
            )
            has_side = self._has_matching_side(
                predicate_map, ("LeftOf", "RightOf", "InFrontOf", "Behind"), next_to_predicate.args[1]
            )
            if not has_side and not next_to_predicate.negated:
                area = self._apply_on_random_side(
                    current_area=area,
                    predicate=next_to_predicate,
                    table=table,
                    obj1_urdf=obj1_urdf,
                    placed_objects=placed_objects,
                    env=env,
                )

        for objectat_predicate in predicate_map.get("ObjectAt", []):
            area = self._apply_objectat_area(
                current_area=area,
                predicate=objectat_predicate,
                table=table,
                placed_objects=placed_objects,
            )

        for reachable_predicate in predicate_map.get("IsReachable", []):
            area = self._apply_reachable_area(
                current_area=area,
                predicate=reachable_predicate,
                robot=robot,
                grip_type=grip_type,
            )
            break  # repetitive input

        if area is None or area == get_unconstrained_area():
            return OnTop().compute_area(obj1_urdf, table, env)

        return area

    @staticmethod
    def _has_matching_side(predicate_map, side_names, obj2_name) -> bool:
        """
        Return True if NextTo is further constricted by a side predicate
        (e.g. NextTo(obj1,X) + LeftOf(obj1,X)
        """
        return any(
            len(p.args) == 2 and p.args[1] == obj2_name
            for name in side_names
            for p in predicate_map.get(name, [])
        )

    @staticmethod
    def _resolve_reference_object(predicate: PredicateCall, predicate_name: str, table, placed_objects):
        """
        Return the already-placed reference object (predicate's 2nd argument) for an area-generating predicate.
        Shared lookup used by all the _apply_*_area methods below
        """
        if len(predicate.args) != 2:
            raise ValueError(f"{predicate_name} expects 2 arguments, got {predicate.args}")

        obj2_name = predicate.args[1]

        if obj2_name == "table":
            return table

        reference_object = placed_objects.get(obj2_name)
        if not reference_object:
            raise ValueError(
                f"Cannot compute {predicate_name} area for '{predicate.args[0]}'. "
                f"Reference object '{obj2_name}' has not been placed yet."
            )
        return reference_object

    def _apply_on_top_area(
            self, current_area: Area, predicate: PredicateCall, table, obj1_urdf: str, placed_objects, env=None
            ) -> Area | None:
        """
        Apply OnTop(obj1, obj2) as an area constraint
        The support object has to be already placed
        """
        support_object = self._resolve_reference_object(predicate, "OnTop", table, placed_objects)
        on_top_area = OnTop().compute_area(obj1_urdf, support_object, env, neg=predicate.negated)
        return get_range_intersection(current_area, on_top_area)

    def _apply_above_area(
            self, current_area: Area, predicate: PredicateCall, table, obj1_urdf: str, placed_objects, env=None
            ) -> Area | None:
        """
        Apply Above(obj1, obj2) as an area constraint
        The support object has to be already placed
        """
        support_object = self._resolve_reference_object(predicate, "Above", table, placed_objects)
        above_area = Above().compute_area(obj1_urdf, support_object, env, neg=predicate.negated)
        if above_area is None:
            return None

        return get_range_intersection(current_area, above_area)

    def _apply_under_area(
            self, current_area: Area, predicate: PredicateCall, table, obj1_urdf: str, placed_objects, env=None
            ) -> Area | None:
        """
        Apply Below(obj1, obj2) as an area constraint
        The reference object has to be already placed
        """
        reference_object = self._resolve_reference_object(predicate, "Below", table, placed_objects)
        under_area = Below().compute_area(obj1_urdf, reference_object, env, neg=predicate.negated)
        if under_area is None:
            return None

        return get_range_intersection(current_area, under_area)

    def _apply_side_area(
            self, predicate_cls, predicate_name: str, current_area: Area, predicate: PredicateCall,
            table, obj1_urdf: str, placed_objects, env=None
            ) -> Area | None:
        """
        Shared logic for LeftOf/RightOf/InFrontOf/Behind/NextTo area constraints
        """
        reference_object = self._resolve_reference_object(predicate, predicate_name, table, placed_objects)
        side_area = predicate_cls().compute_area(obj1_urdf, reference_object, env, neg=predicate.negated)
        if side_area is None:
            return None

        return get_range_intersection(current_area, side_area)

    def _apply_on_random_side(
            self, current_area: Area, predicate: PredicateCall, table, obj1_urdf: str, placed_objects, env=None
            ) -> Area | None:
        """
        Choose a random side (Left/Right/InFront/Behind) to avoid collision of obj1 and obj2
        """
        side_predicate = random.choice([LeftOf, RightOf, InFrontOf, Behind])
        side_name = side_predicate.__name__
        return self._apply_side_area(side_predicate, side_name, current_area, predicate, table, obj1_urdf, placed_objects, env)

    def _apply_nextto_area(
            self, current_area: Area, predicate: PredicateCall, table, obj1_urdf: str, placed_objects, env=None
            ) -> Area | None:
        """
        Apply NextTo(obj1, obj2) as an area constraint (base reference, narrow
        to close to obj2 before optionally picking a side with _apply_on_random_side)
        """
        reference_object = self._resolve_reference_object(predicate, "NextTo", table, placed_objects)
        nextto_area = NextTo().compute_area(obj1_urdf, reference_object, env, neg=predicate.negated)
        if nextto_area is None:
            return None

        return get_range_intersection(current_area, nextto_area)

    def _apply_inside_area(
            self, current_area: Area, predicate: PredicateCall, table, obj1_urdf: str, placed_objects, env=None
            ) -> Area | None:
        """
        Apply Inside(obj1, obj2) as an area constraint
        The reference object has to be already placed
        """
        reference_object = self._resolve_reference_object(predicate, "Inside", table, placed_objects)
        inside_area = Inside().compute_area(obj1_urdf, reference_object, env, neg=predicate.negated)
        if inside_area is None:
            return None

        return get_range_intersection(current_area, inside_area)

    def _apply_objectat_area(
            self, current_area: Area, predicate: PredicateCall, table, placed_objects
            ) -> Area | None:
        """
        Apply ObjectAt(obj1, obj2) as an area constraint
        The reference object has to be already placed
        """
        reference_object = self._resolve_reference_object(predicate, "ObjectAt", table, placed_objects)
        objectat_area = ObjectAt().compute_area(reference_object, neg=predicate.negated)
        if objectat_area is None:
            return None

        return get_range_intersection(current_area, objectat_area)

    def _apply_reachable_area(
        self, current_area: Area, predicate: PredicateCall, robot, grip_type: str | None = None
        ) -> Area | None:
        """
        Apply IsReachable(obj) as an area constraint
        """
        if len(predicate.args) != 1:
            raise ValueError(f"IsReachable expects 1 argument, got {predicate.args}")

        reachable_area = IsReachable().compute_area(robot, grip_type, neg=predicate.negated)
        final_area = get_range_intersection(current_area, reachable_area)
        return final_area
    

    def get_placement_order(self, objects_to_place, predicates):
        """
        Sort placement records according to initial predicate dependencies.

        Example:
            OnTop(apple, banana)

        means:
            banana must be placed before apple.

        objects_to_place is a list of placement records:
            {
                "obj_info": {...},
                "role": ...,
                "target": ...,
                "state_name": ...
            }
        """
        init_predicates = predicates["init"] if predicates else []
        predicate_calls = self._parse_predicates(init_predicates)
        predicate_map = self._get_predicate_map(predicate_calls)

        records_by_name = {
            record["obj_info"]["obj_name"]: record
            for record in objects_to_place
            if record["obj_info"]["obj_name"] != "null"
        }

        object_names = set(records_by_name.keys())

        dependencies = {
            obj_name: set()
            for obj_name in object_names
        }

        # 2nd arg is always the reference/support object and must be placed
        # first for every area predicate
        for predicate_name in ("OnTop", "Above", "Below", "LeftOf", "RightOf", "InFrontOf", "Behind", "NextTo",
                               "Inside", "ObjectAt"):
            for predicate in predicate_map.get(predicate_name, []):
                dependent_obj = predicate.args[0]
                reference_obj = predicate.args[1]

                if dependent_obj not in object_names:
                    continue

                if reference_obj in object_names:
                    dependencies[dependent_obj].add(reference_obj)

        return self._topological_sort_records(
            records_by_name=records_by_name,
            dependencies=dependencies,
        )


    def _topological_sort_records(self, records_by_name, dependencies):
        """
        Return placement records sorted so that support objects are placed first.
        """
        sorted_records = []
        temporary_marks = set()
        permanent_marks = set()

        def visit(obj_name):
            if obj_name in permanent_marks:
                return

            if obj_name in temporary_marks:
                raise ValueError(
                    f"Cyclic OnTop dependency detected around object '{obj_name}'."
                )

            temporary_marks.add(obj_name)

            for dependency_name in dependencies[obj_name]:
                visit(dependency_name)

            temporary_marks.remove(obj_name)
            permanent_marks.add(obj_name)
            sorted_records.append(records_by_name[obj_name])

        for obj_name in records_by_name:
            visit(obj_name)

        return sorted_records


class GoalPredicateResolver(PredicateResolver):
    """
    Check predicates describing the goal state.
    """
    predicate_key = "goal"


class SubgoalPredicateResolver(PredicateResolver):
    """
    Check predicates describing an intermediate subgoal state, e.g. "subgoal1", "subgoal2".
    """

    def __init__(self, subgoal_index: int):
        self.predicate_key = f"subgoal{subgoal_index}"

