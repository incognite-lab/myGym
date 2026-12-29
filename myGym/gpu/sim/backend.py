"""
What a simulator has to offer to the batched myGym tasks (myGym.gpu.envs.chain_task).

A backend simulates N separate worlds. Every world holds one fixed-base robot arm and the same
set of rigid objects, standing on a ground plane at z = 0 (the table top of myGym's workspaces).
All positions are given in the frame of the world they belong to, as in a single PyBullet scene,
whatever layout the simulator uses internally. All arrays are torch tensors on `device`.

One environment step of the task is:

    backend.set_object_poses(...)        optional: objects held by the magnet, objects of reset worlds
    backend.set_joint_state(...)         optional: robots of reset worlds
    backend.set_servo(...)               joint commands of all worlds
    backend.step()                       advance all worlds by dt
    backend.q, backend.qd, backend.link_pose(...), backend.object_pose(...)   the new state
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import torch


@dataclass
class ObjectSpec:
    """One rigid object that exists in every world."""
    name: str
    shape: str                                   # "box", "sphere" or "hull"
    size: Sequence[float] = ()                   # box: half extents (3), sphere: radius (1)
    points: Optional[object] = None              # hull: (n, 3) points in the object's frame
    variants: Optional[Sequence[object]] = None  # hull: several point sets; world i gets variants[i % len(variants)]
    mass: float = 1.0                            # 0: static, it moves only when its pose is set
    friction: float = 1.0
    position: Sequence[float] = (0.0, 0.0, 0.0)
    orientation: Sequence[float] = (0.0, 0.0, 0.0, 1.0)


@dataclass
class RobotSpec:
    """The robot arm of every world."""
    urdf: str
    base_position: Sequence[float] = (0.0, 0.0, 0.0)
    base_orientation: Sequence[float] = (0.0, 0.0, 0.0, 1.0)
    init_joints: Sequence[float] = ()            # in the order of the movable joints of the URDF
    max_force: float = 100.0                     # largest joint force the servo may use
    collision_links: object = "all"              # "all", "none" or a list of regular expressions of link names
    links: List[str] = field(default_factory=lambda: ["endeffector"])   # links whose poses the task reads


class SimBackend:
    """Interface of a simulator backend; see the module documentation."""

    num_envs: int
    device: torch.device
    dt: float
    num_joints: int
    joint_names: List[str]
    joint_lower: torch.Tensor      # (joints,)
    joint_upper: torch.Tensor      # (joints,)
    q: torch.Tensor                # (N, joints) joint positions after the last step
    qd: torch.Tensor               # (N, joints) joint velocities after the last step

    def link_pose(self, name: str) -> torch.Tensor:
        """Pose (N, 7) of a robot link: position and quaternion (x, y, z, w)."""
        raise NotImplementedError

    def object_pose(self, name: str) -> torch.Tensor:
        """Pose (N, 7) of an object."""
        raise NotImplementedError

    def object_velocity(self, name: str) -> torch.Tensor:
        """Linear and angular velocity (N, 6) of an object."""
        raise NotImplementedError

    def set_object_poses(self, name: str, poses: torch.Tensor, mask: Optional[torch.Tensor] = None) -> None:
        """Put the object of the worlds in mask (N,) bool (default all) to poses (N, 7) with zero velocity."""
        raise NotImplementedError

    def set_joint_state(self, q: torch.Tensor, mask: Optional[torch.Tensor] = None, qd: Optional[torch.Tensor] = None) -> None:
        """Put the robots of the worlds in mask to joint positions q (N, joints), velocities qd (default zero)."""
        raise NotImplementedError

    def set_servo(self, target: torch.Tensor, max_velocity: torch.Tensor, max_force: torch.Tensor) -> None:
        """
        Joint commands with the meaning of PyBullet's position control as myGym uses it
        (setJointMotorControl2 with POSITION_CONTROL, targetPosition, maxVelocity and force):
        every joint moves towards target (N, joints) no faster than max_velocity and with no more
        force than max_force.
        """
        raise NotImplementedError

    def step(self) -> None:
        """Advance all worlds by dt and read the new state."""
        raise NotImplementedError

    def memory(self) -> Dict[str, float]:
        """Memory in use, in megabytes, as far as the backend can tell."""
        return {}
