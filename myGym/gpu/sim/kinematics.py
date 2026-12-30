"""
Batched forward kinematics in PyTorch.

The GPU simulators keep the joint angles of all worlds in one array, but give no poses of links
that have no collision shape (myGym's 'endeffector' link is one). The poses are therefore computed
here from the joint angles, for all worlds at once and on the device of the angles.

Quaternions are (x, y, z, w), as in PyBullet and Bullet 4.
"""
from typing import Dict, Sequence

import numpy as np
import torch

REVOLUTE, PRISMATIC = 1, 2  # the joint codes of Bullet 4's robot models (0 is the base)


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    ax, ay, az, aw = a.unbind(-1)
    bx, by, bz, bw = b.unbind(-1)
    return torch.stack((aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx,
                        aw * bz + ax * by - ay * bx + az * bw,
                        aw * bw - ax * bx - ay * by - az * bz), dim=-1)


def quat_conjugate(q: torch.Tensor) -> torch.Tensor:
    return torch.cat((-q[..., :3], q[..., 3:]), dim=-1)


def quat_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate vectors v by unit quaternions q."""
    u, w = q[..., :3], q[..., 3:]
    t = 2.0 * torch.cross(u, v, dim=-1)
    return v + w * t + torch.cross(u, t, dim=-1)


def quat_to_matrix(q: torch.Tensor) -> torch.Tensor:
    """Unit quaternions (..., 4) to rotation matrices (..., 3, 3)."""
    x, y, z, w = q.unbind(-1)
    return torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)), dim=-1).reshape(*q.shape[:-1], 3, 3)


def matrix_to_quat(m: torch.Tensor) -> torch.Tensor:
    """Rotation matrices (..., 3, 3) to unit quaternions (..., 4) with w >= 0."""
    m00, m11, m22 = m[..., 0, 0], m[..., 1, 1], m[..., 2, 2]
    # four ways to read the quaternion from the matrix; each row is exact, the one with the largest
    # first number is taken (it divides by the largest value)
    candidates = torch.stack((
        torch.stack((1 + m00 - m11 - m22, m[..., 0, 1] + m[..., 1, 0], m[..., 0, 2] + m[..., 2, 0], m[..., 2, 1] - m[..., 1, 2]), dim=-1),
        torch.stack((m[..., 0, 1] + m[..., 1, 0], 1 - m00 + m11 - m22, m[..., 1, 2] + m[..., 2, 1], m[..., 0, 2] - m[..., 2, 0]), dim=-1),
        torch.stack((m[..., 0, 2] + m[..., 2, 0], m[..., 1, 2] + m[..., 2, 1], 1 - m00 - m11 + m22, m[..., 1, 0] - m[..., 0, 1]), dim=-1),
        torch.stack((m[..., 2, 1] - m[..., 1, 2], m[..., 0, 2] - m[..., 2, 0], m[..., 1, 0] - m[..., 0, 1], 1 + m00 + m11 + m22), dim=-1),
    ), dim=-2)
    diagonal = torch.stack((1 + m00 - m11 - m22, 1 - m00 + m11 - m22, 1 - m00 - m11 + m22, 1 + m00 + m11 + m22), dim=-1)
    best = diagonal.argmax(dim=-1)
    quat = torch.gather(candidates, -2, best[..., None, None].expand(*best.shape, 1, 4)).squeeze(-2)
    quat = quat / quat.norm(dim=-1, keepdim=True)
    return torch.where(quat[..., 3:] < 0, -quat, quat)


class ArticulationKinematics:
    """
    Poses of the links of a fixed-base articulation in reduced coordinates.

    The model is a tree of bodies: body 0 is the base, body j + 1 is moved by joint j and carries
    the links that are fixed to it. Each link has a constant pose in the frame of its body.

    :param parent: (bodies,) index of each body's parent (the base's entry is ignored)
    :param joint_type: (bodies,) REVOLUTE or PRISMATIC for each body's joint
    :param rotation, translation: (bodies, 4), (bodies, 3) pose of the joint frame in the parent body
    :param axis: (bodies, 3) joint axis in the joint frame
    :param base_position, base_orientation: pose of the base in the robot's frame
    :param link_body: (links,) body that carries each link
    :param link_position, link_rotation: (links, 3), (links, 4) pose of each link in its body
    :param link_names: names of the links
    """

    def __init__(self, parent, joint_type, rotation, translation, axis, base_position, base_orientation,
                 link_body, link_position, link_rotation, link_names: Sequence[str], device="cpu"):
        as_float = lambda x: torch.as_tensor(np.asarray(x, dtype=np.float32), device=device)
        self.device = torch.device(device)
        self.parent = [int(p) for p in parent]
        self.joint_type = [int(t) for t in joint_type]
        unknown = set(self.joint_type[1:]) - {REVOLUTE, PRISMATIC}
        if unknown:
            raise ValueError(f"only revolute and prismatic joints are supported, got joint types {sorted(unknown)}")
        self.num_bodies = len(self.parent)
        self.num_joints = self.num_bodies - 1
        self.link_body = [int(b) for b in link_body]
        self.link_names = list(link_names)
        axis = as_float(axis)[1:]
        axis = axis / axis.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        revolute = torch.tensor([t == REVOLUTE for t in self.joint_type[1:]], device=device)
        self._joint_rotation = quat_to_matrix(as_float(rotation)[1:])            # (J, 3, 3) joint frame in the parent
        self._joint_translation = as_float(translation)[1:]                      # (J, 3)
        zero = torch.zeros_like(axis[:, 0])
        skew = torch.stack((zero, -axis[:, 2], axis[:, 1], axis[:, 2], zero, -axis[:, 0], -axis[:, 1], axis[:, 0], zero), dim=-1).reshape(-1, 3, 3)
        self._axis = axis                                                        # (J, 3) joint axis in the joint frame
        self._revolute = [bool(value) for value in revolute.tolist()]
        self._skew = skew * revolute[:, None, None]                              # zero for prismatic joints: no rotation
        self._skew2 = self._skew @ self._skew
        slide = torch.einsum("jab,jb->ja", self._joint_rotation, axis)           # prismatic axis in the parent frame
        self._slide = slide * (~revolute)[:, None]
        self._base_rotation = quat_to_matrix(as_float(base_orientation))
        self._base_position = as_float(base_position)
        self._link_rotation = quat_to_matrix(as_float(link_rotation))
        self._link_position = as_float(link_position)
        self._eye = torch.eye(3, device=device)

    @classmethod
    def from_metamorphysics(cls, articulation, device="cpu") -> "ArticulationKinematics":
        """From a metamorphysics.robots.Articulation with a fixed base and one coordinate per joint."""
        if articulation.floating:
            raise ValueError("a fixed base is expected")
        a = articulation.arrays
        if list(articulation.position_index) != list(range(articulation.num_bodies - 1)):
            raise ValueError("joints with more than one coordinate (ball joints) are not supported")
        return cls(a["parent"], a["joint"], a["rotation"], a["translation"], a["axis"],
                   articulation.base_position, articulation.base_orientation, articulation.link_body,
                   articulation.link_position, articulation.link_rotation, articulation.link_names, device)

    def _chain(self, bodies) -> list:
        """The given bodies and their ancestors, parents first."""
        needed = set()
        for body in bodies:
            while body > 0 and body not in needed:
                needed.add(body)
                body = self.parent[body]
        return sorted(needed)  # a body's index is larger than its parent's

    def _body_frames(self, q: torch.Tensor, bodies):
        """Rotation matrices (N, 3, 3) and positions (N, 3) of the bodies in the chain, as dictionaries."""
        num = q.shape[0]
        sin, cos = torch.sin(q)[..., None, None], torch.cos(q)[..., None, None]
        turn = self._eye + sin * self._skew + (1.0 - cos) * self._skew2          # (N, J, 3, 3), Rodrigues' formula
        local_rotation = self._joint_rotation @ turn                             # (N, J, 3, 3)
        local_position = self._joint_translation + self._slide * q.unsqueeze(-1)  # (N, J, 3)
        rotations = {0: self._base_rotation.expand(num, 3, 3)}
        positions = {0: self._base_position.expand(num, 3)}
        for body in self._chain(bodies):
            parent = self.parent[body]
            rotations[body] = rotations[parent] @ local_rotation[:, body - 1]
            positions[body] = positions[parent] + (rotations[parent] @ local_position[:, body - 1].unsqueeze(-1)).squeeze(-1)
        return rotations, positions

    def body_poses(self, q: torch.Tensor):
        """q (N, joints) -> positions (N, bodies, 3) and orientations (N, bodies, 4) in the robot's frame."""
        rotations, positions = self._body_frames(q, range(self.num_bodies))
        order = range(self.num_bodies)
        return (torch.stack([positions[b] for b in order], dim=1),
                matrix_to_quat(torch.stack([rotations[b] for b in order], dim=1)))

    def link_poses(self, q: torch.Tensor, names: Sequence[str]) -> Dict[str, torch.Tensor]:
        """Poses (N, 7): position and quaternion (x, y, z, w) of the named links in the robot's frame."""
        links = [self.link_names.index(name) for name in names]
        rotations, positions = self._body_frames(q, [self.link_body[link] for link in links])
        poses = {}
        for name, link in zip(names, links):
            body = self.link_body[link]
            position = positions[body] + (rotations[body] @ self._link_position[link].unsqueeze(-1)).squeeze(-1)
            rotation = matrix_to_quat(rotations[body] @ self._link_rotation[link])
            poses[name] = torch.cat((position, rotation), dim=-1)
        return poses

    def link_jacobian(self, q: torch.Tensor, name: str) -> torch.Tensor:
        """
        Geometric Jacobian (N, 6, joints) of the named link in the robot's frame: column j holds the
        linear velocity of the link's origin (rows 0-2) and the angular velocity of the link (rows 3-5)
        per unit velocity of joint j. Columns of joints that do not move the link are zero.
        """
        link = self.link_names.index(name)
        body = self.link_body[link]
        rotations, positions = self._body_frames(q, [body])
        point = positions[body] + (rotations[body] @ self._link_position[link].unsqueeze(-1)).squeeze(-1)
        jacobian = q.new_zeros(q.shape[0], 6, self.num_joints)
        while body > 0:
            joint, parent = body - 1, self.parent[body]
            if self._revolute[joint]:
                # the joint's own turn leaves its axis where it is, so the body's rotation gives the axis too
                axis = (rotations[body] @ self._axis[joint].unsqueeze(-1)).squeeze(-1)
                jacobian[:, :3, joint] = torch.cross(axis, point - positions[body], dim=-1)
                jacobian[:, 3:, joint] = axis
            else:
                jacobian[:, :3, joint] = (rotations[parent] @ self._slide[joint].unsqueeze(-1)).squeeze(-1)
            body = parent
        return jacobian


def quat_to_rotvec(q: torch.Tensor) -> torch.Tensor:
    """Unit quaternions (..., 4) to rotation vectors (..., 3): axis times angle, angle between 0 and pi."""
    q = torch.where(q[..., 3:] < 0, -q, q)
    norm = q[..., :3].norm(dim=-1, keepdim=True)
    angle = 2.0 * torch.atan2(norm, q[..., 3:])
    # for small angles the vector part is half the rotation vector
    factor = torch.where(norm > 1e-8, angle / norm.clamp_min(1e-12), torch.full_like(norm, 2.0))
    return q[..., :3] * factor


def rotvec_to_quat(v: torch.Tensor) -> torch.Tensor:
    """Rotation vectors (..., 3) to unit quaternions (..., 4)."""
    angle = v.norm(dim=-1, keepdim=True)
    factor = torch.where(angle > 1e-8, torch.sin(angle / 2.0) / angle.clamp_min(1e-12), torch.full_like(angle, 0.5))
    return torch.cat((v * factor, torch.cos(angle / 2.0)), dim=-1)


def euler_to_quat(euler: torch.Tensor) -> torch.Tensor:
    """Roll, pitch, yaw (..., 3) to quaternions (..., 4), as PyBullet's getQuaternionFromEuler."""
    half = euler / 2.0
    (cr, cp, cy), (sr, sp, sy) = torch.cos(half).unbind(-1), torch.sin(half).unbind(-1)
    return torch.stack((sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
                        cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy), dim=-1)


def rotation_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Half the angle between two orientations (..., 4), as Task.calc_rot_quat: 0 for equal, pi/2 for opposite ones."""
    dot = (a * b).sum(dim=-1).abs() / (a.norm(dim=-1) * b.norm(dim=-1)).clamp_min(1e-12)
    return torch.acos(dot.clamp(max=1.0))
