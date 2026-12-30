"""
Bullet 4 backend (Python module `metamorphysics`): N robot arms with their objects in one world,
separated by Bullet 4's world ids, simulated on the GPU or on the CPU.

Joint servo. myGym drives PyBullet's joints with setJointMotorControl2(POSITION_CONTROL,
targetPosition, maxVelocity, force, positionGain=0.7, velocityGain=0.3). That motor is a velocity
constraint: each step it asks for the joint velocity that brings the joint to the target, limited
to maxVelocity, and enforces it with at most `force`. Bullet 4 has an implicit PD controller per
joint, tau = kp (target - q) + kd (target_velocity - qd), whose gains and targets can be set for
every joint of every robot at every step, and one force limit per joint of the model. The servo
here uses the PD's velocity part only:

    target_velocity = clip((target - q) / dt, -max_velocity, max_velocity)
    kd              = min(servo_kd, max_force / (|target_velocity - qd| + servo_floor))
    kp              = 0

With a large kd the implicit controller reaches the target velocity within a step, as PyBullet's
motor does. A force limit below the model's limit is imitated by lowering kd so that the force of
the controller stays near max_force (it is exact for max_force = 0 and close when the limit binds
for several steps; see docs/gpu_backend_spike.md for the comparison with PyBullet).
"""
from typing import Dict, Optional, Sequence

import numpy as np
import torch

from myGym.gpu.sim.backend import ObjectSpec, RobotSpec, SimBackend
from myGym.gpu.sim.kinematics import ArticulationKinematics


def hull_points(points, max_points: int = 64) -> np.ndarray:
    """The corners of the convex hull of points (n, 3), thinned to at most max_points that are far apart."""
    from scipy.spatial import ConvexHull
    points = np.asarray(points, dtype=np.float64)
    corners = points[ConvexHull(points).vertices]
    if len(corners) <= max_points:
        return corners
    chosen = [int(np.argmax(np.linalg.norm(corners - corners.mean(0), axis=1)))]
    distance = np.linalg.norm(corners - corners[chosen[0]], axis=1)
    while len(chosen) < max_points:   # farthest point sampling keeps the outline
        chosen.append(int(np.argmax(distance)))
        distance = np.minimum(distance, np.linalg.norm(corners - corners[chosen[-1]], axis=1))
    return corners[chosen]


def obj_vertices(path: str) -> np.ndarray:
    """The vertices (n, 3) of a Wavefront .obj file."""
    with open(path) as file:
        return np.array([[float(value) for value in line.split()[1:4]] for line in file if line.startswith("v ")])


class Bullet4Backend(SimBackend):
    """
    :param num_envs: number of worlds
    :param robot: (RobotSpec) the arm of every world
    :param objects: (list of ObjectSpec) the objects of every world
    :param device: torch device of all tensors this class takes and returns
    :param sim_device: "cuda" or "cpu": where Bullet 4 simulates (default: as device)
    :param dt: time of one step in seconds (myGym: 1/240)
    :param substeps: solver sub-steps per step
    :param spacing: distance between the worlds' origins in metres
    :param servo_kd: largest velocity gain of the joint servo
    :param servo_floor: (rad/s) velocity error below which the force limit of the servo is not sharpened further
    :param armature: rotor inertia added to every joint (PyBullet has none; with it a joint without force
        falls more slowly than in PyBullet)
    """

    def __init__(self, num_envs: int, robot: RobotSpec, objects: Sequence[ObjectSpec] = (), device="cuda",
                 sim_device: Optional[str] = None, dt: float = 1.0 / 240.0, substeps: int = 1, spacing: float = 2.0,
                 servo_kd: float = 1000.0, servo_floor: float = 0.01, armature: float = 0.0,
                 max_pairs_per_body: int = 32):
        import metamorphysics as mmp
        from metamorphysics import robots
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.sim_device = sim_device or ("cuda" if self.device.type == "cuda" else "cpu")
        self.dt, self.substeps = float(dt), int(substeps)
        self.servo_kd, self.servo_floor = float(servo_kd), float(servo_floor)
        self.robot_spec, self.object_specs = robot, list(objects)
        self.object_names = [spec.name for spec in self.object_specs]

        model = robots.load_urdf(robot.urdf)
        self.joint_names = [joint.name for joint in model.movable_joints]
        self.num_joints = len(self.joint_names)
        init = list(robot.init_joints) if len(robot.init_joints) else [0.0] * self.num_joints
        if len(init) != self.num_joints:
            raise ValueError(f"{len(init)} initial joint positions for {self.num_joints} joints")
        collision = robot.collision_links if isinstance(robot.collision_links, str) else list(robot.collision_links)
        self.articulation = robots.Articulation(
            model, floating=False, base_position=tuple(robot.base_position), base_orientation=tuple(robot.base_orientation),
            joint_positions=dict(zip(self.joint_names, init)), kp=0.0, kd=self.servo_kd,
            effort_limits={name: float(robot.max_force) for name in self.joint_names}, joint_ranges="urdf",
            collision={"links": collision}, armature=armature, pd_clamp_implicit=True)
        link_names = list(self.articulation.link_names)
        self.collision_link_names = [name for name in link_names
                                     if robots.link_shapes(model, name, self.articulation.collision, False, False)]
        bodies = self.num_envs * (len(self.collision_link_names) + len(self.object_specs)) + 8
        self.world = mmp.World(device=self.sim_device, max_bodies=bodies, max_pairs_per_body=max_pairs_per_body,
                               max_shapes=1024, max_mesh_vertices=65536, max_mesh_triangles=131072)
        self.world.set_gravity([0.0, 0.0, -9.81])
        self.world.add_body(0.0, [0.0, 0.0, 0.0], shape=self.world.register_plane_shape(0.0, 0.0, 1.0, 0.0))
        self.sim = robots.Coupling(self.world, frame_dt=self.dt, substeps=self.substeps)
        self.arms = self.sim.add_robots(self.articulation, num_copies=self.num_envs, spacing=spacing, visual_hulls=False)
        origins = np.asarray(self.arms.origins, dtype=np.float32)
        self._first_object = None
        for spec in self.object_specs:
            shapes = self._register_shapes(spec)
            for index in range(self.num_envs):
                shape = shapes[index % len(shapes)]
                body = self.world.add_body(float(spec.mass), (origins[index] + np.asarray(spec.position, dtype=np.float32)).tolist(),
                                           list(spec.orientation), shape, friction=float(spec.friction))
                self.sim.set_body_world(body, index)
                if self._first_object is None:
                    self._first_object = body
        self.world.finalize()
        self.sim.start()
        self.num_bodies = int(self.world.num_bodies)

        as_tensor = lambda values: torch.as_tensor(np.asarray(values, dtype=np.float32), device=self.device)
        self.origins = as_tensor(origins)
        self.joint_lower = as_tensor([joint.lower for joint in model.movable_joints])
        self.joint_upper = as_tensor([joint.upper for joint in model.movable_joints])
        self.init_joints = as_tensor(init)
        self.kinematics = ArticulationKinematics.from_metamorphysics(self.articulation, device=self.device)
        self._link_names = list(robot.links)
        self._control = torch.zeros(self.num_envs, self.num_joints, 4, device=self.device)
        self._objects = torch.zeros(len(self.object_specs), self.num_envs, 13, device=self.device)
        self._objects_changed = self._joints_changed = False
        self._links: Dict[str, torch.Tensor] = {}
        self._read()

    # ---- construction --------------------------------------------------------------------------
    def _register_shapes(self, spec: ObjectSpec) -> list:
        """The shape of the object, or one shape per variant (world i gets shape i modulo their number)."""
        if spec.variants is None:
            return [self._register_shape(spec)]
        if spec.shape != "hull":
            raise ValueError(f"object '{spec.name}': variants are point sets of hulls")
        return [self.world.register_convex_hull_shape(np.asarray(points, dtype=np.float32).reshape(-1).tolist(), [1.0, 1.0, 1.0])
                for points in spec.variants]

    def _register_shape(self, spec: ObjectSpec) -> int:
        if spec.shape == "box":
            return self.world.register_box_shape(*[float(value) for value in spec.size])
        if spec.shape == "sphere":
            return self.world.register_sphere_shape(float(spec.size[0]))
        if spec.shape == "hull":
            points = np.asarray(spec.points, dtype=np.float32)
            return self.world.register_convex_hull_shape(points.reshape(-1).tolist(), [1.0, 1.0, 1.0])
        raise ValueError(f"unknown shape '{spec.shape}' of object '{spec.name}'")

    # ---- reading -------------------------------------------------------------------------------
    def _read(self) -> None:
        self.q = torch.as_tensor(self.arms.get("q"), device=self.device).reshape(self.num_envs, self.num_joints)
        self.qd = torch.as_tensor(self.arms.get("qd"), device=self.device).reshape(self.num_envs, self.num_joints)
        if self.object_specs:
            count = len(self.object_specs) * self.num_envs
            states = self.world.get_body_states()[self._first_object:self._first_object + count]
            states = torch.as_tensor(states, device=self.device).reshape(len(self.object_specs), self.num_envs, 13).clone()
            states[:, :, :3] -= self.origins
            self._objects = states
        self._objects_changed = False
        self._links = {}

    def link_pose(self, name: str) -> torch.Tensor:
        if name not in self._links:
            names = list(dict.fromkeys(self._link_names + [name]))
            self._links = self.kinematics.link_poses(self.q, names)
        return self._links[name]

    def object_pose(self, name: str) -> torch.Tensor:
        return self._objects[self.object_names.index(name), :, :7]

    def object_velocity(self, name: str) -> torch.Tensor:
        return self._objects[self.object_names.index(name), :, 7:]

    # ---- writing -------------------------------------------------------------------------------
    def set_object_poses(self, name: str, poses: torch.Tensor, mask: Optional[torch.Tensor] = None) -> None:
        index = self.object_names.index(name)
        new = torch.cat((poses.to(self.device, torch.float32), torch.zeros(self.num_envs, 6, device=self.device)), dim=1)
        self._objects[index] = new if mask is None else torch.where(mask.unsqueeze(-1), new, self._objects[index])
        self._objects_changed = True

    def set_joint_state(self, q: torch.Tensor, mask: Optional[torch.Tensor] = None, qd: Optional[torch.Tensor] = None) -> None:
        q = q.to(self.device, torch.float32).expand(self.num_envs, self.num_joints)
        qd = torch.zeros_like(self.q) if qd is None else qd.to(self.device, torch.float32).expand(self.num_envs, self.num_joints)
        if mask is not None:
            q, qd = torch.where(mask.unsqueeze(-1), q, self.q), torch.where(mask.unsqueeze(-1), qd, self.qd)
        self.q, self.qd = q.clone(), qd.clone()
        self._joints_changed = True
        self._links = {}

    def set_servo(self, target: torch.Tensor, max_velocity: torch.Tensor, max_force: torch.Tensor) -> None:
        target = torch.minimum(torch.maximum(target, self.joint_lower), self.joint_upper)
        velocity = ((target - self.q) / self.dt).clamp(-max_velocity, max_velocity)
        gain = (max_force / ((velocity - self.qd).abs() + self.servo_floor)).clamp(max=self.servo_kd)
        self._control[:, :, 0] = target
        self._control[:, :, 2] = gain
        self.arms.set("control", self._control.cpu().numpy())
        self.arms.set("target_velocity", velocity.cpu().numpy())

    def _write(self) -> None:
        if self._joints_changed:
            self.arms.set("q", self.q.cpu().numpy())
            self.arms.set("qd", self.qd.cpu().numpy())
            self.sim.sync()
            self._joints_changed = False
        if self._objects_changed:
            states = self._objects.clone()
            states[:, :, :3] += self.origins
            self.world.set_body_states(states.reshape(-1, 13).cpu().numpy(), first=self._first_object)
            self._objects_changed = False

    def flush(self) -> None:
        """Send the poses and joint states that were set to the simulator without stepping."""
        self._write()

    def step(self) -> None:
        self._write()
        self.sim.step(1)
        self._read()

    def memory(self) -> Dict[str, float]:
        info = {}
        if self.sim_device != "cpu" and torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            info["gpu_used_mb"] = (total - free) / 2 ** 20
            info["gpu_total_mb"] = total / 2 ** 20
        return info
