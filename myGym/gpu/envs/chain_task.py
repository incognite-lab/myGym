"""
myGym's chain tasks (task types made of the letters A, G, M, D, W, F: approach, grasp, move, ...)
for N worlds at once on a GPU simulator. It reads the same config files as train.py and gives the
same observation and action vectors, rewards and network switching as envs/gym_env.py does with
PyBullet, so networks trained here load in the PyBullet environment and the other way round.

What one step does (GymEnv.step and Robot.apply_action in tensors):

    1. the action is clipped to the action range: joint targets, joint speed limits, joint force
       limits of the arm and the targets of the gripper joints (robot_action "joints_gripper")
    2. magnet: a closed gripper within 0.1 m of the object takes hold of it, an open gripper lets
       go; a held object is put to the end-effector's position before every simulation step
    3. the simulator advances by one step of 1/240 s
    4. observation, protoreward of the active subgoal, switch to the next subgoal's network when
       the active one is solved; success after the last one, failure at the step limit
    5. worlds whose episode ended are reset: robot to its initial pose, objects to new random
       places in their sampling areas

Differences from the PyBullet environment, by design:
    - a new episode starts with the free object already at rest on the table (PyBullet drops it
      from the sampled height and waits 100 steps); the rest pose is measured once when the
      environment is built
    - only the robot's links listed in ARM_COLLISION collide (the legs and the torso do not move
      into the workspace)
    - no predicates, no natural language, no cameras, no distractors

Supported so far: robots with a fixed base and robot_action "joints_gripper", one init and one
goal object, observations obj_6D / obj_xyz / endeff_6D / endeff_xyz with the additional entries
endeff_6D, endeff_xyz, joints_angles, gjoints_angles, gjoints_states, init_6D.
"""
import math
import os
import re
import xml.etree.ElementTree as ElementTree
from typing import Dict, List, Optional

import numpy as np
import torch

from myGym.gpu.env import VecEnv
from myGym.gpu.envs.chain_reward import POINTS, ChainReward, gripper_metric, subgoals_of
from myGym.gpu.sim.backend import ObjectSpec, RobotSpec

MYGYM_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
#: links of myGym's robots that can reach the objects; the others get no collision shape on the GPU
ARM_COLLISION = {"g1": ["right_shoulder_.*", "right_elbow_link", "right_wrist_.*"]}
MAGNET_DISTANCE = 0.1       # Robot.magnetize_object
OBJECT_MASS = 10.0          # EnvObject.object_mass
#: PyBullet applies the motor's force limit in each of myGym's 20 sub-steps, so a joint gets up to
#: 20 x the `force` of the action (bullet4_gates.py measures it)
PYBULLET_FORCE_SCALE = 20.0


def euler_to_quat(roll: float, pitch: float, yaw: float) -> List[float]:
    cr, sr, cp, sp, cy, sy = math.cos(roll / 2), math.sin(roll / 2), math.cos(pitch / 2), math.sin(pitch / 2), math.cos(yaw / 2), math.sin(yaw / 2)
    return [sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy]


def object_urdf(name: str) -> str:
    """The URDF of an object name, found as BaseEnv._get_urdf_filename finds it."""
    for folder, _, files in os.walk(os.path.join(MYGYM_DIR, "envs")):
        if "_old" not in folder and "urdf" in folder:
            for file in files:
                if file.startswith(name + "."):
                    return os.path.join(folder, file)
    raise FileNotFoundError(f"no URDF for the object '{name}' under {os.path.join(MYGYM_DIR, 'envs')}")


def object_spec(name: str, info: dict, position) -> ObjectSpec:
    """The collision shape of a myGym object: the convex hull of its collision mesh."""
    from myGym.gpu.sim.bullet4 import hull_points, obj_vertices
    model = info.get("urdf_name")
    urdf = object_urdf(model if isinstance(model, str) else info["obj_name"])
    mesh = ElementTree.parse(urdf).getroot().find(".//collision/geometry/mesh")
    if mesh is None:
        raise NotImplementedError(f"{urdf}: only objects with a collision mesh are supported")
    scale = [float(value) for value in mesh.get("scale", "1 1 1").split()]
    points = obj_vertices(os.path.join(os.path.dirname(urdf), mesh.get("filename"))) * np.asarray(scale)
    return ObjectSpec(name, "hull", points=hull_points(points), mass=0.0 if info.get("fixed") else OBJECT_MASS,
                      friction=1.0, position=position)


class ChainTaskEnv(VecEnv):
    """
    :param config: path of a myGym config file (configs/*.json), relative to myGym/myGym, or the
        argument dictionary of train.py
    :param num_envs: number of worlds
    :param device: torch device of observations, rewards and the simulator ("cuda" or "cpu")
    :param seed: seed of the random object positions
    :param overrides: entries of the config to replace, e.g. {"task_type": "A", "max_episode_steps": 512}
    :param normalize_actions: the networks' outputs -1 ... 1 are stretched to the action range (lowest ... highest
        value of every action element) before they are clipped; without it the outputs are the actions themselves,
        as in train.py (joint angles in rad, speed limits in rad/s, force limits in N·m)
    :param switch_penalty: False: rewards exactly as in PyBullet; True: with the penalty that the reward gave at
        the first step of a new subgoal before Rewarder._start_stage (see ChainReward)
    :param backend_options: keyword arguments of the simulator backend (myGym.gpu.sim.bullet4.Bullet4Backend)
    """

    def __init__(self, config, num_envs: int = 1024, device="cuda", seed: int = 0, overrides: Optional[dict] = None,
                 normalize_actions: bool = False, switch_penalty: bool = False, backend_options: Optional[dict] = None):
        from myGym.utils.helpers import get_gripper_dict, get_robot_dict
        if isinstance(config, dict):
            arg = dict(config, **(overrides or {}))
        else:
            from myGym.gpu.envs.pybullet_vec import load_arguments
            arg = load_arguments(config, overrides)
        self.arg_dict = arg
        self.num_envs, self.device = int(num_envs), torch.device(device)
        if "joints" not in arg["robot_action"] or "gripper" not in arg["robot_action"]:
            raise NotImplementedError(f"robot_action '{arg['robot_action']}': only 'joints_gripper' is ported to the GPU so far")
        if len(arg["task_objects"]) != 1:
            raise NotImplementedError("only tasks with one init and one goal object are ported to the GPU so far")
        robot_info = get_robot_dict()[arg["robot"]]
        if not robot_info.get("fixed", True):
            raise NotImplementedError("only robots with a fixed base are ported to the GPU so far")
        self.network_names = subgoals_of(arg["task_type"])
        self.max_episode_length = int(arg["max_episode_steps"])
        self._max_velocity = float(arg["max_velocity"][1] if isinstance(arg["max_velocity"], (list, tuple)) else arg["max_velocity"])
        self._max_force = float(arg["max_force"][1] if isinstance(arg["max_force"], (list, tuple)) else arg["max_force"])
        tensor = lambda values, dtype=torch.float32: torch.as_tensor(np.asarray(values), dtype=dtype, device=self.device)

        # ---- scene -----------------------------------------------------------------------------
        objects = arg["task_objects"][0]
        self._areas, specs = {}, []
        for role, name in (("init", "actual"), ("goal", "goal")):
            info = objects[role]
            area = info["sampling_area"]
            if any(isinstance(value, (list, tuple)) for value in area):
                raise NotImplementedError("several sampling areas for one object are not ported to the GPU yet")
            if info.get("rand_rot"):
                raise NotImplementedError("random object rotations (rand_rot) are not ported to the GPU yet")
            self._areas[name] = tensor(area).reshape(3, 2)
            centre = self._areas[name].mean(dim=1).tolist()
            specs.append(object_spec(name, info, centre))
        self._fixed = {"actual": bool(objects["init"].get("fixed")), "goal": bool(objects["goal"].get("fixed"))}
        robot = RobotSpec(urdf=MYGYM_DIR + robot_info["path"], base_position=tuple(float(v) for v in robot_info["position"]),
                          base_orientation=tuple(euler_to_quat(*robot_info["orientation"])),
                          init_joints=list(robot_info["default_joint_ori"]), max_force=self._max_force * PYBULLET_FORCE_SCALE,
                          collision_links=ARM_COLLISION.get(arg["robot"], "all"), links=["endeffector"])
        from myGym.gpu.sim.bullet4 import Bullet4Backend
        self.sim = Bullet4Backend(self.num_envs, robot, specs, device=self.device, **(backend_options or {}))

        # ---- robot -----------------------------------------------------------------------------
        names = self.sim.joint_names
        arm = [i for i, name in enumerate(names) if re.search("rjoint|pjoint", name)]
        grip = [i for i, name in enumerate(names) if "gjoint" in name]
        if sorted(arm + grip) != list(range(len(names))) or not grip:
            raise NotImplementedError(f"joints {names}: every movable joint has to be an arm joint (rjoint, pjoint) or a gripper joint (gjoint)")
        self._arm, self._grip = tensor(arm, torch.long), tensor(grip, torch.long)
        self.num_arm, self.num_grip = len(arm), len(grip)
        gripper = get_gripper_dict()[arg["robot"]]
        self._grip_close, self._grip_open = tensor(gripper["close"]), tensor(gripper["open"])
        self._init_ee = tensor(robot_info["ee_pos"])
        lower, upper = self.sim.joint_lower, self.sim.joint_upper
        zeros, ones = torch.zeros(self.num_arm, device=self.device), torch.ones(self.num_arm, device=self.device)
        # GymEnv._set_action_space: positions, speed limits, force limits of the arm, then the gripper joints
        self._action_low = torch.cat((lower[self._arm], zeros, zeros, lower[self._grip]))
        self._action_high = torch.cat((upper[self._arm], ones * self._max_velocity, ones * self._max_force, upper[self._grip]))
        self.action_low, self.action_high = self._action_low.cpu().numpy(), self._action_high.cpu().numpy()
        self.num_actions = int(self._action_low.numel())
        self.normalize_actions = bool(normalize_actions)
        self._action_offset = (self._action_high + self._action_low) / 2.0
        self._action_scale = (self._action_high - self._action_low) / 2.0
        # Robot._move_gripper: twice the speed limit and the full force for the gripper joints
        self._servo_velocity = torch.full((self.num_envs, len(names)), 2.0 * self._max_velocity, device=self.device)
        self._servo_force = torch.full((self.num_envs, len(names)), self._max_force * PYBULLET_FORCE_SCALE, device=self.device)
        self._servo_target = self.sim.init_joints.expand(self.num_envs, len(names)).clone()

        # ---- task ------------------------------------------------------------------------------
        self._observation_spec = arg["observation"]
        self._six = "6D" in self._observation_spec["actual_state"]   # vision_module.get_module_type
        self.reward = ChainReward(self.network_names, self.num_envs, self.device, switch_penalty=switch_penalty)
        self._generator = torch.Generator(device=self.device)
        self._generator.manual_seed(int(seed))
        self.held = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._max_owner = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._all = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self._identity = tensor([0.0, 0.0, 0.0, 1.0])
        self._rest = {}
        self._measure_rest_poses()
        self._obs = None
        self.num_obs = int(self._observation()[0].shape[1])
        self.reset()

    # ---- placing objects -------------------------------------------------------------------------
    def _sample(self, name: str) -> torch.Tensor:
        """Random positions (N, 3) in the object's sampling area (EnvObject.get_random_object_position)."""
        area = self._areas[name]
        return area[:, 0] + torch.rand(self.num_envs, 3, generator=self._generator, device=self.device) * (area[:, 1] - area[:, 0])

    def _measure_rest_poses(self) -> None:
        """Drop the free objects from their sampled height once and keep where they come to rest."""
        hold = self.sim.init_joints.expand(self.num_envs, -1)
        starts = {}
        for name in ("actual", "goal"):
            starts[name] = self._sample(name)
            self.sim.set_object_poses(name, torch.cat((starts[name], self._identity.expand(self.num_envs, 4)), dim=1))
        for _ in range(240):
            self.sim.set_servo(hold, self._servo_velocity, self._servo_force)
            self.sim.step()
        for name in ("actual", "goal"):
            pose = self.sim.object_pose(name)
            if self._fixed[name]:
                self._rest[name] = None
                continue
            # one world's rest pose (the median height) stands for all: the table is the same everywhere
            index = pose[:, 2].argsort()[self.num_envs // 2]
            self._rest[name] = (float(pose[index, 2]), pose[index, 3:7].clone())
            spread = float((pose[:, 2] - pose[index, 2]).abs().max())
            if spread > 0.01 or not bool(torch.isfinite(pose).all()):
                raise RuntimeError(f"the object '{name}' does not come to rest on the table (heights differ by {spread:.3f} m)")

    def _place(self, name: str, mask: torch.Tensor, pose: Optional[torch.Tensor] = None) -> None:
        if pose is not None:
            self.sim.set_object_poses(name, pose.to(self.device, torch.float32).expand(self.num_envs, 7), mask)
            return
        position = self._sample(name)
        orientation = self._identity.expand(self.num_envs, 4)
        if self._rest[name] is not None:
            height, rest_orientation = self._rest[name]
            position = torch.cat((position[:, :2], torch.full_like(position[:, :1], height)), dim=1)
            orientation = rest_orientation.expand(self.num_envs, 4)
        self.sim.set_object_poses(name, torch.cat((position, orientation), dim=1), mask)

    # ---- observation -----------------------------------------------------------------------------
    def _observation(self):
        """
        The observation vector (N, num_obs) in the layout of Task.get_observation and GymEnv.flatten_obs,
        the points (N, 4, 3) the protorewards measure between and the gripper metric (N,).
        """
        q = self.sim.q
        effector = self.sim.link_pose("endeffector")
        poses = {"actual": self.sim.object_pose("actual"), "goal": self.sim.object_pose("goal")}
        metric = gripper_metric(q[:, self._grip], self._grip_close, self._grip_open)
        # with a 6D actual state myGym's "ground truth" positions carry the orientation too
        effector_position = effector if self._six else effector[:, :3]

        def state(key: str, role: str) -> torch.Tensor:
            kind = self._observation_spec[key]
            if "endeff" in kind:
                return effector_position
            if kind in ("obj_6D", "obj_xyz"):
                return poses[role] if self._six else poses[role][:, :3]
            raise NotImplementedError(f"observation {key} = '{kind}' is not ported to the GPU")

        parts = [state("actual_state", "actual"), state("goal_state", "goal")]
        actual_position = parts[0][:, :3]
        for key in self._observation_spec["additional_obs"]:
            if key == "endeff_xyz":
                parts.append(effector[:, :3])
            elif key == "endeff_6D":
                parts.extend((effector_position, effector[:, 3:7]))
            elif key == "joints_angles":
                parts.append(q[:, self._arm])
            elif key == "gjoints_angles":
                parts.append(q[:, self._grip])
            elif key == "gjoints_states":
                parts.append(metric.unsqueeze(-1))
            elif key == "init_6D":
                parts.append(self._init_ee.expand(self.num_envs, -1))
            else:
                raise NotImplementedError(f"additional observation '{key}' is not ported to the GPU")
        by_path = {("actual_state",): actual_position, ("goal_state",): poses["goal"][:, :3],
                   ("additional_obs", "endeff_6D"): effector[:, :3], ("additional_obs", "init_6D"): self._init_ee[:3].expand(self.num_envs, 3)}
        points = torch.stack([by_path[path] for path in POINTS], dim=1)
        return torch.cat(parts, dim=1), points, metric

    def get_observations(self) -> Dict[str, torch.Tensor]:
        return self._obs

    # ---- episodes --------------------------------------------------------------------------------
    def _reset_worlds(self, mask: torch.Tensor, joints: Optional[torch.Tensor] = None,
                      actual: Optional[torch.Tensor] = None, goal: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Start a new episode in the worlds of mask; returns the observation of all worlds after it."""
        self.sim.set_joint_state(self.sim.init_joints if joints is None else joints, mask)
        self._place("actual", mask, actual)
        self._place("goal", mask, goal)
        self.held = self.held & ~mask
        self.episode_length_buf = torch.where(mask, torch.zeros_like(self.episode_length_buf), self.episode_length_buf)
        self._max_owner = torch.where(mask, torch.zeros_like(self._max_owner), self._max_owner)
        observation, points, metric = self._observation()
        # Rewarder.reset calls check_gripper_status with the one-element list [metric]
        first = ((metric.unsqueeze(-1) - self._grip_close) / (self._grip_open - self._grip_close)).clamp(0.0, 1.0).mean(dim=-1)
        self.reward.reset(mask, points, metric, first)
        return observation

    def reset(self) -> Dict[str, torch.Tensor]:
        self._obs = {"policy": self._reset_worlds(self._all), "owner": self.reward.owner.clone()}
        return self._obs

    def reset_to(self, joints: Optional[torch.Tensor] = None, actual: Optional[torch.Tensor] = None,
                 goal: Optional[torch.Tensor] = None, mask: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Start a new episode from a given state instead of a random one (for tests and replays).

        :param joints: (N, joints) or (joints,) joint angles; default: the robot's initial pose
        :param actual, goal: (N, 7) or (7,) poses of the two objects; default: random in their sampling areas
        :param mask: (N,) bool, the worlds to reset; default: all
        """
        observation = self._reset_worlds(self._all if mask is None else mask, joints, actual, goal)
        self._obs = {"policy": observation, "owner": self.reward.owner.clone()}
        return self._obs

    def step(self, actions: torch.Tensor):
        sim = self.sim
        actions = actions.to(self.device, torch.float32)
        if self.normalize_actions:
            actions = self._action_offset + self._action_scale * actions
        actions = torch.minimum(torch.maximum(actions, self._action_low), self._action_high)
        a = self.num_arm
        # magnet, from the state before the simulation step (Robot.apply_action)
        effector = sim.link_pose("endeffector")
        apple = sim.object_pose("actual")
        metric = gripper_metric(sim.q[:, self._grip], self._grip_close, self._grip_open)
        near = (effector[:, :3] - apple[:, :3]).norm(dim=-1) <= MAGNET_DISTANCE
        closed, opened = metric <= 0.15, metric >= 0.85
        self.held = torch.where(closed, self.held | near, self.held & ~opened)
        held_pose = torch.cat((effector[:, :3], self._identity.expand(self.num_envs, 4)), dim=1)
        if not self._fixed["actual"]:
            sim.set_object_poses("actual", held_pose, self.held)
        # joint commands
        self._servo_target[:, self._arm] = actions[:, :a]
        self._servo_target[:, self._grip] = actions[:, 3 * a:]
        self._servo_velocity[:, self._arm] = actions[:, a:2 * a]
        self._servo_force[:, self._arm] = actions[:, 2 * a:3 * a] * PYBULLET_FORCE_SCALE
        sim.set_servo(self._servo_target, self._servo_velocity, self._servo_force)
        sim.step()
        if not self._fixed["actual"]:
            # PyBullet pins a held object where it was put; here it has fallen for one step
            sim.set_object_poses("actual", held_pose, self.held)
        self.episode_length_buf = self.episode_length_buf + 1

        observation, points, metric = self._observation()
        rewards, finished = self.reward.compute(points, metric)
        self._max_owner = torch.maximum(self._max_owner, self.reward.owner)
        time_outs = (self.episode_length_buf >= self.max_episode_length) & ~finished
        dones = finished | time_outs
        subgoals = torch.where(finished, torch.full_like(self._max_owner, len(self.network_names)), self._max_owner)
        extras = {"time_outs": time_outs,
                  "final_obs": {"policy": observation, "owner": self.reward.owner.clone()},
                  "episode": {"success": finished.float(), "subgoals": subgoals.float(), "distance_error": self.reward.distance.clone()}}
        if bool(dones.any()):
            observation = self._reset_worlds(dones)
        self._obs = {"policy": observation, "owner": self.reward.owner.clone()}
        return self._obs, rewards, dones, extras

    def seed(self, seed: int) -> None:
        self._generator.manual_seed(int(seed))
