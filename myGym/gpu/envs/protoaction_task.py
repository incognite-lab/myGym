"""
The scene and the tasks of the ProtoAction experiment (myGym/protoaction, configs/protoaction_experiment.json)
for N worlds at once on the GPU simulator. One environment serves every chain of the experiment
(A, AG, AGM, AGR, AGMR, ...): set_chain() changes the chain without building the worlds again.

What it adds to the chain tasks of chain_task.py, each as the PyBullet environment does it:

    scene       one of several objects per world (world i holds object i modulo their number), a target
                that is a pose only (the target models have no collision shape): position random in the
                target area, turned by random Euler angles within "target_rot_range_deg"
    goal test   success is decided apart from the reward (Task.goal_test_passed): the object within
                "position" metres of the target and, in chains that turn it, within "orientation_deg"
                degrees. Chains that are no task of the experiment (A, AG) end inside the reward.
    predicates  a subgoal hands over only when its predicates hold (protoaction.common.chain_predicates):
                the gripper within "gripper_at_distance" of the object after approach, and holding it
                (closed, within 0.15 m) after the others. set_predicates() adds lists written as in a
                PyBullet config, with any predicate of the simulator (gpu/envs/predicates.py)
    held object in chains with rotate it keeps the orientation it had relative to the gripper when it was
                grasped (Robot.set_offset_quat / object_transform)
    rewards     protorewards with rotation and tolerances (chain_reward.py), or the hand-written reward
                of the single-network baselines (handcrafted.py)
    pose steps  the interface of myGym/protoaction/rotate_pose.py for the networks that use it: 6 + g
                numbers between -1 and 1, a shift of the gripper of at most 1 cm, a turn of at most
                0.05 rad (rotation vector, world frame) and the gripper joints from open to closed.
                Inverse kinematics is one damped least-squares step on the Jacobian; velocity and force
                limits are the largest ones.
    way to the goal   12 numbers after the 42 of the observation: target minus object position and the
                turn still needed as a rotation vector, each in the world's and in the gripper's frame

Networks with joint targets read the first 42 numbers of the observation and give 33 numbers; networks
with pose steps read all 54 and give 9 (g1). `network_shapes` tells the runner which is which.
"""
import math
import os
import re
import xml.etree.ElementTree as ElementTree
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import torch

from myGym.gpu.env import VecEnv
from myGym.gpu.envs.chain_reward import LETTERS, POINTS, ChainReward, gripper_metric
from myGym.gpu.envs.chain_task import ARM_COLLISION, MAGNET_DISTANCE, MYGYM_DIR, OBJECT_MASS, PYBULLET_FORCE_SCALE, object_urdf
from myGym.gpu.envs.chain_task import euler_to_quat as base_quat
from myGym.gpu.envs.handcrafted import HandcraftedReward
from myGym.gpu.envs.predicates import POSE_TOLERANCE_DEG, Body, Scene, TensorPredicates, table_body
from myGym.gpu.sim.backend import ObjectSpec, RobotSpec
from myGym.gpu.sim.kinematics import euler_to_quat, quat_conjugate, quat_mul, quat_rotate, quat_to_rotvec, rotation_distance

TASKS = ("AGM", "AGR", "AGMR")          # chains with the goal test (protoaction.common.TASKS)
CLOSE = 0.02                            # GripperAt without "gripper_at_distance" (envs/predicates.py)
HOLDING_DISTANCE = 0.15                 # IsHolding.DISTANCE_THRESHOLD
SHIFT, TURN = 0.01, 0.05                # largest pose step: metres and radians (protoaction.rotate_pose)
WAY_NUMBERS = 12
OBSERVATION = {"actual_state": "obj_6D", "goal_state": "obj_6D",
               "additional_obs": ["endeff_6D", "joints_angles", "gjoints_angles", "gjoints_states", "init_6D"]}
POSE_LETTERS = "RT"                     # ProtoActions that command pose steps by default


def hull_of(name: str) -> np.ndarray:
    """The corners of the convex hull of an object's collision mesh, in the frame PyBullet reports poses in."""
    from myGym.gpu.sim.bullet4 import hull_points, obj_vertices
    urdf = object_urdf(name)
    root = ElementTree.parse(urdf).getroot()
    mesh = root.find(".//collision/geometry/mesh")
    if mesh is None:
        raise NotImplementedError(f"{urdf}: only objects with a collision mesh are supported")
    offset = lambda element: np.array([float(v) for v in (element.get("xyz", "0 0 0") if element is not None else "0 0 0").split()])
    # PyBullet's base pose is the pose of the inertial frame; the mesh sits at collision origin - inertial origin
    shift = offset(root.find(".//collision/origin")) - offset(root.find(".//inertial/origin"))
    scale = [float(value) for value in mesh.get("scale", "1 1 1").split()]
    points = obj_vertices(os.path.join(os.path.dirname(urdf), mesh.get("filename"))) * np.asarray(scale) + shift
    return hull_points(points)


def way_to_goal(actual: torch.Tensor, goal: torch.Tensor, gripper_orientation: torch.Tensor) -> torch.Tensor:
    """
    The 12 numbers PoseSteps.observation adds (N, 12): target minus object position and the turn that
    is still needed as a rotation vector, both in the world's frame and then both in the gripper's.

    :param actual, goal: (N, 7) poses of the object and of the target
    :param gripper_orientation: (N, 4) quaternion of the end-effector
    """
    position = goal[:, :3] - actual[:, :3]
    turn = quat_to_rotvec(quat_mul(goal[:, 3:7], quat_conjugate(actual[:, 3:7])))
    inverse = quat_conjugate(gripper_orientation)
    return torch.cat((position, turn, quat_rotate(inverse, position), quat_rotate(inverse, turn)), dim=1)


class ProtoActionEnv(VecEnv):
    """
    :param setup: the setup of the experiment (protoaction.common.load_setup): simulator, scene, goal test
    :param chain: the chain to start with, e.g. "AGM"
    :param num_envs: number of worlds
    :param device: torch device
    :param seed: seed of the random scenes
    :param reward_mode: "protorewards" or "handcrafted" (the single-network baselines; tasks AGM, AGR, AGMR)
    :param interface: what the networks command. None: joint targets, and pose steps for rotate and
        transform; "joints" or "pose": the same for every network of the chain (a single network needs
        that); or a dictionary from the letter of a ProtoAction to "joints" or "pose"
    :param damping: damping of the inverse kinematics of the pose steps
    :param backend_options: keyword arguments of myGym.gpu.sim.bullet4.Bullet4Backend
    """

    def __init__(self, setup: dict, chain: str = "AGM", num_envs: int = 8192, device="cuda", seed: int = 0,
                 reward_mode: str = "protorewards", interface: Union[None, str, dict] = None, damping: float = 0.02,
                 backend_options: Optional[dict] = None):
        from myGym.utils.helpers import get_gripper_dict, get_robot_dict
        self.setup = setup
        sim, scene = setup["simulator"], setup["scene"]
        self.num_envs, self.device = int(num_envs), torch.device(device)
        if sim["robot_action"] != "joints_gripper":
            raise NotImplementedError(f"robot_action '{sim['robot_action']}': the experiment is ported for 'joints_gripper'")
        if sim["observation"] != OBSERVATION:
            raise NotImplementedError(f"only the observation of the experiment is ported: {OBSERVATION}")
        if len(scene["objects"]) != len(scene["targets"]):
            raise ValueError("the scene needs one target per object")
        robot_info = get_robot_dict()[sim["robot"]]
        self.max_episode_length = int(sim["max_episode_steps"])
        last = lambda value: float(value[1] if isinstance(value, (list, tuple)) else value)
        self._max_velocity, self._max_force = last(sim["max_velocity"]), last(sim["max_force"])
        self._protorewards = sim.get("protorewards", "protorewards.json")
        self._gripper_at = float(setup.get("gripper_at_distance") or CLOSE)
        self.damping = float(damping)
        tensor = lambda values, dtype=torch.float32: torch.as_tensor(np.asarray(values), dtype=dtype, device=self.device)

        # ---- scene -----------------------------------------------------------------------------
        self.object_names = list(scene["objects"])
        self.variant = torch.arange(self.num_envs, device=self.device) % len(self.object_names)
        self._object_area = tensor(scene["object_area"]).reshape(3, 2)
        self._target_area = tensor(scene["target_area"]).reshape(3, 2)
        self._target_turn = tensor(scene.get("target_rot_range_deg", [0, 0, 0])) * (math.pi / 180.0)
        hulls = [hull_of(name) for name in self.object_names]
        spec = ObjectSpec("actual", "hull", variants=hulls, mass=OBJECT_MASS,
                          friction=1.0, position=self._object_area.mean(dim=1).tolist())
        # the box around each object in its own frame, and the area the robot reaches, for the predicates
        self._box_centre = tensor(np.stack([(hull.min(axis=0) + hull.max(axis=0)) / 2.0 for hull in hulls]))
        self._box_half = tensor(np.stack([(hull.max(axis=0) - hull.min(axis=0)) / 2.0 for hull in hulls]))
        self._reachable = tensor(robot_info["reachable"]) if "reachable" in robot_info else None
        self.predicates: Optional[TensorPredicates] = None
        robot = RobotSpec(urdf=MYGYM_DIR + robot_info["path"], base_position=tuple(float(v) for v in robot_info["position"]),
                          base_orientation=tuple(base_quat(*robot_info["orientation"])),
                          init_joints=list(robot_info["default_joint_ori"]), max_force=self._max_force * PYBULLET_FORCE_SCALE,
                          collision_links=ARM_COLLISION.get(sim["robot"], "all"), links=["endeffector"])
        from myGym.gpu.sim.bullet4 import Bullet4Backend
        self.sim = Bullet4Backend(self.num_envs, robot, [spec], device=self.device, **(backend_options or {}))

        # ---- robot -----------------------------------------------------------------------------
        names = self.sim.joint_names
        arm = [i for i, name in enumerate(names) if re.search("rjoint|pjoint", name)]
        grip = [i for i, name in enumerate(names) if "gjoint" in name]
        if sorted(arm + grip) != list(range(len(names))) or not grip:
            raise NotImplementedError(f"joints {names}: every movable joint has to be an arm joint (rjoint, pjoint) or a gripper joint (gjoint)")
        self._arm, self._grip = tensor(arm, torch.long), tensor(grip, torch.long)
        self.num_arm, self.num_grip = len(arm), len(grip)
        gripper = get_gripper_dict()[sim["robot"]]
        self._grip_close, self._grip_open = tensor(gripper["close"]), tensor(gripper["open"])
        self._init_ee = tensor(robot_info["ee_pos"])
        lower, upper = self.sim.joint_lower, self.sim.joint_upper
        zeros, ones = torch.zeros(self.num_arm, device=self.device), torch.ones(self.num_arm, device=self.device)
        self._action_low = torch.cat((lower[self._arm], zeros, zeros, lower[self._grip]))
        self._action_high = torch.cat((upper[self._arm], ones * self._max_velocity, ones * self._max_force, upper[self._grip]))
        self.action_low, self.action_high = self._action_low.cpu().numpy(), self._action_high.cpu().numpy()
        self.num_actions = int(self._action_low.numel())
        self.num_pose_actions = 6 + self.num_grip
        self._action_offset = (self._action_high + self._action_low) / 2.0
        self._action_scale = (self._action_high - self._action_low) / 2.0
        self._servo_velocity = torch.full((self.num_envs, len(names)), 2.0 * self._max_velocity, device=self.device)
        self._servo_force = torch.full((self.num_envs, len(names)), self._max_force * PYBULLET_FORCE_SCALE, device=self.device)
        self._servo_target = self.sim.init_joints.expand(self.num_envs, len(names)).clone()
        self._eye6 = torch.eye(6, device=self.device)

        # ---- episodes --------------------------------------------------------------------------
        self._training_generator = torch.Generator(device=self.device)
        self._training_generator.manual_seed(int(seed))
        self._generator = self._training_generator
        self._identity = tensor([0.0, 0.0, 0.0, 1.0])
        self._all = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self.goal_pose = torch.cat((self._target_area.mean(dim=1), self._identity)).expand(self.num_envs, 7).clone()
        self.held = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._start_pose = torch.cat((self._object_area.mean(dim=1), self._identity)).expand(self.num_envs, 7).clone()
        self.offset = self._identity.expand(self.num_envs, 4).clone()
        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._max_owner = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._measure_rest_poses()
        self._obs = None
        self.num_base_obs = int(self._observation()["vector"].shape[1]) - WAY_NUMBERS
        self.num_obs = self.num_base_obs + WAY_NUMBERS
        self.set_chain(chain, reward_mode, interface)

    # ---- the chain ---------------------------------------------------------------------------------
    def set_chain(self, chain: str, reward_mode: Optional[str] = None, interface: Union[None, str, dict] = "keep") -> Dict[str, torch.Tensor]:
        """Switch to another chain of the setup (reward mode and interface stay unless given) and start new episodes."""
        chain = chain.upper()
        unknown = [letter for letter in chain if letter not in LETTERS]
        if unknown or not chain:
            raise ValueError(f"chain '{chain}': unknown ProtoActions {unknown}")
        if reward_mode is not None:
            self.reward_mode = reward_mode
        if interface != "keep":
            self._interface = interface
        if self.reward_mode not in ("protorewards", "handcrafted"):
            raise ValueError(f"reward_mode must be 'protorewards' or 'handcrafted', got {self.reward_mode!r}")
        self.chain = chain
        self.predicates = None          # lists given with set_predicates() belong to the chain they were given for
        self.network_names = [LETTERS[letter] for letter in chain]
        self.goal_test = dict(self.setup["goal_test"]) if chain in TASKS else None
        self._rotation_matters = any(letter in chain for letter in "RT")        # Task.rotation_matters
        # GymEnv: robot.orientation_in_rew: a held object turns with the gripper only in chains with Rotate, else
        # it keeps the identity orientation. With "held_object_turns": "always" in the setup it turns with the
        # gripper in every chain, so that a network meets the same object orientations in every chain.
        self._orientation_held = "R" in chain or self.setup.get("held_object_turns") == "always"
        choice = self._interface
        kinds = [choice if isinstance(choice, str) else (choice or {}).get(letter, "pose" if letter in POSE_LETTERS and choice is None else "joints")
                 for letter in chain]
        if set(kinds) - {"joints", "pose"}:
            raise ValueError(f"interface must be 'joints' or 'pose', got {kinds}")
        self.interfaces = kinds
        self.network_shapes = [(self.num_obs, self.num_pose_actions) if kind == "pose" else (self.num_base_obs, self.num_actions)
                               for kind in kinds]
        self._pose_stage = torch.tensor([kind == "pose" for kind in kinds], dtype=torch.bool, device=self.device)
        self._any_pose = bool(self._pose_stage.any())
        # predicates after each ProtoAction: GripperAt after approach, GripperAt and IsHolding after the others
        self._needs_hold = torch.tensor([letter != "A" for letter in chain], dtype=torch.bool, device=self.device)
        self.reward = ChainReward(self.network_names, self.num_envs, self.device, protorewards=self._protorewards,
                                  goal_test=self.goal_test)
        self.handcrafted = None
        if self.reward_mode == "handcrafted":
            self.handcrafted = HandcraftedReward(chain, self.num_envs, self.device, self.setup.get("handcrafted"))
        return self.reset()

    # ---- predicates ----------------------------------------------------------------------------------
    def set_predicates(self, predicates, names: Optional[dict] = None) -> None:
        """
        Predicates to check besides the task's own, written as in a PyBullet config:
        {"subgoal1": ["GripperAt(object1): True"], ..., "goal": ["Lifted(object1): True"]}.
        The ProtoAction at position k of the chain hands over (the last one: is finished) only where the
        list "subgoal<k>" (the last one: "goal") holds; "init" is not used, scenes are drawn from the
        areas of the setup. Any predicate of the simulator can be named (gpu/envs/predicates.py).
        The lists stay until the chain is changed; None removes them.

        :param names: the names the lists use for the object and the target, e.g. those of a generated
            task: {"apple1": "object", "banana1": "target"} (predicates.names_of(config) gives them).
            Default: "object1" and "target1"; "object", "target" and "table" are always known.
        """
        if predicates is None:
            self.predicates = None
            return
        names = {"object1": "object", "target1": "target"} if names is None else names
        checks = TensorPredicates(predicates, names, bodies=("object", "target", "table"))
        stages = [TensorPredicates.key_of(position, len(self.chain)) for position in range(len(self.chain))]
        unused = sorted(key for key in checks.lists if key not in stages and key != "init")
        if unused:
            raise ValueError(f"the chain {self.chain} has the lists {', '.join(stages)}; no ProtoAction for: {', '.join(unused)}")
        self.predicates = checks

    def predicate_scene(self) -> Scene:
        """What the predicates read (gpu/envs/predicates.py), from the state all worlds are in now."""
        effector, actual, goal = self.sim.link_pose("endeffector"), self.sim.object_pose("actual"), self.goal_pose
        metric = gripper_metric(self.sim.q[:, self._grip], self._grip_close, self._grip_open)
        tolerance = (getattr(self, "goal_test", None) or {}).get("orientation_deg", POSE_TOLERANCE_DEG)
        bodies = {
            "object": Body(actual[:, :3], actual[:, 3:7], half=self._box_half[self.variant], centre=self._box_centre[self.variant],
                           velocity=self.sim.object_velocity("actual"), start=self._start_pose, held=self.held),
            "target": Body(goal[:, :3], goal[:, 3:7], solid=False),          # a pose only
            "table": table_body(self.num_envs, self.device),                 # the plane the objects lie on
        }
        return Scene(bodies, effector[:, :3], metric, reachable=self._reachable,
                     gripper_at_distance=self._gripper_at, pose_tolerance_deg=float(tolerance))

    def _predicates_allow(self, stage: torch.Tensor) -> torch.Tensor:
        """(N,) bool: the lists of set_predicates() hold for the ProtoAction every world is in (all true without lists)."""
        if self.predicates is None:
            return self._all
        return self.predicates.after(stage, len(self.chain), self.predicate_scene())

    def single_shape(self):
        """(observation numbers, action numbers) of one network that serves the whole chain."""
        if len(set(self.interfaces)) != 1:
            raise ValueError(f"one network for the chain {self.chain} needs one interface, the chain has {self.interfaces}")
        return self.network_shapes[0]

    # ---- scenes ------------------------------------------------------------------------------------
    def fixed_scenes(self, seed: Optional[int]) -> None:
        """
        With a seed: the scenes of the following resets are drawn from a generator started with it, so
        the first reset of all worlds gives the same scenes every time (the stored scenes of an
        evaluation). With None: back to the scenes of training, which go on where they were.
        """
        if seed is None:
            self._generator = self._training_generator
        else:
            self._generator = torch.Generator(device=self.device)
            self._generator.manual_seed(int(seed))

    def _sample_scene(self):
        """Object poses and target poses (N, 7) of new episodes (EnvObject.get_random_object_position, GymEnv._place_object)."""
        draws = torch.rand(self.num_envs, 9, generator=self._generator, device=self.device)
        inside = lambda area, u: area[:, 0] + u * (area[:, 1] - area[:, 0])
        position = inside(self._object_area, draws[:, :3])
        position = torch.cat((position[:, :2], self._rest_height[self.variant].unsqueeze(-1)), dim=1)
        actual = torch.cat((position, self._rest_orientation[self.variant]), dim=1)
        turn = euler_to_quat((2.0 * draws[:, 6:9] - 1.0) * self._target_turn)
        goal = torch.cat((inside(self._target_area, draws[:, 3:6]), turn), dim=1)
        return actual, goal

    def _measure_rest_poses(self) -> None:
        """Drop every object from the sampled height once and keep where each kind comes to rest."""
        hold = self.sim.init_joints.expand(self.num_envs, -1)
        draws = torch.rand(self.num_envs, 3, generator=self._generator, device=self.device)
        start = self._object_area[:, 0] + draws * (self._object_area[:, 1] - self._object_area[:, 0])
        self.sim.set_object_poses("actual", torch.cat((start, self._identity.expand(self.num_envs, 4)), dim=1))
        for _ in range(240):
            self.sim.set_servo(hold, self._servo_velocity, self._servo_force)
            self.sim.step()
        pose = self.sim.object_pose("actual")
        heights, orientations = [], []
        for index, name in enumerate(self.object_names):
            rows = (self.variant == index).nonzero(as_tuple=True)[0]
            if rows.numel() == 0:
                heights.append(float(self._object_area[2].mean()))
                orientations.append(self._identity.clone())
                continue
            # one world's rest pose (the median height) stands for all of its kind: the table is the same everywhere
            chosen = rows[pose[rows, 2].argsort()[rows.numel() // 2]]
            spread = float((pose[rows, 2] - pose[chosen, 2]).abs().max())
            if spread > 0.01 or not bool(torch.isfinite(pose[rows]).all()):
                raise RuntimeError(f"the object '{name}' does not come to rest on the table (heights differ by {spread:.3f} m)")
            heights.append(float(pose[chosen, 2]))
            orientations.append(pose[chosen, 3:7].clone())
        self._rest_height = torch.tensor(heights, device=self.device)
        self._rest_orientation = torch.stack(orientations)

    # ---- observation -------------------------------------------------------------------------------
    def _observation(self) -> Dict[str, torch.Tensor]:
        """The observation vector (N, 54) and the quantities rewards, predicates and the goal test are made of."""
        q = self.sim.q
        effector = self.sim.link_pose("endeffector")
        actual, goal = self.sim.object_pose("actual"), self.goal_pose
        metric = gripper_metric(q[:, self._grip], self._grip_close, self._grip_open)
        init = self._init_ee.expand(self.num_envs, -1)
        vector = torch.cat((actual, goal, effector, effector[:, 3:7], q[:, self._arm], q[:, self._grip], metric.unsqueeze(-1), init,
                            way_to_goal(actual, goal, effector[:, 3:7])), dim=1)
        by_path = {("actual_state",): actual[:, :3], ("goal_state",): goal[:, :3],
                   ("additional_obs", "endeff_6D"): effector[:, :3], ("additional_obs", "init_6D"): init[:, :3]}
        return {"vector": vector, "points": torch.stack([by_path[path] for path in POINTS], dim=1), "metric": metric,
                "rotation": rotation_distance(actual[:, 3:7], goal[:, 3:7]),
                "gripper_to_object": (effector[:, :3] - actual[:, :3]).norm(dim=-1),
                "object_to_goal": (actual[:, :3] - goal[:, :3]).norm(dim=-1)}

    def get_observations(self) -> Dict[str, torch.Tensor]:
        return self._obs

    # ---- episodes ----------------------------------------------------------------------------------
    def _reset_worlds(self, mask: torch.Tensor, joints: Optional[torch.Tensor] = None,
                      actual: Optional[torch.Tensor] = None, goal: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Start a new episode in the worlds of mask; returns the observation of all worlds after it."""
        self.sim.set_joint_state(self.sim.init_joints if joints is None else joints, mask)
        new_actual, new_goal = self._sample_scene()
        if actual is not None:
            new_actual = actual.to(self.device, torch.float32).expand(self.num_envs, 7)
        if goal is not None:
            new_goal = goal.to(self.device, torch.float32).expand(self.num_envs, 7)
        self.sim.set_object_poses("actual", new_actual, mask)
        self.goal_pose = torch.where(mask.unsqueeze(-1), new_goal, self.goal_pose)
        self.held = self.held & ~mask
        self.offset = torch.where(mask.unsqueeze(-1), self._identity, self.offset)
        self.episode_length_buf = torch.where(mask, torch.zeros_like(self.episode_length_buf), self.episode_length_buf)
        self._max_owner = torch.where(mask, torch.zeros_like(self._max_owner), self._max_owner)
        seen = self._observation()
        metric = seen["metric"]
        # Rewarder.reset calls check_gripper_status with the one-element list [metric]
        first = ((metric.unsqueeze(-1) - self._grip_close) / (self._grip_open - self._grip_close)).clamp(0.0, 1.0).mean(dim=-1)
        self.reward.reset(mask, seen["points"], metric, first, seen["rotation"])
        if self.handcrafted is not None:
            self.handcrafted.reset(mask, seen["gripper_to_object"], seen["object_to_goal"], metric, self.held, seen["rotation"])
        return seen["vector"]

    def reset(self) -> Dict[str, torch.Tensor]:
        self._obs = {"policy": self._reset_worlds(self._all), "owner": self.reward.owner.clone()}
        return self._obs

    def reset_to(self, joints: Optional[torch.Tensor] = None, actual: Optional[torch.Tensor] = None,
                 goal: Optional[torch.Tensor] = None, mask: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Start a new episode from a given state instead of a random one (tests, stored scenes).

        :param joints: (N, joints) or (joints,) joint angles; default: the robot's initial pose
        :param actual, goal: (N, 7) or (7,) poses of the object and of the target; default: random
        :param mask: (N,) bool, the worlds to reset; default: all
        """
        observation = self._reset_worlds(self._all if mask is None else mask, joints, actual, goal)
        self._obs = {"policy": observation, "owner": self.reward.owner.clone()}
        return self._obs

    def pose_step_targets(self, actions: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        """Joint targets of the arm (N, arm) for the pose steps in actions[:, :6]: one damped least-squares step."""
        step = actions[:, :6].clamp(-1.0, 1.0)
        wanted = torch.cat((SHIFT * step[:, :3], TURN * step[:, 3:6]), dim=1)
        jacobian = self.sim.kinematics.link_jacobian(q, "endeffector")[:, :, self._arm]
        gram = jacobian @ jacobian.transpose(1, 2) + self.damping ** 2 * self._eye6
        change = (jacobian.transpose(1, 2) @ torch.linalg.solve(gram, wanted.unsqueeze(-1))).squeeze(-1)
        return torch.minimum(torch.maximum(q[:, self._arm] + change, self._action_low[:self.num_arm]), self._action_high[:self.num_arm])

    def _simulate(self, actions: torch.Tensor) -> None:
        """One simulation step with the actions of the networks that act now: motors, magnet, held object."""
        sim, a, g = self.sim, self.num_arm, self.num_grip
        actions = actions.to(self.device, torch.float32)
        if actions.shape[1] < self.num_actions:      # a single network with pose steps gives fewer numbers
            actions = torch.nn.functional.pad(actions, (0, self.num_actions - actions.shape[1]))
        owner = self.reward.owner
        q = sim.q
        # joint targets, velocity limits, force limits and gripper targets from numbers between -1 and 1
        motors = self._action_offset + self._action_scale * actions
        motors = torch.minimum(torch.maximum(motors, self._action_low), self._action_high)
        arm_target, velocity, force, grip_target = motors[:, :a], motors[:, a:2 * a], motors[:, 2 * a:3 * a], motors[:, 3 * a:]
        if self._any_pose:
            pose = self._pose_stage[owner].unsqueeze(-1)
            low, high = self._action_low[3 * a:], self._action_high[3 * a:]
            arm_target = torch.where(pose, self.pose_step_targets(actions, q), arm_target)
            velocity = torch.where(pose, torch.full_like(velocity, self._max_velocity), velocity)
            force = torch.where(pose, torch.full_like(force, self._max_force), force)
            grip_target = torch.where(pose, low + (actions[:, 6:6 + g].clamp(-1.0, 1.0) + 1.0) / 2.0 * (high - low), grip_target)
        # magnet, from the state before the simulation step (Robot.apply_action)
        effector = sim.link_pose("endeffector")
        actual = sim.object_pose("actual")
        # where the object started the episode (Lifted and Upright compare with it)
        self._start_pose = torch.where((self.episode_length_buf == 0).unsqueeze(-1), actual, self._start_pose)
        metric = gripper_metric(q[:, self._grip], self._grip_close, self._grip_open)
        near = (effector[:, :3] - actual[:, :3]).norm(dim=-1) <= MAGNET_DISTANCE
        closed, opened = metric <= 0.15, metric >= 0.85
        taken = closed & near & ~self.held
        self.held = torch.where(closed, self.held | near, self.held & ~opened)
        if self._orientation_held:
            # offset = object^-1 * gripper at the grasp; the object then keeps gripper * offset^-1
            self.offset = torch.where(taken.unsqueeze(-1), quat_mul(quat_conjugate(actual[:, 3:7]), effector[:, 3:7]), self.offset)
            orientation = quat_mul(effector[:, 3:7], quat_conjugate(self.offset))
        else:
            orientation = self._identity.expand(self.num_envs, 4)
        held_pose = torch.cat((effector[:, :3], orientation), dim=1)
        sim.set_object_poses("actual", held_pose, self.held)
        self._servo_target[:, self._arm] = arm_target
        self._servo_target[:, self._grip] = grip_target
        self._servo_velocity[:, self._arm] = velocity
        self._servo_force[:, self._arm] = force * PYBULLET_FORCE_SCALE
        sim.set_servo(self._servo_target, self._servo_velocity, self._servo_force)
        sim.step()
        # PyBullet pins a held object where it was put; here it has fallen for one step
        sim.set_object_poses("actual", held_pose, self.held)
        self.episode_length_buf = self.episode_length_buf + 1

    def step(self, actions: torch.Tensor):
        self._simulate(actions)
        seen = self._observation()
        metric = seen["metric"]
        at = seen["gripper_to_object"] < self._gripper_at
        holding = (metric <= 0.15) & (seen["gripper_to_object"] <= HOLDING_DISTANCE)
        allowed = at & (holding | ~self._needs_hold[self.reward.owner]) & self._predicates_allow(self.reward.owner)
        rewards, finished = self.reward.compute(seen["points"], metric, seen["rotation"], allowed)
        if self.goal_test is not None:
            success = seen["object_to_goal"] <= self.goal_test["position"]
            if self._rotation_matters:
                success = success & (torch.rad2deg(2.0 * seen["rotation"]) <= self.goal_test["orientation_deg"])
        else:
            success = finished
        if self.handcrafted is not None:
            rewards = self.handcrafted.compute(seen["gripper_to_object"], seen["object_to_goal"], metric, self.held,
                                               seen["rotation"], goal_reached=success)
        self._max_owner = torch.maximum(self._max_owner, self.reward.owner)
        time_outs = (self.episode_length_buf >= self.max_episode_length) & ~success
        dones = success | time_outs
        subgoals = torch.where(success, torch.full_like(self._max_owner, len(self.network_names)), self._max_owner)
        observation = seen["vector"]
        extras = {"time_outs": time_outs,
                  "final_obs": {"policy": observation, "owner": self.reward.owner.clone()},
                  "episode": {"success": success.float(), "subgoals": subgoals.float(),
                              "position_error": seen["object_to_goal"].clone(),
                              "rotation_error_deg": torch.rad2deg(2.0 * seen["rotation"])}}
        if bool(dones.any()):
            observation = self._reset_worlds(dones)
        self._obs = {"policy": observation, "owner": self.reward.owner.clone()}
        return self._obs, rewards, dones, extras

    def seed(self, seed: int) -> None:
        self._training_generator.manual_seed(int(seed))
