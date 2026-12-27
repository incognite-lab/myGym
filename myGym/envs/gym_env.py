import copy
from typing import List, Any

from myGym.envs import robot, env_object
from myGym.envs.robot import parse_range
from myGym.envs import task as t
from myGym.envs import distractor as d
from myGym.envs.base_env import CameraEnv
from collections import ChainMap

from myGym.envs.env_object import EnvObject
from myGym.envs.rewards import *
from myGym.envs.predicates import InitPredicateResolver
import numpy as np
from itertools import chain
import random

from myGym.utils.helpers import get_workspace_dict, get_robot_dict
import importlib.resources as pkg_resources
from myGym.envs.human import Human
import myGym.utils.colors as cs
from myGym.envs.vision_module import get_module_type
from myGym.envs.natural_language import NaturalLanguage
import torch as th
from stable_baselines3.common.utils import obs_as_tensor

from stable_baselines3.common.vec_env.base_vec_env import VecEnv

currentdir = os.path.join(pkg_resources.files("myGym"), "envs")

# used to exclude these colors for other objects, in the order of goal, init, done, else
COLORS_RESERVED_FOR_HIGHLIGHTING = ["dark green", "green", "blue", "gray"]


class GymEnv(CameraEnv):
    """
    Environment class for particular environment based on myGym basic environment classes

    Parameters:
        :param task_objects: (list of strings) Objects that are relevant for performing the task
        :param observation: (dict) Template dictionary of what should be part of the network observation
        :param workspace: (string) Workspace in gym, where training takes place (collabtable, maze, drawer, ...)
        :param dimension_velocity: (float) Maximum allowed velocity for robot movements in individual x,y,z axis
        :param used_objects: (list of strings) Names of extra objects (not task objects) that can appear in the scene
        :param action_repeat: (int) Amount of steps the robot takes between the simulation steps (updates)
        :param color_dict: (dict) Dictionary of specified colors for chosen objects, Key: object name, Value: RGB color
        :param robot: (string) Type of robot to train in the environment (kuka, panda, ur3, ...)
        :param robot_action: (string) Mechanism of robot control (absolute, step, joints)
        :param robot_init_joint_poses: (list) Configuration in which robot will be initialized in the environment. Specified either in joint space as list of joint poses or in the end-effector space as [x,y,z] coordinates.
        :param task_type: (string) Type of learned task (reach, push, ...)
        :param num_subgoals: (int) Number of subgoals in task
        :param distractors: (dict) Objects distracting from performed task
        :param reward_type: (string) Type of reward signal source (gt, 3dvs, 2dvu)
        :param reward: (string) Defines how to compute the reward
        :param distance_type: (string) Way of calculating distances (euclidean, manhattan)
        :param active_cameras: (int) The number of camera used to render and record images
        :param dataset: (bool) Whether this envzironment serves for image dataset generation
        :param obs_space: (string) Type of observation data. Specify "dict" for usage of HER training algorithm.
        :param visualize: (bool) Whether to show helping visualization during training and testing of environment
        :param visgym: (bool) Whether to visualize whole gym building and other tasks (final visualization)
        :param logdir: (string) Directory for logging
        :param vae_path: (string) Path to a trained VAE in 2dvu reward type
        :param yolact_path: (string) Path to a trained Yolact in 3dvu reward type
        :param yolact_config: (string) Path to saved Yolact config obj or name of an existing one in the data/Config script or None for autodetection
        :param natural_language: (bool) Whether the natural language mode should be turned on
        :param training: (bool) Whether a training or a testing is taking place
    """
    @property
    def unwrapped(self):
        return self

    def __init__(self,
                 task_objects,
                 observation,
                 framework="ray",
                 workspace="table",
                 dimension_velocity=0.05,
                 used_objects=None,
                 predicates=None,
                 action_repeat=1,
                 color_dict={},
                 robot='kuka',
                 robot_action="step",
                 max_velocity = 1,
                 max_force = 30,
                 robot_init_joint_poses=[],
                 task_type='reach',
                 num_networks=1,
                 network_switcher="gt",
                 distractors=None,
                 reward='distance',
                 distance_type='euclidean',
                 active_cameras=None,
                 dataset=False,
                 obs_space=None,
                 visualize=0,
                 visgym=1,
                 logdir=None,
                 vae_path=None,
                 yolact_path=None,
                 yolact_config=None,
                 natural_language=False,
                 training=True,
                 top_grasp = False,
                 protorewards="protorewards.json",
                 goal_test=None,
                 reward_mode="protorewards",
                 handcrafted_settings=None,
                 gripper_at_distance=None,
                 **kwargs
                 ):

        self.workspace              = workspace
        self.obs_type = observation
        self.robot_type             = robot
        # Get robot_fixed from r_dict - use .get() for safety
        robot_dict = get_robot_dict()
        if robot not in robot_dict:
            raise ValueError(f"Unknown robot type: {robot}. Available robots: {list(robot_dict.keys())}")
        self.robot_fixed            = robot_dict[robot].get('fixed', True)
        self.num_networks           = num_networks
        self.network_switcher       = network_switcher
        self.robot_init_joint_poses = robot_init_joint_poses
        self.robot_action           = robot_action
        self.max_velocity           = parse_range(max_velocity, default_min=0.0)
        self.max_force              = parse_range(max_force, default_min=0.0)
        self.action_repeat          = action_repeat
        self.dimension_velocity     = dimension_velocity
        self.active_cameras         = active_cameras
        self.used_objects           = used_objects
        self.predicates_dict        = predicates if predicates is not None else []
        self.action_repeat          = action_repeat
        self.color_dict             = color_dict
        self.task_type              = task_type
        self.task_objects_dict     = task_objects
        self.framework = framework
        self.task_objects = []
        self.env_objects = []
        self.vae_path = vae_path
        self.yolact_path = yolact_path
        self.yolact_config = yolact_config
        self.has_distractor         = distractors["list"] != None
        self.distractors            = distractors
        self.distance_type          = distance_type
        self.objects_area_borders = None
        self.unwrapped.reward = reward
        self.dist = d.DistractorModule(distractors["moveable"], distractors["movement_endpoints"],
                                       distractors["constant_speed"], distractors["movement_dims"], env=self)
        self.dataset   = dataset
        self.obs_space = obs_space
        self.visualize = visualize
        self.visgym    = visgym
        self.logdir    = logdir
        self.top_grasp = top_grasp
        self.protorewards = protorewards
        # goal_test: None, or {"position": metres, "orientation_deg": degrees} to decide success by
        # one test on the object and goal poses instead of inside the reward (see TaskModule.goal_test_passed).
        self.goal_test = self._parse_goal_test(goal_test)
        # gripper_at_distance: None, or the distance in metres within which the predicate GripperAt
        # holds in this environment. The predicate's own distance (predicates.CLOSE, 2 cm from the
        # centre of the object) is far smaller than the 10 cm within which a closed gripper takes
        # the object (Robot.magnetize_object), and it decides when a chain goes on from Approach.
        if gripper_at_distance is not None and not float(gripper_at_distance) > 0:
            raise ValueError(f"gripper_at_distance must be a distance in metres above 0, got: {gripper_at_distance}")
        self.gripper_at_distance = None if gripper_at_distance is None else float(gripper_at_distance)
        # reward_mode: "protorewards" (the staged protoreward of the Rewarder) or "handcrafted"
        # (one reward written by hand for the whole task, see rewards.HandcraftedReward).
        if reward_mode not in ("protorewards", "handcrafted"):
            raise ValueError(f"Unknown reward_mode: {reward_mode}. Use 'protorewards' or 'handcrafted'.")
        self.reward_mode = reward_mode
        self.handcrafted_settings = handcrafted_settings
        self.handcrafted_reward = None
        self.workspace_dict = get_workspace_dict()
        if not hasattr(self, "task"):
          self.task = None

        self.reach_gesture = False
        if self.task_type == "reach_gesture":
            if self.workspace != "collabtable":
                exc = f"Expected collabtable workspace when the reach_gesture task is passed, got {self.workspace} instead"
                raise Exception(exc)

            self.reach_gesture = True
            self.task_type = "reach"

        self.nl_mode = natural_language
        if self.nl_mode:
            self.nl = NaturalLanguage(self)
        self.nl_text_id = None
        self.training = training
        if self.nl_mode:
            if not isinstance(self.task_objects_dict, dict):
                exc = f"Expected task_objects to be of type {dict} instead of {type(self.task_objects_dict)}"
                raise Exception(exc)
            # # just some dummy settings so that _set_observation_space() doesn't throw exceptions at the beginning

        self.rng = np.random.default_rng(seed=0)
        self.task_objects_were_given_as_list = isinstance(self.task_objects_dict, list)
        self.n_subtasks = len(self.task_objects_dict) if self.task_objects_were_given_as_list else 1
        if self.reach_gesture and not self.nl_mode:
            raise Exception("Reach gesture task can't be started without natural language mode")

        super(GymEnv, self).__init__(active_cameras=active_cameras, **kwargs)


    def _init_task_and_reward(self):
        if self.unwrapped.reward == 'distractor':
            self.has_distractor = True
            self.distractor = ['bus'] if not self.distractors["list"] else self.distractors["list"]
        
        if not self.task_type:
            raise ValueError("self.task_type cannot be empty.")

        # Create task module
        self.task = t.TaskModule(task_type=self.task_type,
                                 observation=self.obs_type,
                                 vae_path=self.vae_path,
                                 yolact_path=self.yolact_path,
                                 yolact_config=self.yolact_config,
                                 distance_type=self.distance_type,
                                 number_tasks=len(self.task_objects_dict),
                                 env=self)
        
        # Get subgoals from task and update num_networks
        task_subgoals = self.task.get_subgoals_from_task_type()
        self.num_networks = len(task_subgoals)
        
        print(f"Task type: {self.task_type}, Subgoals: {task_subgoals}, Networks: {self.num_networks}")
        
        self.task.goal_test = self.goal_test

        # Always use Rewarder class which adapts to the task_subgoals
        self.unwrapped.reward = Rewarder(env=self, task=self.task, protorewards=self.protorewards)
        # With a hand-crafted reward the Rewarder keeps tracking the stage of the chain (the same
        # statistics for every method), but the reward returned by step() comes from HandcraftedReward.
        if self.reward_mode == "handcrafted":
            self.handcrafted_reward = HandcraftedReward(env=self, task=self.task, settings=self.handcrafted_settings)

    def set_task_chain(self, task_type, predicates=None, goal_test=None):
        """
        Switch this environment to another chain of ProtoActions (e.g. from "AGR" to "AGM") without
        building a new simulation. The robot, the objects, the observation and the action stay as
        they are; the chain's reward, its predicates and its goal test are replaced. Call reset()
        before the next step.

        Parameters:
            :param task_type: (string) The new chain, e.g. "AGMR"
            :param predicates: (list) Predicates of the new chain; the present ones are kept if None
            :param goal_test: (dict) Goal test of the new chain, or None to decide success inside the reward
        """
        if self.handcrafted_reward is not None:
            raise ValueError("An environment with a hand-crafted reward is written for one task and cannot change its chain.")
        self.task_type = task_type
        self.task.task_type = task_type
        if predicates is not None:
            self.predicates_dict = predicates
        self.goal_test = self._parse_goal_test(goal_test)
        self.task.goal_test = self.goal_test
        self.task.current_task = 0
        self.unwrapped.reward = Rewarder(env=self, task=self.task, protorewards=self.protorewards)
        self.num_networks = self.unwrapped.reward.num_networks
        # the held object follows the gripper's orientation only in chains that turn it (see Robot)
        self.robot.orientation_in_rew = 'R' in task_type
        self.robot.release_all_objects()

    @staticmethod
    def _parse_goal_test(goal_test):
        """Check the goal_test setting and fill in its numbers as floats."""
        if not goal_test:
            return None
        unknown = set(goal_test) - {"position", "orientation_deg"}
        if unknown or "position" not in goal_test:
            raise ValueError('goal_test must look like {"position": 0.05, "orientation_deg": 12}, got: ' + str(goal_test))
        return {"position": float(goal_test["position"]),
                "orientation_deg": float(goal_test.get("orientation_deg", 180.0))}

    def get_wrapper_attr(self, name: str) -> Any:
        return getattr(self.unwrapped, name)


    def _setup_scene(self):
        """
        Set-up environment scene. Load static objects, apply textures. Load robot.
        """
        self._add_scene_object_uid(self._load_static_scene_urdf(path="rooms/plane.urdf", name="floor"), "floor")
        if self.visgym:
            self._add_scene_object_uid(self._load_urdf(path="rooms/room.urdf"), "gym")
            [self._add_scene_object_uid(self._load_urdf(path="rooms/visual/" + self.workspace_dict[w]['urdf']), w)
             for w in self.workspace_dict if w != self.workspace]
        self._add_scene_object_uid(
            self._load_static_scene_urdf(path="rooms/collision/" + self.workspace_dict[self.workspace]['urdf'], name=self.workspace), self.workspace)
        ws_texture = self.workspace_dict[self.workspace]['texture'] if get_module_type(
            self.obs_type) != "vae" else "grey.png"
        if ws_texture: self._change_texture(self.workspace, self._load_texture(ws_texture))
        self._change_texture("floor", self._load_texture("parquet1.jpg"))
        self.objects_area_borders = self.workspace_dict[self.workspace]['borders']
        endeff_orn = [0, 0, 0] if self.top_grasp else None
        kwargs = {"position": self.workspace_dict[self.workspace]['robot']['position'],
                  "orientation": self.workspace_dict[self.workspace]['robot']['orientation'],
                  "init_joint_poses": self.robot_init_joint_poses, "fixed_end_effector_orn": endeff_orn,
                  "max_velocity": self.max_velocity, "max_force": self.max_force, "dimension_velocity": self.dimension_velocity,
                  "pybullet_client": self.p, "reward_type": self.unwrapped.reward, "use_fixed_base": self.robot_fixed}
        self.robot = robot.Robot(self.robot_type, robot_action=self.robot_action, task_type=self.task_type, **kwargs)
        # if "tiago" in self.robot_type:
        #     #TODO: set a proper init state value for tiago joints, so that IK works well
        #     self.p.resetJointState(self.robot.robot_uid, self.robot.motor_indices[2], 1.7)
        if self.workspace == 'collabtable': self.human = Human(model_name='human', pybullet_client=self.p)


    def _load_urdf(self, path, fixedbase=True, maxcoords=True):
        transform = self.workspace_dict[self.workspace]['transform']
        return self.p.loadURDF(os.path.join(pkg_resources.files("myGym"), os.path.join("envs", path)),
                               transform['position'],  self.p.getQuaternionFromEuler(transform['orientation']),
                               useFixedBase=fixedbase,
                               useMaximalCoordinates=maxcoords)
    
    def _load_static_scene_urdf(self, path, name, fixedbase=True):
        transform = self.workspace_dict[self.workspace]['transform']
        object = env_object.EnvObject(os.path.join(pkg_resources.files("myGym"), os.path.join("envs", path)), position = transform['position'], orientation = self.p.getQuaternionFromEuler(transform['orientation']), pybullet_client=self.p, fixed=fixedbase)
        self.static_scene_objects[name] = object
        #print(f"Loaded static scene object '{name}' from: {path}")
        #print(f"Object position: {transform['position']}")
        #print(f"Object orientation: {transform['orientation']}")
        return object.uid
    

    def _change_texture(self, name, texture_id):
        self.p.changeVisualShape(self.get_scene_object_uid_by_name(name), -1,
                                 rgbaColor=[1, 1, 1, 1], textureUniqueId=texture_id)


    def _load_texture(self, name):
        return self.p.loadTexture(os.path.join(pkg_resources.files("myGym"), "./envs/textures/{}".format(name)))


    def _set_observation_space(self):
        """
        Set observation space type, dimensions and range
        """
        from gymnasium import spaces

        self._init_task_and_reward()
        if self.obs_space == "dict":
            goaldim = int(self.task.obsdim / 2) if self.task.obsdim % 2 == 0 else int(self.task.obsdim / 3)
            self.observation_space = spaces.Dict(
                {"observation": spaces.Box(-10.0, high=10., shape=(self.task.obsdim,),dtype = np.float64),
                 "achieved_goal": spaces.Box(low=-10., high=10., shape=(goaldim,)),
                 "desired_goal": spaces.Box(low=-10., high=10., shape=(goaldim,))})
        else:
            observationDim = self.task.obsdim
            observation_high = np.array([100] * observationDim, dtype = np.float64)
            self.observation_space = spaces.Box(-observation_high,
                                                observation_high, dtype = np.float64)


    def _set_action_space(self):
        """
        Set action space dimensions and range
        """
        from gymnasium import spaces
        #action_dim = self.robot.get_action_dimension()
        if "step" in self.robot_action:
            self.action_low = np.array([-1] * 3)
            self.action_high = np.array([1] * 3)


        elif "absolute" in self.robot_action:
            if any(isinstance(i, list) for i in self.objects_area_borders):
                borders_max = np.max(self.objects_area_borders, 0)
                borders_min = np.min(self.objects_area_borders, 0)
                self.action_low = np.array(borders_min[0:7:2])
                self.action_high = np.array(borders_max[1:7:2])
            else:
                self.action_low = np.array(self.objects_area_borders[0:7:2],dtype = np.float64)
                self.action_high = np.array(self.objects_area_borders[1:7:2], dtype = np.float64)


        elif "joints" in self.robot_action:
            pos_low = np.array(self.robot.joints_limits[0], dtype=np.float64)
            pos_high = np.array(self.robot.joints_limits[1], dtype=np.float64)

            vel_range = self.max_velocity if (isinstance(self.max_velocity, (list, tuple, np.ndarray)) and len(self.max_velocity) >= 2) else [0.0, self.max_velocity if self.max_velocity is not None else 1.0]
            vel_low = np.array([vel_range[0]] * self.robot.joints_num, dtype=np.float64)
            vel_high = np.array([vel_range[1]] * self.robot.joints_num, dtype=np.float64)

            force_range = self.max_force if (isinstance(self.max_force, (list, tuple, np.ndarray)) and len(self.max_force) >= 2) else [0.0, self.max_force if self.max_force is not None else 100.0]
            force_low = np.array([force_range[0]] * self.robot.joints_num, dtype=np.float64)
            force_high = np.array([force_range[1]] * self.robot.joints_num, dtype=np.float64)

            self.action_low = np.concatenate([pos_low, vel_low, force_low])
            self.action_high = np.concatenate([pos_high, vel_high, force_high])

        if "gripper" in self.robot_action:
            self.action_low = np.append(self.action_low, np.array(self.robot.gjoints_limits[0]))
            self.action_high = np.append(self.action_high, np.array(self.robot.gjoints_limits[1]))
            # self.action_low = np.append(self.action_low, np.array(0))
            # self.action_high = np.append(self.action_high, np.array(1))

        self.action_space = spaces.Box(self.action_low, self.action_high, dtype = np.float64)

    def _rescale_action(self, action):
        """
        Rescale action returned by trained model to fit environment action space

        Parameters:
            :param action: (list) Action data returned by trained model
        Returns:
            :return rescaled_action: (list) Rescaled action to environment action space
        """
        return [(sub + 1) * (h - l) / 2 + l for sub, l, h in zip(action, self.action_low, self.action_high)]

    def reset(self, random_pos=True, hard=False, random_robot=False, only_subtask=False, seed = None, options = None):
        """
        Environment reset called at the beginning of an episode. Reset state of objects, robot, task and reward.

        Parameters:
            :param random_pos: (bool) Whether to initiate objects to random locations in the scene
            :param hard: (bool) Whether to do hard reset (resets whole pybullet scene)
            :param random_robot: (bool) Whether to initiate robot in random pose
            :param only_subtask: (bool) if True, the robot's position is not reset and the next subtask is started
        Returns:
            :return self._observation: (list) Observation data of the environment
        """
        #super().reset(seed=seed)
        if not only_subtask:
            self.robot.reset(random_robot=random_robot)
            super().reset(hard=hard)

            if not self.nl_mode:
                success = False

                for _ in range(100):
                    placed_objects = self._randomly_place_objects(
                        object_dict=self._build_placement_request(),
                        predicates=self._get_current_predicates(),
                    )

                    for _ in range(100):
                        # waiting for physics to settle down before robot starts
                        self.p.stepSimulation()

                    init_ok = InitPredicateResolver().check(
                        placed_objects=placed_objects,
                        env=self,
                        predicates=self._get_current_predicates(),
                        grip_type=self._get_init_grip_type(),
                    )

                    if init_ok:
                        success = True
                        self.task_objects = {
                            "actual_state": placed_objects["actual_state"],
                            "goal_state": placed_objects["goal_state"],
                            "distractor": placed_objects["distractor"],
                        }
                        self.env_objects = placed_objects
                        break

                    predicates = self._get_current_predicates()
                    resolver = InitPredicateResolver()
                    objects_by_name = resolver._build_object_lookup(self, placed_objects)
                    print(
                        f"[reset] placement rejected for robot={self.robot.name}, "
                        f"task={self.task_type}; retrying..."
                    )
                    for key in ("actual_state", "goal_state"):
                        obj = placed_objects.get(key)
                        if hasattr(obj, "get_position"):
                            print(f"  {key}: {obj.name} at {obj.get_position()}")
                    for predicate in resolver._parse_predicates(predicates.get("init", []) if predicates else []):
                        try:
                            result = resolver._check_predicate(predicate, objects_by_name, self._get_init_grip_type())
                        except Exception as exc:
                            result = f"ERROR: {exc}"
                        print(
                            f"  init {predicate.predicate}({', '.join(predicate.args)}) -> {result}"
                        )

                    self._remove_placed_objects(placed_objects)

                if not success:
                    raise RuntimeError("Object initialization error")

            else:
                init_objects = []
                if not self.reach_gesture:
                    init_objects = self._randomly_place_objects({"obj_list": self.task_objects_dict["init"]})
                    for i, c in enumerate(cs.draw_random_rgba(size=len(init_objects), excluding=COLORS_RESERVED_FOR_HIGHLIGHTING)):
                        init_objects[i].set_color(c)
                goal_objects = self._randomly_place_objects({"obj_list": self.task_objects_dict["goal"]})
                for i, c in enumerate(cs.draw_random_rgba(size=len(goal_objects), transparent=self.task_type != "reach", excluding=COLORS_RESERVED_FOR_HIGHLIGHTING)):
                    goal_objects[i].set_color(c)

                if self.training or (not self.training and self.reach_gesture) and self.nl_mode:
                    # setting the objects and generating a description based on them
                    self.nl.get_venv().set_objects(init_goal_objects=(init_objects, goal_objects))
                    self.nl.generate_subtask_with_random_description()

                    # resetting the objects to remove the knowledge about whether an object is an init or a goal
                    self.nl.get_venv().set_objects(all_objects=init_objects + goal_objects)
                    self.task_type, self.unwrapped.reward, self.num_networks, init, goal = self.nl.extract_subtask_info_from_description(self.nl.get_previously_generated_subtask_description())
                else:
                    success = False
                    i = 0

                    while (not success):
                        try:
                            if i > 0:
                                print("Unknown task description format. Actual format is very strict. "
                                      "All articles must be included. Examples of valid subtask descriptions in general:")
                                print("\"reach the cyan cube\"")
                                print("\"reach the transparent pink cube left to the gray cube\"")
                                print("\"pick the orange cube and place it to the same position as the pink cube\"")
                                print("Pay attention to the fact that colors, task and objects in your case can be different!")
                                print("To leave the program use Ctrl + Z!")
                            if self.nl:
                                self.nl.set_current_subtask_description(input("Enter a subtask description in the natural language based on what you see:"))
                                # resetting the objects to remove the knowledge about whether an object is an init or a goal
                                self.nl.get_venv().set_objects(all_objects=init_objects + goal_objects)
                                self.task_type, self.unwrapped.reward, self.num_networks, init, goal = self.nl.extract_subtask_info_from_description(self.nl.get_previously_generated_subtask_description())
                            success = True
                            break
                        except:
                            pass
                        i += 1

                self.task_objects = {
                    "actual_state": init if init is not None else self.robot,
                    "goal_state": goal,
                    "distractor": [],
                }

                other_objects = [o for o in init_objects + goal_objects if o != init and o != goal]
                self.env_objects = {"env_objects": other_objects + self._randomly_place_objects(self.used_objects)}

                # will set the task and the reward
                self._set_observation_space()
        if only_subtask:
            if self.task.current_task < (len(self.task_objects_dict)) and not self.nl_mode:
                self.shift_next_subtask()
                print(f"Switched to subtask {self.task.current_task+1} with init {self.task_objects['actual_state'].name} and goal {self.task_objects['goal_state'].name}")
        if self.has_distractor:
            distrs = []
            if self.distractors["list"]:
                for distractor in self.distractors["list"]:
                    distrs.append(
                        self.dist.place_distractor(distractor, self.p, self.task_objects["goal_state"].get_position()))
            if self.task_objects["distractor"]:
                self.task_objects["distractor"].extend(distrs)
            else:
                self.task_objects["distractor"] = distrs

        self.env_objects = {**self.task_objects, **self.env_objects}
        self.task.reset_task()
        self.p.stepSimulation()
        self._observation = self.get_observation()
        self.unwrapped.reward.reset(observation=self._observation)
        if self.handcrafted_reward is not None:
            self.handcrafted_reward.reset(observation=self._observation)
        info = {'d': 1, 'f': int(self.episode_failed),
                'o': self._observation}
        if self.gui_on and self.nl_mode:
            if self.reach_gesture:
                self.nl.set_current_subtask_description("reach there")
            self.nl_text_id = self.p.addUserDebugText(self.nl.get_previously_generated_subtask_description(), [2, 0, 1], textSize=1)
            if only_subtask and self.nl_text_id is not None:
                self.p.removeUserDebugItem(self.nl_text_id)
        return self.flatten_obs(self._observation.copy()), info

    def shift_next_subtask(self):
        # put current init and goal back in env_objects
        if "distractor" not in self.env_objects:
            self.env_objects["distractor"] = []
        self.env_objects["distractor"].extend([self.env_objects["actual_state"], self.env_objects["goal_state"]])
        # set the next subtask objects as the actual and goal state and remove them from env_objects
        self.env_objects["actual_state"] = self.env_objects["distractor"][0]
        self.env_objects["goal_state"] = self.env_objects["distractor"][1]
        del self.env_objects["distractor"][:2]
        self.task_objects["distractor"] = self.env_objects["distractor"].copy()
        # copy the state to task_objects and change colors
        self.task_objects["actual_state"] = self.env_objects["actual_state"]
        self.task_objects["goal_state"] = self.env_objects["goal_state"]
        self.highlight_active_object(self.env_objects["actual_state"], "init")
        self.highlight_active_object(self.env_objects["goal_state"], "goal")
        for o in self.env_objects["distractor"][-2:]:
            self.highlight_active_object(o, "done")

    def flatten_obs(self, obs):
        """ Returns the input obs dict as flattened list """
        if len(obs["additional_obs"].keys()) != 0 and not self.dataset:
            obs["additional_obs"] = [p for sublist in list(obs["additional_obs"].values()) for p in sublist]
        if not self.dataset:
            obs = np.asarray([p for sublist in list(obs.values()) for p in sublist])
        return obs

    def _set_cameras(self):
        """
        Add cameras to the environment
        """
        camera_args = self.workspace_dict[self.workspace]['camera']
        for cam_idx in range(len(camera_args['position'])):
            self.add_camera(position=camera_args['position'][cam_idx], target_position=camera_args['target'][cam_idx],
                            distance=0.001, is_absolute_position=True)

    def get_observation(self):
        """
        Get observation data from the environment

        Returns:
            :return observation: (array) Represented position of task relevant objects
        """
        self.observation["task_objects"] = self.task.get_observation()
        if self.dataset:
            self.observation["camera_data"] = self.render(mode="rgb_array")
            self.observation["objects"] = self.env_objects
            self.observation["additional_obs"] = {}
            return self.observation
        return self.observation["task_objects"]

    def step(self, action):
        """
        Environment step in simulation

        Parameters:
            :param action: (list) Action data to send to robot to perform movement in this step
        Returns:
            :return self._observation: (list) Observation data from the environment after this step
            :return reward: (float) Reward value assigned to this step
            :return done: (bool) Whether this stop is episode's final
            :return info: (dict) Additional information about step
        """
        self._apply_action_robot(action)
        self._observation = self.get_observation()

        reward = self.unwrapped.reward.compute(observation=self._observation,)
        if self.goal_test:
            # One goal test for every reward and algorithm; it is looked at before the step limit,
            # so reaching the goal on the last allowed step still counts.
            goal_reached = self.task.goal_test_passed(self._observation)
            if self.handcrafted_reward is not None:
                reward = self.handcrafted_reward.compute(self._observation, goal_reached=goal_reached)
            if goal_reached:
                self.task.end_episode_success()
        elif self.handcrafted_reward is not None:
            reward = self.handcrafted_reward.compute(self._observation, goal_reached=False)
        self.episode_reward += reward
        
        #if self.unwrapped.reward.owner == self.unwrapped.reward.num_networks - 1:
        #    self.task.check_goal()
            
        #if self.unwrapped.reward.last_result['task_solved'] and self.unwrapped.reward.last_result['gripper_solved']:
        #    self.reset(only_subtask=True)
        if not (self.goal_test and self.episode_terminated):
            self.task.check_episode_steps()
        terminated = self.episode_terminated
        truncated = self.episode_truncated
        info = {'d': 1, 'f': int(self.episode_failed),
                    'o': self._observation}

        if terminated or truncated:
            self.successful_finish(info)

        if self.task.subtask_over:
            self.reset(only_subtask=True)
            print("Subtask finished, shifting to the next one!")

        return self.flatten_obs(self._observation.copy()), reward, terminated, truncated, info

    def compute_reward(self, achieved_goal, desired_goal, info):
        # @TODO: Reward computation for HER, argument for .compute()
        reward = self.unwrapped.reward.compute(np.append(achieved_goal, desired_goal))
        return reward

    def successful_finish(self, info):
        """
        End the episode and print summary
        Parameters:
            :param info: (dict) logged information about training
        """
        self.episode_final_reward.append(self.episode_reward)
        self.episode_number += 1
        self._print_episode_summary(info)

    def _apply_action_robot(self, action):
        """
        Apply desired action to robot in simulation

        Parameters:
            :param action: (list) Action data returned by trained model
        """
        #use_magnet = self.unwrapped.reward.get_magnetization_status()
        if self.top_grasp:
            self.robot.use_fixed_end_effector_orn = (self.unwrapped.reward.reward_name in ["approach"])
        for i in range(self.action_repeat):
            objects = self.env_objects
            self.robot.apply_action(action, env_objects=objects)
            if hasattr(self, "human"):
                self.human.point_finger_at(position=self.task_objects["goal_state"].get_position())
            self.p.stepSimulation()
        self.episode_steps += 1
        
    def choose_goal_object_by_human_with_keys(self, objects: List[EnvObject]) -> EnvObject:
        self.text_id = self.p.addUserDebugText("Point the human's finger via arrow keys at the goal object and press enter", [1, 0, 0.5], textSize=1)
        move_factor = 10  # times 1 cm

        while True:
            key_press = self.p.getKeyboardEvents()
            key_pressed = False

            if self.p.B3G_LEFT_ARROW in key_press.keys() and key_press[self.p.B3G_LEFT_ARROW] == 3:
                self.human.point_finger_at(move_factor * np.array([0.01, 0, 0]), relative=True)
                key_pressed = True
            if self.p.B3G_RIGHT_ARROW in key_press.keys() and key_press[self.p.B3G_RIGHT_ARROW] == 3:
                self.human.point_finger_at(move_factor * np.array([-0.01, 0, 0]), relative=True)
                key_pressed = True
            if self.p.B3G_DOWN_ARROW in key_press.keys() and key_press[self.p.B3G_DOWN_ARROW] == 3:
                self.human.point_finger_at(move_factor * np.array([0, 0, -0.01]), relative=True)
                key_pressed = True
            if self.p.B3G_UP_ARROW in key_press.keys() and key_press[self.p.B3G_UP_ARROW] == 3:
                self.human.point_finger_at(move_factor * np.array([0, 0, 0.01]), relative=True)
                key_pressed = True
            if self.p.B3G_RETURN in key_press.keys() and key_press[self.p.B3G_RETURN] == 3:
                self.p.removeUserDebugItem(self.text_id)
                return self.human.find_object_human_is_pointing_at(objects=objects)

            if key_pressed:
                self.p.stepSimulation()

    def draw_bounding_boxes(self):
        """
        Show bounding box of object in the scene in GUI
        """
        for object in self.env_objects:
            object.draw_bounding_box()

    def _remove_placed_objects(self, placed_objects):
        """
        Remove dynamic objects created during one failed initialization attempt.

        Static scene objects such as table, floor, room, and the robot are not removed.
        """
        if not placed_objects:
            return

        objects_to_remove = []

        # Task objects: actual_state, goal_state, distractor list.
        for key in ["actual_state", "goal_state"]:
            obj = placed_objects.get(key)
            if isinstance(obj, EnvObject):
                objects_to_remove.append(obj)

        for obj in placed_objects.get("distractor", []):
            if isinstance(obj, EnvObject):
                objects_to_remove.append(obj)

        # Ordinary env objects.
        for obj in placed_objects.get("env_objects", []):
            if isinstance(obj, EnvObject):
                objects_to_remove.append(obj)

        # Remove each PyBullet body once.
        removed_uids = set()

        for obj in objects_to_remove:
            if obj.uid in removed_uids:
                continue

            self.p.removeBody(obj.uid)
            removed_uids.add(obj.uid)

    def _get_current_predicates(self) -> dict:
        """
        Return the predicates dict for the currently active task.

        Mirrors task_objects_dict[current_task] indexing: predicates are given as a
        list with one entry per task_objects subtask.
        """
        if not self.predicates_dict:
            return {}
        if isinstance(self.predicates_dict, list):
            return self.predicates_dict[self.task.current_task]
        return self.predicates_dict

    def _get_init_grip_type(self) -> str | None:
        """
        Return the grip_type of the first subgoal's protoreward params.

        Used to check Reachable(...) init predicates against the same
        directional envelope the reward will use once the episode starts
        (the Rewarder itself has not been reset yet at this point).
        """
        network_names = self.unwrapped.reward.network_names
        if not network_names:
            return None
        return self.unwrapped.reward.protoreward_params(network_names[0]).get("grip_type")

    def _build_placement_request(self):
        """
        Build one unified placement request for the non-natural-language initialization path.

        The request contains:
            - active init object
            - active goal object
            - inactive future subtask objects
            - ordinary used objects

        The returned request is passed to _randomly_place_objects(...) exactly once.
        """
        if self.task_objects_were_given_as_list:
            task_objects_dict = copy.deepcopy(self.task_objects_dict)
            current_task = task_objects_dict[self.task.current_task]

            request = {
                "init": copy.deepcopy(current_task["init"]),
                "goal": copy.deepcopy(current_task["goal"]),
                "inactive_task_objects": [],
                "used_objects": copy.deepcopy(current_task.get("used_objects", [])),
            }

            for task_idx, subtask in enumerate(task_objects_dict):
                if task_idx == self.task.current_task:
                    continue

                request["inactive_task_objects"].append(copy.deepcopy(subtask["init"]))
                request["inactive_task_objects"].append(copy.deepcopy(subtask["goal"]))

                request["used_objects"].extend(
                    copy.deepcopy(subtask.get("used_objects", []))
                )

            # Backward-compatible support for the old top-level used_objects.
            # In the new config, this should usually be empty.
            request["used_objects"].extend(
                self._sample_object_infos(self.used_objects)
            )

            return self._pick_object_models(request)

        if not self.reach_gesture:
            init = self.rng.choice(self.task_objects_dict["init"])
            goal = self.rng.choice(self.task_objects_dict["goal"])
            objects = self.task_objects_dict["init"] + self.task_objects_dict["goal"]

            other_objects = [
                obj for obj in objects
                if obj != init and obj != goal
            ]

            return {
                "init": copy.deepcopy(init),
                "goal": copy.deepcopy(goal),
                "inactive_task_objects": [],
                "used_objects": copy.deepcopy(other_objects) + self._sample_object_infos(self.used_objects),
            }

        goal = self.rng.choice(self.task_objects_dict["goal"])

        other_objects = [
            obj for obj in self.task_objects_dict["goal"]
            if obj != goal
        ]

        return {
            "init": {"obj_name": "null"},
            "goal": copy.deepcopy(goal),
            "inactive_task_objects": [],
            "used_objects": copy.deepcopy(other_objects) + self._sample_object_infos(self.used_objects),
        }


    def _pick_object_models(self, request):
        """
        Give the init and the goal object one of their models for this episode.

        An object whose "urdf_name" is a list gets a different model from episode to episode, while
        predicates keep referring to it by its one "obj_name". The init and the goal object share
        one draw and take the model at the same place of their lists, so that a list of objects and
        a list of their targets stay paired (an apple goes with the apple target).
        """
        infos = [info for info in (request["init"], request["goal"])
                 if isinstance(info.get("urdf_name"), (list, tuple))]
        if infos:
            index = random.randrange(max(len(info["urdf_name"]) for info in infos))
            for info in infos:
                info["urdf_name"] = info["urdf_name"][index % len(info["urdf_name"])]
        return request

    def _sample_object_infos(self, object_data):
        """
        Return selected object configs from either the new list format or the old obj_list format.

        Supported inputs:
            [{"obj_name": "apple", ...}, ...]
            {"obj_list": [...], "num_range": [min, max]}
        """
        if not object_data:
            return []

        if isinstance(object_data, list):
            return copy.deepcopy(object_data)

        obj_list = object_data.get("obj_list", [])

        if not obj_list:
            return []

        if "num_range" in object_data:
            n_objects = random.randint(
                object_data["num_range"][0],
                object_data["num_range"][1],
            )

            return [
                copy.deepcopy(random.choice(obj_list))
                for _ in range(n_objects)
            ]

        return copy.deepcopy(obj_list)


    def _make_placement_record(
        self,
        obj_info,
        role,
        target,
        placement_id,
        state_name=None,
    ):
        """
        Prepare one object for placement.

        The placement record stores:
            - object config with resolved URDF
            - visualization role
            - where the created EnvObject should be saved later
        """
        if obj_info["obj_name"] == "null":
            return None

        prepared_info = copy.deepcopy(obj_info)
        if "urdf_name" in prepared_info:
            # A list of models for an object other than the init/goal pair (those are picked
            # together in _pick_object_models): take one of them.
            if isinstance(prepared_info["urdf_name"], (list, tuple)):
                prepared_info["urdf_name"] = random.choice(list(prepared_info["urdf_name"]))
            urdf = self._get_urdf_filename(prepared_info["urdf_name"])
        else:
            urdf = self._get_urdf_filename(prepared_info["obj_name"])

        if not urdf:
            return None

        prepared_info["urdf"] = urdf
        prepared_info["placement_id"] = placement_id

        return {
            "obj_info": prepared_info,
            "role": role,
            "target": target,
            "state_name": state_name,
        }


    def _build_placement_records(self, object_dict):
        """
        Convert the unified placement request into a flat list of placement records.

        This function only describes what should be placed.
        It does not compute sampling areas and it does not create PyBullet objects.
        """
        records = []

        def add_record(
            obj_info,
            role,
            target,
            prefix,
            index=0,
            state_name=None,
        ):
            record = self._make_placement_record(
                obj_info=obj_info,
                role=role,
                target=target,
                state_name=state_name,
                placement_id=f"{prefix}_{index}_{obj_info['obj_name']}",
            )

            if record is not None:
                records.append(record)

        add_record(
            obj_info=object_dict["init"],
            role="init",
            target="task_objects",
            state_name="actual_state",
            prefix="actual_state",
        )

        add_record(
            obj_info=object_dict["goal"],
            role="goal",
            target="task_objects",
            state_name="goal_state",
            prefix="goal_state",
        )

        for idx, obj_info in enumerate(
            self._sample_object_infos(object_dict.get("inactive_task_objects", []))
        ):
            add_record(
                obj_info=obj_info,
                role="other",
                target="task_distractor",
                prefix="inactive_task",
                index=idx,
            )

        for idx, obj_info in enumerate(
            self._sample_object_infos(object_dict.get("used_objects", []))
        ):
            add_record(
                obj_info=obj_info,
                role="other",
                target="env_objects",
                prefix="used_object",
                index=idx,
            )

        return records


    def _place_object(self, obj_info, sampling_area):
        """
        Create one EnvObject at a random position sampled from the given area.
        """
        fixed = True if obj_info["fixed"] == 1 else False

        pos = env_object.EnvObject.get_random_object_position(sampling_area)

        if obj_info["rand_rot"] != 1:
            orn = [0, 0, 0, 1]
        elif "rot_range_deg" in obj_info:
            # Random turn limited to +- the given degrees about x, y and z from the unturned pose,
            # for tasks in which the robot has to reach the orientation.
            orn = list(self.p.getQuaternionFromEuler(
                [np.radians(random.uniform(-limit, limit)) for limit in obj_info["rot_range_deg"]]))
        else:
            orn = env_object.EnvObject.get_random_object_orientation()

        object = env_object.EnvObject(
            obj_info["urdf"],
            obj_name = obj_info["obj_name"],
            position = pos,
            orientation = orn,
            pybullet_client=self.p,
            fixed=fixed,
        )

        if self.color_dict:
            object.set_color(self.color_of_object(object))

        return object
    

    def _place_records_in_predicate_order(self, records, predicates=None):
        """
        Place objects one by one in the order decided by InitPredicateResolver.

        InitPredicateResolver decides:
            - which object should be placed first
            - what sampling area each object should use

        GymEnv still creates the actual EnvObject instances.
        """
        resolver = InitPredicateResolver()
        table = self.static_scene_objects[self.workspace]
        grip_type = self._get_init_grip_type()

        ordered_records = resolver.get_placement_order(
            objects_to_place=records,
            predicates=predicates,
        )

        placed_lookup = {
            "table": table,
            "workspace": table,
        }

        placed = {
            "actual_state": None,
            "goal_state": None,
            "distractor": [],
            "env_objects": [],
        }

        for record in ordered_records:
            obj_info = record["obj_info"]

            if "sampling_area" in obj_info:
                area = obj_info["sampling_area"]

            else:
                area = resolver.get_area(
                    obj_info=obj_info,
                    table=table,
                    robot=self.robot,
                    predicates=predicates,
                    placed_objects=placed_lookup,
                    env=self,
                    grip_type=grip_type,
                )

            env_o = self._place_object(
                obj_info=obj_info,
                sampling_area=area,
            )

            self.highlight_active_object(env_o, record["role"])

            placed_lookup[obj_info["obj_name"]] = env_o

            if record["target"] == "task_objects":
                placed[record["state_name"]] = env_o

            elif record["target"] == "task_distractor":
                placed["distractor"].append(env_o)

            elif record["target"] == "env_objects":
                placed["env_objects"].append(env_o)

            else:
                raise ValueError(f"Unknown placement target: {record['target']}")

        return placed


    def _randomly_place_objects(self, object_dict, predicates=None):
        """
        Place dynamic objects into the scene.

        New unified mode:
            If object_dict contains "init", all objects are collected, sorted by
            InitPredicateResolver, and placed one by one.

        Backward-compatible mode:
            If object_dict does not contain "init", it is treated as an old object-list
            placement call and returns list[EnvObject].
        """
        if "init" not in object_dict:
            records = []

            for idx, obj_info in enumerate(self._sample_object_infos(object_dict)):
                record = self._make_placement_record(
                    obj_info=obj_info,
                    role="other",
                    target="env_objects",
                    placement_id=f"object_{idx}_{obj_info['obj_name']}",
                )

                if record is not None:
                    records.append(record)

            placed = self._place_records_in_predicate_order(
                records=records,
                predicates=predicates,
            )

            return placed["env_objects"]

        actual_state_is_robot = object_dict["init"]["obj_name"] == "null"

        records = self._build_placement_records(object_dict)

        placed = self._place_records_in_predicate_order(
            records=records,
            predicates=predicates,
        )

        if actual_state_is_robot:
            placed["actual_state"] = self.robot

        return placed

    def highlight_active_object(self, env_o, obj_role):
        if obj_role == "goal":
            env_o.set_color(cs.name_to_rgba("red"))
        elif obj_role == "init":
            env_o.set_color(cs.name_to_rgba("green"))
        elif obj_role == "done":
            env_o.set_color(cs.name_to_rgba("blue"))
        else:
            env_o.set_color(cs.name_to_rgba("gray"))

    def color_of_object(self, object):
        """
        Set object's color

        Parameters:
            :param object: (object) Object
        Returns:
            :return color: (list) RGB color
        """
        if object.name not in self.color_dict:
            return cs.draw_random_rgba()
        else:
            color_name = random.sample(self.color_dict[object.name], 1)[0]
            color = cs.name_to_rgba(color_name)
        return color

    def get_task_objects(self, with_none=False) -> List[EnvObject]:
        objects = [self.task_objects["actual_state"], self.task_objects["goal_state"]]
        if "distractor" in self.task_objects:
            objects += self.task_objects["distractor"]
        return [o for o in objects if isinstance(o, EnvObject)] if not with_none else [o if isinstance(o, EnvObject) else None for o in objects]

    def set_current_subtask_goal(self, goal) -> None:
        self.task_objects["actual_state"] = goal

    def network_control(self):
        return self.unwrapped.reward.current_network

    def get_actions(self, owner, observation):
        model = self.models_link[owner]
        with th.no_grad():
            obs = obs_as_tensor(observation, "cpu")
            obs = th.unsqueeze(obs, 0)
            action, value, log_prob = model.policy(obs)
        return action, value, log_prob

    def set_models(self, models):
        self.models_link = models



