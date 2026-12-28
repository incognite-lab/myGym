import numpy as np
import matplotlib.pyplot as plt
# from stable_baselines import results_plotter
import os
import math
from math import sqrt, fabs, exp, pi, asin
from myGym.utils.vector import Vector
import random
import time
import json
from pyquaternion import Quaternion  
from myGym.envs.predicates import GoalPredicateResolver, SubgoalPredicateResolver

class UniversalReward:
    """
    Universal reward calculator for task distance and gripper rewards.

    Computes reward based on actual and goal state (translation and rotation).
    Provides absolute, relative, and temporal reward components for both
    arm distance and gripper, along with progress tracking.

    Parameters:
        :param env: (object) Environment, where the training takes place
        :param task: (object) Task instance with calc_distance and calc_rot_quat methods
        :param window_size: (int) Size of the sliding window for temporal reward calculation
        :param solved_threshold: (float) Progress percentage threshold to consider task solved (0-100)
    """

    def __init__(self, env, task=None, window_size=10, solved_threshold=85.0):
        # Initialize only UniversalReward-specific attributes
        self.env = env
        self.task = task
        self.window_size = window_size
        self.solved_threshold = solved_threshold

    def reset(self):
        """Empty reset - Rewarder will handle all reset logic."""
        pass

    def _compute_absolute_reward(self, current, min_val, max_val):
        """
        Compute absolute reward rescaled to range [-1, 1].
        Returns: 1 for min distance, 0 for max distance, -1 when distance exceeds max by (max-min).
        Reward decreases linearly beyond max_val.
        """
        range_val = max_val - min_val
        if range_val <= 0:
            return 0.0
        normalized = (current - min_val) / range_val
        return 1.0 - normalized

    def _compute_relative_reward(self, prev_dist, current_dist):
        """
        Compute relative reward from difference between previous and current distance.
        Positive if distance decreases, negative if increases, zero if same.
        """
        return prev_dist - current_dist

    def _compute_temporal_reward(self, absolute_history, relative_history):
        """
        Compute temporal reward using sliding window mean of absolute and relative rewards.
        Returns negative reward when mean is negative, positive when positive.
        """
        window = self.window_size
        abs_window = absolute_history[-window:]
        rel_window = relative_history[-window:]
        if len(abs_window) == 0:
            return 0.0
        abs_mean = np.mean(abs_window)
        rel_mean = np.mean(rel_window)
        return (abs_mean + rel_mean) / 2.0

    def _compute_progress(self, current_dist, max_dist):
        """
        Compute progress percentage (0-100).
        Returns (progress, solved) where solved is True when progress >= solved_threshold.
        """
        if max_dist <= 0:
            return 100.0, True
        progress = max(0.0, min(100.0, (1.0 - current_dist / max_dist) * 100.0))
        #print(f"Current distance: {current_dist:.4f}, Max distance: {max_dist:.4f}, Progress: {progress:.1f}%")
        solved = progress >= self.solved_threshold
        return progress, solved

    def compute(self, observation=None):
        """Default compute method that calls calculate with default parameters."""
        raise NotImplementedError("Subclasses should override compute() method")

    def stage_tolerance(self, tolerance, rot, actual_state=None, goal_state=None):
        """
        The absolute tolerances of a protoreward that names a "tolerance": how near the goal the
        actual state has to be for the protoaction to count as done.

        The protoreward file gives them as {"position": metres, "orientation_deg": degrees}. When the
        task has its own goal test and the protoreward compares the object with the goal, the numbers
        of the goal test are used instead, so that the reward and the task agree on what "done" is.

        Parameters:
            :param tolerance: (dict) The "tolerance" entry of the protoreward
            :param rot: (bool) Whether the protoreward turns the object (then the orientation counts too)
            :param actual_state: (list) Path of the actual state in the observation
            :param goal_state: (list) Path of the goal state in the observation
        Returns:
            :return (position, rotation): (float, float or None) Metres, and half the angle in radians
                (the unit of TaskModule.calc_rot_quat) or None when the orientation does not count
        """
        goal_test = getattr(self.task, "goal_test", None)
        object_to_goal = (actual_state or ["actual_state"]) == ["actual_state"] and (goal_state or ["goal_state"]) == ["goal_state"]
        numbers = goal_test if goal_test and object_to_goal else tolerance
        position = float(numbers["position"])
        if not rot:
            return position, None
        degrees = numbers.get("orientation_deg", tolerance.get("orientation_deg"))
        return position, math.radians(float(degrees)) / 2.0

    def calculate(self, observation, rot=True, gripper="close", actual_state=None, goal_state=None,
                  armweight=1, gripperweight=1, absoluteweight=1, relativeweight=1, temporalweight=1,
                  grip_orient_reward=0, grip_type="any", tolerance=None, error_cost=0, goal_bonus=0):
        """
        Calculate universal reward for the current step.

        Parameters:
            :param observation: (dict) Observation dictionary from environment
            :param rot: (bool) If True, rotational error is included in all task rewards.
                If False, only translational error is calculated.
            :param gripper: (str) "open" or "close". If "open", gripper reward increases
                when gripper reaches maximal values, and progress/solved thresholds
                are based on maximal values. If "Close", maximal reward is for
                minimal values, and progress/solved thresholds are based on minimal values.
            :param actual_state: (list) Path to actual_state in observation dict (e.g., ["actual_state"] or ["additional_obs", "endeff_6D"])
            :param goal_state: (list) Path to goal_state in observation dict (e.g., ["goal_state"] or ["actual_state"])
            :param armweight: (float) Weight multiplier for all arm rewards (default: 1)
            :param gripperweight: (float) Weight multiplier for all gripper rewards (default: 1)
            :param absoluteweight: (float) Weight multiplier for all absolute rewards (default: 1)
            :param relativeweight: (float) Weight multiplier for all relative rewards (default: 1)
            :param temporalweight: (float) Weight multiplier for all temporal rewards (default: 1)
            :param grip_orient_reward: (float) Multiplier for optional gripper orientation reward.
                Orientation reward is computed only when this value is greater than 0.
            :param grip_type: (str) Target gripper orientation profile for orientation reward.
                Supported values: "top", "left", "right", "back", "front", "bottom", "any".
                If set to "any", orientation reward is skipped.
            :param tolerance: (dict) {"position": metres, "orientation_deg": degrees}, or None. With it
                the protoaction is done when the state is within these tolerances of the goal (both of
                them when rot is True) instead of at solved_threshold percent of the way, and the
                relative reward counts the distances in tolerances: one tolerance of position nearer
                is worth as much as one tolerance of orientation nearer. See stage_tolerance().
            :param error_cost: (float) With a tolerance: cost per step for every tolerance of position
                and of orientation the state is still away from the goal. The relative reward alone
                adds up to "error at the start minus error at the end" whatever happens in between,
                so that wandering around the goal costs nothing; this term makes every step away cost.
            :param goal_bonus: (float) With a tolerance: reward added once when the state comes within
                the tolerances.
        Returns:
            :return result: (dict) Dictionary containing:
                - arm_absolute_reward: Rescaled arm distance reward (0=max dist, 1=min dist)
                - arm_relative_reward: Difference-based arm reward
                - arm_temporal_reward: Sliding window temporal arm reward
                - arm_progress: Task progress percentage (0-100)
                - arm_solved: Boolean, True when arm progress >= 90%
                - gripper_absolute_reward: Rescaled gripper reward (0=max dist, 1=min dist)
                - gripper_relative_reward: Difference-based gripper reward
                - gripper_temporal_reward: Sliding window temporal gripper reward
                - gripper_progress: Gripper progress percentage (0-100)
                - gripper_solved: Boolean, True when gripper progress >= 90%
                - total_reward: Combined reward from all components
        """
        #if gripper not in ("Open", "Close"):
        #    raise ValueError(f"gripper must be 'Open' or 'Close', got '{gripper}'")

        # Get actual_state and goal_state from observation using provided paths
        if actual_state is None:
            actual_state = ["actual_state"]
        if goal_state is None:
            goal_state = ["goal_state"]
        
        # Navigate observation dict using the paths with error handling
        actual_state_value = observation
        for key in actual_state:
            if isinstance(actual_state_value, dict) and key in actual_state_value:
                actual_state_value = actual_state_value[key]
            else:
                raise KeyError(f"Key '{key}' not found in observation path {actual_state}. Available keys: {list(actual_state_value.keys()) if isinstance(actual_state_value, dict) else 'not a dict'}")
        
        goal_state_value = observation
        for key in goal_state:
            if isinstance(goal_state_value, dict) and key in goal_state_value:
                goal_state_value = goal_state_value[key]
            else:
                raise KeyError(f"Key '{key}' not found in observation path {goal_state}. Available keys: {list(goal_state_value.keys()) if isinstance(goal_state_value, dict) else 'not a dict'}")

        # -- Task distance (translation + rotation) --
        trans_dist = self.task.calc_distance(actual_state_value, goal_state_value)
        rot_dist = self.task.calc_rot_quat(actual_state_value, goal_state_value) if rot else 0.0
        
        # -- Absolute non-normalized distance --
        absolute_distance = trans_dist + rot_dist if rot else trans_dist

        # -- Gripper distance --
        status, grip_dist = self.env.robot.check_gripper_status(observation["additional_obs"]["gjoints_angles"])

        # -- Task absolute reward --
        arm_abs_trans = self._compute_absolute_reward(trans_dist, self.min_trans_dist, self.max_trans_dist)
        if rot:
            arm_abs_rot = self._compute_absolute_reward(rot_dist, self.min_rot_dist, self.max_rot_dist)
            arm_absolute_reward = (arm_abs_trans + arm_abs_rot) / 2.0
        else:
            arm_absolute_reward = arm_abs_trans

        # -- Task relative reward --
        rel_trans = self._compute_relative_reward(self.prev_trans_dist, trans_dist)
        if rot:
            rel_rot = self._compute_relative_reward(self.prev_rot_dist, rot_dist)
            arm_relative_reward = rel_trans + rel_rot
        else:
            arm_relative_reward = rel_trans

        # -- A protoreward with tolerances: distances counted in tolerances, cost of the error
        #    that is left, bonus for reaching the goal --
        limits = self.stage_tolerance(tolerance, rot, actual_state, goal_state) if tolerance else None
        within_tolerance, arm_error_cost, arm_goal_bonus = False, 0.0, 0.0
        if limits:
            position_tolerance, rotation_tolerance = limits
            error = trans_dist / position_tolerance
            arm_relative_reward = rel_trans / position_tolerance
            within_tolerance = trans_dist <= position_tolerance
            if rot:
                error += rot_dist / rotation_tolerance
                arm_relative_reward += rel_rot / rotation_tolerance
                within_tolerance = within_tolerance and rot_dist <= rotation_tolerance
            arm_error_cost = -error_cost * error
            if within_tolerance and goal_bonus and not getattr(self, "bonus_paid", False):
                arm_goal_bonus = float(goal_bonus)
                self.bonus_paid = True

        # Log for temporal
        self.absolute_reward_history.append(arm_absolute_reward)
        self.relative_reward_history.append(arm_relative_reward)

        # -- Task temporal reward --
        arm_temporal_reward = self._compute_temporal_reward(
            self.absolute_reward_history, self.relative_reward_history
        )

        # -- Task progress --
        trans_progress, _ = self._compute_progress(trans_dist, self.max_trans_dist)
        if rot:
            rot_progress, _ = self._compute_progress(rot_dist, self.max_rot_dist)
            arm_progress = (trans_progress + rot_progress) / 2.0
        else:
            arm_progress = trans_progress
        # done: within the tolerances when the protoreward names them, else by the share of the way
        arm_solved = within_tolerance if limits else arm_progress >= self.solved_threshold

        # -- Gripper rewards (direction depends on gripper mode) --
        # Compute base values using helper methods (Close behavior)
        gripper_absolute_reward = self._compute_absolute_reward(grip_dist, self.min_grip_dist, self.max_grip_dist)
        # Rescale from [0, 1] to [-1, 1]: new = old * 2 - 1
        gripper_absolute_reward = gripper_absolute_reward * 2.0 - 1.0
        gripper_relative_reward = self._compute_relative_reward(self.prev_grip_dist, grip_dist)
        gripper_progress, gripper_solved = self._compute_progress(grip_dist, self.max_grip_dist)

        if gripper == "open":
            # Invert rewards for opening behavior
            gripper_absolute_reward = -gripper_absolute_reward
            gripper_relative_reward = -gripper_relative_reward
            # Invert progress to measure openness instead of closeness
            gripper_progress = 100.0 - gripper_progress
            gripper_solved = gripper_progress >= self.solved_threshold

        # Log for temporal
        self.grip_absolute_reward_history.append(gripper_absolute_reward)
        self.grip_relative_reward_history.append(gripper_relative_reward)

        # -- Gripper temporal reward --
        gripper_temporal_reward = self._compute_temporal_reward(
            self.grip_absolute_reward_history, self.grip_relative_reward_history
        )


        gripper_orientation_reward = 0.0

        
        # Update previous distances for next step
        self.prev_trans_dist = trans_dist
        self.prev_rot_dist = rot_dist
        self.prev_grip_dist = grip_dist
        self.step += 1

        if grip_orient_reward > 0 and grip_type != "any":
            grip_eulers = {
                "top": [0.0, 0.0, 0.0],
                "left": [np.pi / 2, 0.0, 0.0],
                "right": [-np.pi / 2, 0.0, 0.0],
                "back": [0.0, -np.pi / 2, 0.0],
                "front": [0.0, np.pi / 2, 0.0],
                "bottom": [np.pi, 0.0, 0.0],
                "any": None,
            }

            if grip_type not in grip_eulers:
                raise ValueError(
                    f"Unknown grip_type: {grip_type}. Supported values: {list(grip_eulers.keys())}"
                )

            roll_default, pitch_default, yaw_default = grip_eulers[grip_type]

            # Euler (roll, pitch, yaw) to quaternion via PyQuaternion composition.
            q_roll = Quaternion(axis=[1.0, 0.0, 0.0], angle=roll_default)
            q_pitch = Quaternion(axis=[0.0, 1.0, 0.0], angle=pitch_default)
            q_yaw = Quaternion(axis=[0.0, 0.0, 1.0], angle=yaw_default)
            q_default = q_yaw * q_pitch * q_roll

            default_gripper_orientation = np.array([
                q_default.x,
                q_default.y,
                q_default.z,
                q_default.w,
            ])

            # Current gripper orientation
            current_gripper_orientation = np.asarray(self.env.robot.get_orientation(), dtype=float)

            # Normalize quaternions
            q1 = default_gripper_orientation / np.linalg.norm(default_gripper_orientation)
            q2 = current_gripper_orientation / np.linalg.norm(current_gripper_orientation)

            # Convert quaternions to Euler angles (roll, pitch, yaw)
            # Using PyQuaternion for conversion
            q_default = Quaternion(q1[3], q1[0], q1[1], q1[2])  # (w, x, y, z)
            q_current = Quaternion(q2[3], q2[0], q2[1], q2[2])

            yaw_default, pitch_default, roll_default = q_default.yaw_pitch_roll
            yaw_current, pitch_current, roll_current = q_current.yaw_pitch_roll

            # Compute absolute difference in roll only
            roll_diff = abs(roll_current - roll_default)

            # Normalize roll difference to [0, π] range (max possible is π radians)
            roll_diff = min(roll_diff, 2 * pi - roll_diff)  # Handle wrap-around

            # Reward: +1 (perfect alignment) to -1 (π radian error)
            gripper_orientation_reward = 1.0 - 2.0 * (roll_diff / pi)

        total_reward = (arm_absolute_reward * armweight * absoluteweight + 
                        arm_relative_reward * armweight * relativeweight + 
                        arm_temporal_reward * armweight * temporalweight +
                        (arm_error_cost + arm_goal_bonus) * armweight +
                        gripper_absolute_reward * gripperweight * absoluteweight + 
                        gripper_relative_reward * gripperweight * relativeweight + 
                        gripper_temporal_reward * gripperweight * temporalweight +
                        gripper_orientation_reward * gripperweight * grip_orient_reward)

        result = {
            "arm_absolute_reward": arm_absolute_reward,
            "arm_relative_reward": arm_relative_reward,
            "arm_temporal_reward": arm_temporal_reward,
            "arm_error_cost": arm_error_cost,
            "arm_goal_bonus": arm_goal_bonus,
            "arm_progress": arm_progress,
            "arm_solved": arm_solved,
            "gripper_absolute_reward": gripper_absolute_reward,
            "gripper_relative_reward": gripper_relative_reward,
            "gripper_temporal_reward": gripper_temporal_reward,
            "gripper_progress": gripper_progress,
            "gripper_solved": gripper_solved,
            "total_reward": total_reward,
            "absolute_distance": absolute_distance,
            "goal_state": goal_state_value,
            "gripper_distance": grip_dist,
        }
        return result

class Rewarder(UniversalReward):
    """
    Universal reward class that dynamically adapts to any task type.
    Initialized with task_subgoals which become the network names.
    Inherits from UniversalReward.
    """

    def __init__(self, env, task=None, protorewards="protorewards.json"):
        # Call parent init first
        super().__init__(env, task)
        # Initialize Rewarder-specific attributes
        self.task_subgoals = task.get_subgoals_from_task_type() if task else []
        self.network_names = self.task_subgoals
        self.num_networks = len(self.network_names)
        self.current_network = 0
        self.owner = 0
        self.prev_owner = None
        self.last_owner = None
        self.rewards_history = []
        self.network_rewards = [0] * self.num_networks
        self.finished = False
        
        # Load protorewards configuration from JSON file
        if os.path.isabs(protorewards):
            json_path = protorewards
        else:
            json_path = os.path.join(os.path.dirname(__file__), protorewards)

        with open(json_path, 'r', encoding='utf-8') as f:
            self.protorewards_config = json.load(f)
        self._check_protorewards(json_path)

    def _check_protorewards(self, json_path):
        """Refuse a protoreward file whose tolerance settings cannot be used, when it is loaded."""
        for name, params in self.protorewards_config.items():
            tolerance = params.get("tolerance")
            if tolerance is None:
                if params.get("error_cost") or params.get("goal_bonus"):
                    raise ValueError(f'{json_path}: "{name}" has an error_cost or a goal_bonus but no "tolerance" to count them in.')
                continue
            needed = ["position"] + (["orientation_deg"] if params.get("rot") else [])
            if not isinstance(tolerance, dict) or any(not isinstance(tolerance.get(key), (int, float)) or tolerance[key] <= 0 for key in needed):
                raise ValueError(f'{json_path}: the "tolerance" of "{name}" must give {" and ".join(needed)} as numbers above 0, got: {tolerance}')

    def reset(self, observation=None):
        """Reset all state for both UniversalReward and Rewarder."""
        # The goal must be reached again in every episode: without clearing this flag, every
        # episode after the first successful one is counted as a success as soon as its last
        # stage reports arm+gripper solved, whether or not the goal predicates hold.
        self.finished = False
        # Reset UniversalReward state variables
        self.step = 0
        self.owner = 0
        self.current_network = 0
        self.network_name = self.network_names[self.owner]
        params = self.protoreward_params(self.network_name)
        
        # Get actual_state and goal_state values using paths from params
        actual_state_path = params.get("actual_state", ["actual_state"])
        goal_state_path = params.get("goal_state", ["goal_state"])
        
        actual_state_value = observation
        for key in actual_state_path:
            actual_state_value = actual_state_value[key]
        
        goal_state_value = observation
        for key in goal_state_path:
            goal_state_value = goal_state_value[key]
        
        self.max_trans_dist = self.task.calc_distance(actual_state_value, goal_state_value)
        self.min_trans_dist = self.task.calc_distance(goal_state_value, goal_state_value)
        self.max_rot_dist = self.task.calc_rot_quat(actual_state_value, goal_state_value) if params["rot"] else 0.0
        self.min_rot_dist = self.task.calc_rot_quat(goal_state_value, goal_state_value) if params["rot"] else 0.0
        self.prev_trans_dist = self.max_trans_dist
        self.prev_rot_dist = self.max_rot_dist
        # Stage the previous distances belong to; see _start_stage.
        self._stage_owner = self.owner
        self.bonus_paid = False
        self.absolute_reward_history = []
        self.relative_reward_history = []
        self.max_grip_dist = 1
        self.min_grip_dist = 0
        _,self.prev_grip_dist = self.env.robot.check_gripper_status(observation["additional_obs"]["gjoints_states"])
        self.grip_absolute_reward_history = []
        self.grip_relative_reward_history = []
        #This will calculate self.last_results
        result = self.calculate(observation, **params)
        self.last_result = result

        
        self.last_owner = None
        self.prev_owner = None
        self.network_rewards = [0] * self.num_networks

    def compute(self, observation=None):
        if not self.network_names:
            return 0.0
        
        # Ensure owner is within bounds
        if self.owner >= self.num_networks:
            self.owner = self.num_networks - 1
            
        self.network_name = self.network_names[self.owner]
        self.params = self.protoreward_params(self.network_name)
        if self._stage_owner != self.owner:
            # the owner was set from outside; a switch made below has started its stage already
            self._start_stage(observation, self.params)

        result = self.calculate(observation, **self.params)
        self.last_result = result
        reward = result["total_reward"]
        

        self.prev_owner = self.last_owner

        # Check if arm is solved and progress to next network
        if result["arm_solved"] and result["gripper_solved"]:
            current_preds = self.env._get_current_predicates()
            grip_type = self.params.get("grip_type", "any")
            if self.owner < self.num_networks - 1:
                if SubgoalPredicateResolver(self.task.current_subgoal).check(
                    placed_objects=self.env.env_objects,
                    env=self.env,
                    predicates=current_preds,
                    grip_type=grip_type,
                ):
                    print(f"Subgoal {self.task.current_subgoal} satisfied, switching to ({self.network_names[self.owner + 1]})")
                    self.task.current_subgoal += 1
                    self.owner += 1
                    # the next protoaction starts from the state it takes over, so that its first
                    # action is rewarded for what it changes
                    self._start_stage(observation, self.protoreward_params(self.network_names[self.owner]))

            else:
                if GoalPredicateResolver().check(
                    placed_objects=self.env.env_objects,
                    env=self.env,
                    predicates=current_preds,
                    grip_type=grip_type,
                ):
                    self.finished = True
                    GREEN = "\033[92m"
                    RESET = "\033[0m"
                    print(f"{GREEN}Goal predicates satisfied{RESET}")
                # With a goal test set, the environment decides success by that test alone
                # (GymEnv.step), the same way for every reward; nothing is decided here.
                if not self.task.goal_test:
                    self.task.check_goal()
                

        self.current_network = self.owner
        self.network_rewards[self.current_network] += reward
        self.last_owner = self.owner
        self.rewards_history.append(reward)
        return reward

    def _start_stage(self, observation, params):
        """
        Make the distances of the reward refer to the protoaction that becomes active.

        Every protoaction measures its own distance: Approach and Grasp from the gripper to the
        object, Move and Rotate from the object to the goal. reset() sets the "previous" distances
        for the first protoaction only. Without this, the first step of the next one compared its
        distance with the last distance of the one before, and the relative reward of that single
        step was their difference: about minus the whole way to the goal at the first step of Move
        or Rotate, whatever the action was.

        For a protoaction that turns the object, the scale of the rotation distance is also set
        here, to the turn that is left when it starts. reset() sets it from the first protoaction
        only, so for a turning protoaction that comes later the scale stayed 0 and the turn
        counted as fully done from its first step.

        The scale of the position distance (max_trans_dist) is left as reset() set it: the reach
        of the first protoaction. It is the length the whole task is measured in. Grasp and Drop
        start with the gripper at the object, at distance 0, and are done "within 15 % of that
        length"; a scale of their own would be 0.
        """
        actual_state_value = observation
        for key in params.get("actual_state", ["actual_state"]):
            actual_state_value = actual_state_value[key]
        goal_state_value = observation
        for key in params.get("goal_state", ["goal_state"]):
            goal_state_value = goal_state_value[key]
        self.prev_trans_dist = self.task.calc_distance(actual_state_value, goal_state_value)
        if params["rot"]:
            rot_dist = self.task.calc_rot_quat(actual_state_value, goal_state_value)
            self.max_rot_dist = rot_dist
            self.min_rot_dist = 0.0
            self.prev_rot_dist = rot_dist
        # the sliding windows of the temporal reward hold the rewards of this protoaction only
        self.absolute_reward_history = []
        self.relative_reward_history = []
        self.grip_absolute_reward_history = []
        self.grip_relative_reward_history = []
        self.bonus_paid = False
        self._stage_owner = self.owner

    def protoreward_params(self, name):
        """Load protoreward parameters from JSON configuration file."""
        # Map single-letter abbreviations to full action names
        letter_to_name = {
            "A": "approach",
            "W": "withdraw",
            "G": "grasp",
            "D": "drop",
            "M": "move",
            "R": "rotate",
            "T": "transform",
            "F": "follow"
        }
        
        # Convert single letter to full name if applicable
        lookup_name = letter_to_name.get(name, name)
        
        if lookup_name in self.protorewards_config:
            return self.protorewards_config[lookup_name]
        else:
            raise ValueError(f"Unknown protoreward name: {name}. Available names: {list(self.protorewards_config.keys())}")


class HandcraftedReward:
    """
    Reward written by hand for one whole task, for classical PPO with a single network.

    It is the kind of reward a practitioner writes for a grasping task: distance shaping towards
    the object, a bonus for grasping it, then distance to the target position and, in tasks that
    turn the object, to the target orientation, and a bonus for success. The distance terms come
    from the hand-crafted pick-and-place and pick-and-rotate rewards of the mygym-3.7 branch
    (TwoStagePnP, ThreeStagePnPRot): the reward of a step is how much a distance got shorter, with
    the object-to-goal distance weighted ten times. The gripper was automatic there; here it is
    actuated, so closing it at the object is shaped too and the grasp bonus is added.

    Every term but the success bonus is the change of a function of the current state (a
    potential), so nothing can be collected twice by going back and forth:

        potential = - reach * |gripper - object|
                    + close * closedness of the gripper, while the gripper is within grasp range
                    + grasp * 1 while the object is held
                    - move  * |object - goal|
                    + the rotation term of the task
        reward    = potential now - potential one step ago (+ success bonus when the goal test passes)

    The three tasks differ in the rotation term:
        AGM   none: the task is to carry the object to the target position.
        AGR   - turn * rotation distance, from the start: position and orientation are shaped
              together, as in the rotate stage of ThreeStagePnPRot. With the setting
              "turn_while_held" it is + turn * (pi/2 - rotation distance) while the object is held
              and nothing before: a gripper that touches the lying object turns it, mostly away
              from the target orientation, and with the first form that costs more than a grasp
              earns, so that the policy learns to keep away from the object.
        AGMR  + turn * (pi/2 - rotation distance) * nearness to the target position, where nearness
              grows from 0 at TURN_ZONE metres to 1 at the target: carry first, then turn.

    The success test is not part of this class: GymEnv runs the same goal test for every reward
    and passes its verdict in.

    Parameters:
        :param env: (object) Environment, where the training takes place
        :param task: (object) Task that takes place in the environment
        :param variant: (str) "AGM", "AGR" or "AGMR"; the task type of the environment by default
        :param settings: (dict) Optional changes: "weights" (dict, any of the WEIGHTS),
            "close_anywhere" (bool: reward a closed gripper at any distance from the object,
            instead of only within grasp range) and "turn_while_held" (bool: in AGR, shape the
            orientation only while the object is held)
    """

    WEIGHTS = {"reach": 1.0, "close": 0.5, "grasp": 1.0, "move": 10.0, "turn": 4.0, "success": 5.0}
    GRASP_RANGE = 0.1   # metres between gripper and object within which a closed gripper grasps (Robot.magnetize_object)
    TURN_ZONE = 0.1     # metres from the target position within which AGMR starts to reward turning
    VARIANTS = ("AGM", "AGR", "AGMR")

    def __init__(self, env, task, variant=None, settings=None):
        self.env = env
        self.task = task
        self.variant = variant or task.task_type
        if self.variant not in self.VARIANTS:
            raise ValueError(f"No hand-crafted reward is written for the task {self.variant}. "
                             f"Written ones: {', '.join(self.VARIANTS)}")
        settings = settings or {}
        unknown = (set(settings) - {"weights", "close_anywhere", "turn_while_held"}
                   | set(settings.get("weights", {})) - set(self.WEIGHTS))
        if unknown:
            raise ValueError(f"Unknown settings of the hand-crafted reward: {', '.join(sorted(unknown))}")
        self.weights = dict(self.WEIGHTS, **settings.get("weights", {}))
        self.close_anywhere = bool(settings.get("close_anywhere", False))
        self.turn_while_held = bool(settings.get("turn_while_held", False))
        self.prev_potential = 0.0
        self.last_terms = {}

    def terms(self, observation):
        """The parts of the potential in the current state, before weighting."""
        gripper = observation["additional_obs"]["endeff_6D"]
        actual, goal = observation["actual_state"], observation["goal_state"]
        gripper_to_object = self.task.calc_distance(gripper, actual)
        object_to_goal = self.task.calc_distance(actual, goal)
        _, openness = self.env.robot.check_gripper_status(observation["additional_obs"]["gjoints_angles"])
        terms = {
            "reach": -gripper_to_object,
            "close": (1.0 - openness) if (self.close_anywhere or gripper_to_object <= self.GRASP_RANGE) else 0.0,
            "grasp": 1.0 if len(self.env.robot.magnetized_objects) else 0.0,
            "move": -object_to_goal,
            "turn": 0.0,
        }
        if self.variant == "AGR" and self.turn_while_held:
            terms["turn"] = (math.pi / 2 - self.task.calc_rot_quat(actual, goal)) * terms["grasp"]
        elif self.variant == "AGR":
            terms["turn"] = -self.task.calc_rot_quat(actual, goal)
        elif self.variant == "AGMR":
            nearness = max(0.0, 1.0 - object_to_goal / self.TURN_ZONE)
            terms["turn"] = (math.pi / 2 - self.task.calc_rot_quat(actual, goal)) * nearness
        return terms

    def potential(self, observation):
        self.last_terms = self.terms(observation)
        return sum(self.weights[name] * value for name, value in self.last_terms.items())

    def reset(self, observation):
        self.prev_potential = self.potential(observation)

    def compute(self, observation, goal_reached=False):
        potential = self.potential(observation)
        reward = potential - self.prev_potential
        self.prev_potential = potential
        if goal_reached:
            reward += self.weights["success"]
        return reward
