"""
Tests for the reward of a chain of ProtoActions (UniversalReward and Rewarder in envs/rewards.py).

They run without a simulator: the task and the robot are small stand-ins that measure distances the way
TaskModule and Robot do. Checked are the protoreward settings of the eight ProtoActions, the terms of the
reward of one step (relative reward, orientation, gripper, progress, tolerance with error cost and goal
bonus) and the start of a new ProtoAction in the chain.

    python unittest/test_universal_reward.py
"""

import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'envs'))
from rewards import Rewarder, UniversalReward  # noqa: E402

PROTOACTIONS = {"A": "approach", "W": "withdraw", "G": "grasp", "D": "drop", "M": "move", "R": "rotate",
                "T": "transform", "F": "follow"}
UPRIGHT = [0.0, 0.0, 0.0, 1.0]


class MockTask:
    """Distances as TaskModule gives them; the subgoals of the chain name the networks."""

    def __init__(self, subgoals):
        self.subgoals = list(subgoals)
        self.distance_type = "euclidean"

    def get_subgoals_from_task_type(self):
        return list(self.subgoals)

    def calc_distance(self, obj1, obj2):
        return float(np.linalg.norm(np.asarray(obj1[:3], dtype=float) - np.asarray(obj2[:3], dtype=float)))

    def calc_rot_quat(self, obj1, obj2):
        """Half the angle between two orientations, in radians (the unit of TaskModule.calc_rot_quat)."""
        dot = np.clip(abs(float(np.dot(np.asarray(obj1[3:], dtype=float), np.asarray(obj2[3:], dtype=float)))), 0.0, 1.0)
        return float(np.arccos(dot))


class MockRobot:
    """A gripper with one joint: 0 is closed, 1 is open."""

    def check_gripper_status(self, gripper_values):
        metric = float(np.clip(np.mean(gripper_values), 0.0, 1.0))
        return ("close" if metric <= 0.1 else "open" if metric >= 0.9 else "neutral"), metric


class MockEnv:
    def __init__(self):
        self.robot = MockRobot()
        self.episode_terminated = False


def turned(degrees):
    """Quaternion (x, y, z, w) of a turn about the vertical axis."""
    half = np.radians(degrees) / 2.0
    return [0.0, 0.0, float(np.sin(half)), float(np.cos(half))]


def observation(gripper_at, object_at, goal_at, opening=1.0, object_turn=0.0, goal_turn=0.0):
    """An observation with the entries the protorewards read."""
    return {
        "actual_state": list(object_at) + turned(object_turn),
        "goal_state": list(goal_at) + turned(goal_turn),
        "additional_obs": {
            "endeff_6D": list(gripper_at) + UPRIGHT,
            "init_6D": [0.0, 0.0, 0.5] + UPRIGHT,
            "gjoints_states": [opening],
            "gjoints_angles": [opening],
        },
    }


def rewarder_for(chain, first_observation, **kwargs):
    rewarder = Rewarder(MockEnv(), MockTask(chain), **kwargs)
    rewarder.reset(first_observation)
    return rewarder


def step(rewarder, obs, name=None):
    """The reward terms of one step of the ProtoAction `name` (default: the first of the chain)."""
    return rewarder.calculate(obs, **rewarder.protoreward_params(name or rewarder.network_names[0]))


# ---------------------------------------------------------------------------------------------------------
# The protoreward file
# ---------------------------------------------------------------------------------------------------------

def test_protoreward_params_of_every_protoaction():
    """Every one of the eight ProtoActions has its settings, under its name and under its letter."""
    rewarder = Rewarder(MockEnv(), MockTask(["approach", "grasp", "move"]))
    for letter, name in PROTOACTIONS.items():
        params = rewarder.protoreward_params(name)
        assert isinstance(params, dict), f"{name}: should return a dict"
        assert isinstance(params.get("rot"), bool), f"{name}: 'rot' must say whether the orientation counts"
        assert params.get("gripper") in ("open", "close"), f"{name}: 'gripper' must be open or close, got {params.get('gripper')}"
        for path in ("actual_state", "goal_state"):
            assert isinstance(params.get(path), list) and params[path], f"{name}: '{path}' must be a path into the observation"
        assert rewarder.protoreward_params(letter) is params, f"{letter} must give the settings of {name}"
    expected_gripper = {"approach": "open", "withdraw": "open", "drop": "open", "grasp": "close", "move": "close",
                        "rotate": "close", "transform": "close", "follow": "close"}
    for name, gripper in expected_gripper.items():
        assert rewarder.protoreward_params(name)["gripper"] == gripper, name
    assert [name for name in PROTOACTIONS.values() if rewarder.protoreward_params(name)["rot"]] == ["rotate", "transform"]
    print("PASS: test_protoreward_params_of_every_protoaction")


def test_protoreward_params_invalid_name():
    """An unknown ProtoAction is an error that names what exists."""
    rewarder = Rewarder(MockEnv(), MockTask(["approach"]))
    try:
        rewarder.protoreward_params("invalid_name")
        assert False, "Should have raised ValueError"
    except ValueError as error:
        assert "Unknown protoreward name" in str(error) and "approach" in str(error)
    print("PASS: test_protoreward_params_invalid_name")


def test_protoreward_file_with_unusable_tolerance_is_refused():
    """A protoreward file is checked when it is loaded, not in the middle of a training."""
    cases = {
        "a bonus without a tolerance": {"move": {"rot": False, "gripper": "close", "goal_bonus": 1.0}},
        "an error cost without a tolerance": {"move": {"rot": False, "gripper": "close", "error_cost": 0.01}},
        "a tolerance without a position": {"move": {"rot": False, "gripper": "close", "tolerance": {"orientation_deg": 5}}},
        "no orientation for a protoreward that counts it": {"rotate": {"rot": True, "gripper": "close", "tolerance": {"position": 0.05}}},
        "a tolerance of zero": {"move": {"rot": False, "gripper": "close", "tolerance": {"position": 0}}},
    }
    good = {"rotate": {"rot": True, "gripper": "close", "tolerance": {"position": 0.05, "orientation_deg": 10}, "goal_bonus": 1.0}}
    for what, config in list(cases.items()) + [("a usable file", good)]:
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
            json.dump(config, handle)
        try:
            rewarder = Rewarder(MockEnv(), MockTask(list(config)), protorewards=handle.name)
            assert config is good, f"{what}: the file should have been refused"
            assert rewarder.protoreward_params("R")["goal_bonus"] == 1.0
        except ValueError:
            assert config is not good, "a usable file was refused"
        finally:
            os.remove(handle.name)
    print("PASS: test_protoreward_file_with_unusable_tolerance_is_refused")


def test_rewarder_has_one_network_per_subgoal():
    """The networks of a chain are its subgoals in their order, also when a ProtoAction repeats."""
    chain = ["approach", "grasp", "move", "drop", "withdraw", "approach", "grasp", "rotate"]
    rewarder = Rewarder(MockEnv(), MockTask(chain))
    assert rewarder.network_names == chain
    assert rewarder.num_networks == len(chain) == len(rewarder.network_rewards)
    assert rewarder.owner == 0 and rewarder.current_network == 0
    assert issubclass(Rewarder, UniversalReward)
    print("PASS: test_rewarder_has_one_network_per_subgoal")


# ---------------------------------------------------------------------------------------------------------
# The reward of one step
# ---------------------------------------------------------------------------------------------------------

def test_reset_measures_the_first_protoaction():
    """reset() takes the scale of the task from the first ProtoAction and gives no reward itself."""
    start = observation(gripper_at=[0.0, 0.0, 0.5], object_at=[0.4, 0.0, 0.2], goal_at=[0.4, 0.3, 0.2])
    rewarder = rewarder_for(["approach", "grasp", "move"], start)
    reach = float(np.linalg.norm([0.4, 0.0, -0.3]))
    assert abs(rewarder.max_trans_dist - reach) < 1e-9, "approach measures from the gripper to the object"
    assert rewarder.min_trans_dist == 0.0 and abs(rewarder.prev_trans_dist - reach) < 1e-9
    assert rewarder.last_result["arm_relative_reward"] == 0.0
    assert rewarder.last_result["total_reward"] == 0.0, "nothing has moved yet"
    assert rewarder.network_name == "approach" and rewarder.finished is False

    rewarder = rewarder_for(["move"], start)
    assert abs(rewarder.max_trans_dist - 0.3) < 1e-9, "move measures from the object to the goal"
    print("PASS: test_reset_measures_the_first_protoaction")


def test_relative_reward_is_the_distance_covered():
    """Nearer is positive, farther is negative, and the rewards of a path add up to the way made."""
    target = [0.4, 0.0, 0.2]
    rewarder = rewarder_for(["approach"], observation([0.0, 0.0, 0.2], target, target))
    nearer = step(rewarder, observation([0.1, 0.0, 0.2], target, target))
    assert abs(nearer["arm_relative_reward"] - 0.1) < 1e-9 and nearer["total_reward"] > 0
    farther = step(rewarder, observation([0.05, 0.0, 0.2], target, target))
    assert abs(farther["arm_relative_reward"] + 0.05) < 1e-9 and farther["total_reward"] < 0
    same = step(rewarder, observation([0.05, 0.0, 0.2], target, target))
    assert same["arm_relative_reward"] == 0.0
    total = nearer["arm_relative_reward"] + farther["arm_relative_reward"] + same["arm_relative_reward"]
    assert abs(total - 0.05) < 1e-9, "the sum is the distance at the start minus the distance at the end"
    assert abs(same["absolute_distance"] - 0.35) < 1e-9
    print("PASS: test_relative_reward_is_the_distance_covered")


def test_orientation_counts_only_where_the_protoaction_turns():
    """Move ignores the orientation of the object, Rotate is rewarded for turning it towards the goal."""
    place = [0.4, 0.0, 0.2]
    start = observation(place, place, place, opening=0.0, object_turn=0.0, goal_turn=60.0)
    turned_half = observation(place, place, place, opening=0.0, object_turn=30.0, goal_turn=60.0)

    mover = rewarder_for(["move"], start)
    assert step(mover, turned_half)["arm_relative_reward"] == 0.0, "move must not see the turn"

    rotator = rewarder_for(["rotate"], start)
    assert abs(rotator.max_rot_dist - np.radians(30.0)) < 1e-6, "half the angle of 60 degrees"
    result = step(rotator, turned_half)
    assert result["arm_relative_reward"] > 0, "turning towards the goal must be rewarded"
    back = step(rotator, start)
    assert back["arm_relative_reward"] < 0, "turning away must cost"
    assert abs(result["arm_relative_reward"] + back["arm_relative_reward"]) < 1e-9
    print("PASS: test_orientation_counts_only_where_the_protoaction_turns")


def test_gripper_reward_follows_the_protoaction():
    """Grasp is rewarded for closing the gripper, Approach and Drop for opening it."""
    place = [0.4, 0.0, 0.2]
    half_open = observation(place, place, place, opening=0.5)
    more_closed = observation(place, place, place, opening=0.3)
    more_open = observation(place, place, place, opening=0.8)

    grasp = rewarder_for(["grasp"], half_open)
    assert abs(step(grasp, more_closed)["gripper_relative_reward"] - 0.2) < 1e-9
    assert step(grasp, more_open)["gripper_relative_reward"] < 0

    for name in ("approach", "drop", "withdraw"):
        opener = rewarder_for([name], half_open)
        assert abs(step(opener, more_open)["gripper_relative_reward"] - 0.3) < 1e-9, name
        assert step(opener, more_closed)["gripper_relative_reward"] < 0, name
    print("PASS: test_gripper_reward_follows_the_protoaction")


def test_gripper_progress_and_solved():
    """The gripper part is done at 85 % of the way to closed (Grasp) or to open (Approach)."""
    place = [0.4, 0.0, 0.2]
    grasp = rewarder_for(["grasp"], observation(place, place, place, opening=1.0))
    almost = step(grasp, observation(place, place, place, opening=0.2))
    assert abs(almost["gripper_progress"] - 80.0) < 1e-6 and not almost["gripper_solved"]
    closed = step(grasp, observation(place, place, place, opening=0.1))
    assert abs(closed["gripper_progress"] - 90.0) < 1e-6 and closed["gripper_solved"]

    approach = rewarder_for(["approach"], observation(place, place, place, opening=0.0))
    opened = step(approach, observation(place, place, place, opening=0.9))
    assert abs(opened["gripper_progress"] - 90.0) < 1e-6 and opened["gripper_solved"]
    assert not step(approach, observation(place, place, place, opening=0.5))["gripper_solved"]
    print("PASS: test_gripper_progress_and_solved")


def test_arm_progress_and_solved():
    """Without a tolerance the arm part is done at 85 % of the distance the task started with."""
    target = [0.5, 0.0, 0.2]
    rewarder = rewarder_for(["approach"], observation([0.0, 0.0, 0.2], target, target))
    halfway = step(rewarder, observation([0.25, 0.0, 0.2], target, target))
    assert abs(halfway["arm_progress"] - 50.0) < 1e-6 and not halfway["arm_solved"]
    near = step(rewarder, observation([0.45, 0.0, 0.2], target, target))
    assert abs(near["arm_progress"] - 90.0) < 1e-6 and near["arm_solved"]
    away = step(rewarder, observation([-0.2, 0.0, 0.2], target, target))
    assert away["arm_progress"] == 0.0 and not away["arm_solved"], "progress does not go below 0"
    print("PASS: test_arm_progress_and_solved")


def test_tolerance_error_cost_and_goal_bonus():
    """With a tolerance: distances count in tolerances, every step away costs, the bonus is paid once."""
    config = {"move": {"rot": False, "gripper": "close", "actual_state": ["actual_state"], "goal_state": ["goal_state"],
                       "armweight": 1, "gripperweight": 1, "absoluteweight": 0, "relativeweight": 1, "temporalweight": 0,
                       "tolerance": {"position": 0.05}, "error_cost": 0.01, "goal_bonus": 5}}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
        json.dump(config, handle)
    try:
        goal = [0.4, 0.3, 0.2]
        rewarder = rewarder_for(["move"], observation([0.4, 0.0, 0.2], [0.4, 0.0, 0.2], goal, opening=0.0), protorewards=handle.name)
    finally:
        os.remove(handle.name)

    far = step(rewarder, observation([0.4, 0.1, 0.2], [0.4, 0.1, 0.2], goal, opening=0.0))
    assert abs(far["arm_relative_reward"] - 0.1 / 0.05) < 1e-9, "0.1 m nearer is two tolerances"
    assert abs(far["arm_error_cost"] + 0.01 * 0.2 / 0.05) < 1e-9, "still four tolerances away"
    assert far["arm_goal_bonus"] == 0.0 and not far["arm_solved"]
    assert abs(far["total_reward"] - (2.0 - 0.04)) < 1e-9

    inside = step(rewarder, observation([0.4, 0.27, 0.2], [0.4, 0.27, 0.2], goal, opening=0.0))
    assert inside["arm_solved"] and inside["arm_goal_bonus"] == 5.0
    assert inside["arm_progress"] < 100.0, "done by the tolerance, not by the share of the way"
    again = step(rewarder, observation([0.4, 0.28, 0.2], [0.4, 0.28, 0.2], goal, opening=0.0))
    assert again["arm_solved"] and again["arm_goal_bonus"] == 0.0, "the bonus is paid once in an episode"

    rewarder.reset(observation([0.4, 0.0, 0.2], [0.4, 0.0, 0.2], goal, opening=0.0))
    assert rewarder.bonus_paid is False, "a new episode can earn the bonus again"
    print("PASS: test_tolerance_error_cost_and_goal_bonus")


def test_task_goal_test_overrides_the_tolerance_of_the_file():
    """When the task has its own goal test, a protoreward that compares object and goal uses its numbers."""
    rewarder = Rewarder(MockEnv(), MockTask(["rotate"]))
    params = rewarder.protoreward_params("rotate")
    position, rotation = rewarder.stage_tolerance(params["tolerance"], True, params["actual_state"], params["goal_state"])
    assert position == params["tolerance"]["position"]
    assert abs(rotation - np.radians(params["tolerance"]["orientation_deg"]) / 2.0) < 1e-12, "half the angle, as calc_rot_quat"

    rewarder.task.goal_test = {"position": 0.02, "orientation_deg": 6}
    position, rotation = rewarder.stage_tolerance(params["tolerance"], True, params["actual_state"], params["goal_state"])
    assert position == 0.02 and abs(rotation - np.radians(6) / 2.0) < 1e-12
    position, rotation = rewarder.stage_tolerance(params["tolerance"], False, ["additional_obs", "endeff_6D"], ["actual_state"])
    assert position == params["tolerance"]["position"] and rotation is None, "gripper to object: the file's own numbers"
    print("PASS: test_task_goal_test_overrides_the_tolerance_of_the_file")


def test_new_protoaction_starts_from_its_own_distance():
    """
    The first step of the next ProtoAction is not charged the jump between the two distances.

    Grasp measures gripper to object (here 0), Move measures object to goal (here 0.3 m). Until
    Rewarder._start_stage came, the first reward of Move was the difference: minus the whole way to the goal.
    """
    place, goal = [0.4, 0.0, 0.2], [0.4, 0.3, 0.2]
    held = observation(place, place, goal, opening=0.0)
    rewarder = rewarder_for(["grasp", "move"], held)
    assert rewarder.prev_trans_dist == 0.0

    without = step(rewarder, held, "move")
    assert abs(without["arm_relative_reward"] + 0.3) < 1e-9, "the jump this test is about"

    rewarder = rewarder_for(["grasp", "move"], held)
    rewarder._start_stage(held, rewarder.protoreward_params("move"))
    assert abs(rewarder.prev_trans_dist - 0.3) < 1e-9
    first = step(rewarder, held, "move")
    assert first["arm_relative_reward"] == 0.0, "nothing moved, so nothing is earned or lost"
    carried = step(rewarder, observation([0.4, 0.1, 0.2], [0.4, 0.1, 0.2], goal, opening=0.0), "move")
    assert abs(carried["arm_relative_reward"] - 0.1) < 1e-9
    print("PASS: test_new_protoaction_starts_from_its_own_distance")


def test_turning_protoaction_gets_its_scale_when_it_starts():
    """A Rotate that comes later in the chain is measured against the turn that is left when it starts."""
    place = [0.4, 0.0, 0.2]
    start = observation([0.0, 0.0, 0.5], place, place, goal_turn=90.0)
    rewarder = rewarder_for(["approach", "rotate"], start)
    assert rewarder.max_rot_dist == 0.0, "approach does not turn anything"
    at_object = observation(place, place, place, opening=0.0, goal_turn=90.0)
    rewarder._start_stage(at_object, rewarder.protoreward_params("rotate"))
    assert abs(rewarder.max_rot_dist - np.radians(45.0)) < 1e-6
    assert rewarder.absolute_reward_history == [] and rewarder.relative_reward_history == []
    result = step(rewarder, at_object, "rotate")
    assert not result["arm_solved"], "the turn has not been made yet"
    done = step(rewarder, observation(place, place, place, opening=0.0, object_turn=85.0, goal_turn=90.0), "rotate")
    assert done["arm_solved"], "within the tolerance of the protoreward file"
    print("PASS: test_turning_protoaction_gets_its_scale_when_it_starts")


TESTS = [
    test_protoreward_params_of_every_protoaction,
    test_protoreward_params_invalid_name,
    test_protoreward_file_with_unusable_tolerance_is_refused,
    test_rewarder_has_one_network_per_subgoal,
    test_reset_measures_the_first_protoaction,
    test_relative_reward_is_the_distance_covered,
    test_orientation_counts_only_where_the_protoaction_turns,
    test_gripper_reward_follows_the_protoaction,
    test_gripper_progress_and_solved,
    test_arm_progress_and_solved,
    test_tolerance_error_cost_and_goal_bonus,
    test_task_goal_test_overrides_the_tolerance_of_the_file,
    test_new_protoaction_starts_from_its_own_distance,
    test_turning_protoaction_gets_its_scale_when_it_starts,
]

if __name__ == "__main__":
    for test in TESTS:
        test()
    print(f"\nAll {len(TESTS)} tests passed!")
