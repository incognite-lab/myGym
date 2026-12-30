#!/usr/bin/env python3
"""
Tests for the ProtoAction experiment (myGym/protoaction) and for what it added to the simulator:
the goal test, the hand-crafted reward, the held object's orientation, the rotation stage, switching
an environment between chains, frozen networks, stored scenes, evaluation at fixed steps, and
training runs that are interrupted and started again.

Usage (from myGym/myGym, with the mygym conda environment):
    python3 unittest/test_protoaction.py                # every group, each in its own process, at the same time
    python3 unittest/test_protoaction.py Pure Scenes    # only the named groups
    python3 unittest/test_protoaction.py --serial       # one group after another, in this process

Groups: Pure, Buffer and Report (no simulator), Scenes, Controller, Networks, SingleRun, Curriculum, ResumeStored, ResumeAhead,
Restarts, Final, RotatePose. All groups at the same time take 10 GB of memory; --serial takes about 13 minutes and 1.5 GB.
"""

import copy
import io
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

import numpy as np

# train.py imports its sibling modules by their bare names, so its folder has to be on the path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from myGym.protoaction import common, curriculum, experiment, run
from myGym.protoaction.common import TASKS, SetupError, chain_arguments, load_setup, make_env, quiet, scene_of, scene_seed, set_chain

GROUPS = ("Pure", "Buffer", "Report", "Scenes", "Controller", "Networks", "SingleRun", "Curriculum", "ResumeStored", "ResumeAhead",
          "RotatePose", "Restarts", "Final")
IDENTITY = [0.0, 0.0, 0.0, 1.0]

# A whole experiment in a few hundred steps: episodes of 40 steps, a rollout of 64, a stage check
# every 64 steps, an evaluation every 128 on 2 stored scenes, 256 steps per task.
TINY = ["--set", "seeds=[1]", "--set", "simulator.max_episode_steps=40", "--set", "rollout_steps=64",
        "--set", "budget_per_task=256", "--set", "evaluation.every=128", "--set", "evaluation.episodes=2",
        "--set", "evaluation.final_episodes=2", "--set", "curriculum.check_every=64",
        "--set", "curriculum.feasibility_episodes=1", "--set", "curriculum.feasibility_min_success=0",
        "--set", 'curriculum.shares={"A":64,"AG":64,"AGM":128,"AGR":256,"AGMR":256}']
STAGES = ["A", "AG", "AGM", "AGR", "AGMR"]
SHARED_EXPERIMENT = "PROTOACTION_TEST_EXPERIMENT"


def about_z(degrees):
    """Quaternion of a turn about the vertical axis."""
    half = math.radians(degrees) / 2
    return [0.0, 0.0, math.sin(half), math.cos(half)]


def parameters(policy):
    return [value.detach().clone() for value in policy.parameters()]


def same(first, second):
    return all(bool((a == b).all()) for a, b in zip(first, second))


def scripted_motion(env, seed):
    """Run the scripted controller on the scene of a seed. Returns (joint positions and gripper command of every step, success)."""
    from myGym.protoaction.controller import scripted_action
    unwrapped, motion, info = env.unwrapped, [], {"f": 1}
    with scene_seed(seed), quiet():
        env.reset()
        for _ in range(unwrapped.max_episode_steps):
            action = scripted_action(env)
            _, _, terminated, truncated, info = env.step(action)
            motion.append((list(unwrapped.robot.get_joints_states()), list(action[-unwrapped.robot.gjoints_num:])))
            if terminated or truncated:
                break
    return motion, not info["f"]


def replay_with_joint_control(env, seed, motion, setup):
    """Repeat a recorded motion in an environment with joint control, the action space of the learners."""
    unwrapped = env.unwrapped
    joints = unwrapped.robot.joints_num
    fastest, strongest = setup["simulator"]["max_velocity"][1], setup["simulator"]["max_force"][1]
    poses, info = [], {"f": 1}
    with scene_seed(seed), quiet():
        env.reset()
        for step in range(unwrapped.max_episode_steps):
            positions, gripper = motion[min(step, len(motion) - 1)]
            action = np.array(list(positions) + [fastest] * joints + [strongest] * joints + list(gripper), dtype=np.float32)
            _, _, terminated, truncated, info = env.step(action)
            poses.append(list(info["o"]["actual_state"][:7]) + list(info["o"]["additional_obs"]["endeff_6D"][:7]))
            if terminated or truncated:
                break
    return {"success": not info["f"], "steps": len(poses), "poses": np.array(poses, dtype=float)}


def tiny_experiment():
    """Folder of a prepared tiny experiment: the shared one of a parallel test run, or a new one."""
    folder = os.environ.get(SHARED_EXPERIMENT)
    if folder and os.path.isfile(os.path.join(folder, "setup.json")):
        return folder, False
    folder = tempfile.mkdtemp(prefix="protoaction_test_")
    with quiet():
        code = experiment.main(["prepare", "--out", folder] + TINY)
    assert code == 0, "the tiny experiment could not be prepared"
    return folder, True


def read_records(folder, name="evaluations.jsonl"):
    with open(os.path.join(folder, name), "r") as f:
        return [json.loads(line) for line in f]


def copy_of_experiment(out):
    """A second experiment folder with the same setup, curriculum and scenes, and no runs."""
    folder = tempfile.mkdtemp(prefix="protoaction_test_")
    for name in ("setup.json", "curriculum.json"):
        shutil.copy(os.path.join(out, name), folder)
    shutil.copytree(os.path.join(out, "scenes"), os.path.join(folder, "scenes"))
    return folder


def stored_parameters(path):
    from stable_baselines3.common.save_util import load_from_zip_file
    return load_from_zip_file(path, device="cpu")[1]


def assert_same_run(test, first, second):
    """Two run folders hold the same result: every evaluation, every episode and every final network."""
    for name in ("evaluations.jsonl", "episodes.jsonl"):
        records = [[{key: value for key, value in record.items() if key != "time"} for record in read_records(folder, name)]
                   for folder in (first, second)]
        test.assertEqual(len(records[0]), len(records[1]), name)
        for a, b in zip(*records):
            test.assertEqual(a, b, name)
    networks = [run.Records(folder).read_state()["networks"] for folder in (first, second)]
    test.assertEqual(sorted(networks[0]), sorted(networks[1]))
    for name in networks[0]:
        a, b = stored_parameters(networks[0][name]), stored_parameters(networks[1][name])
        for key in a["policy"]:
            test.assertTrue(bool((a["policy"][key] == b["policy"][key]).all()), f"{name}: {key} differs")
        test.assertEqual(str(a["policy.optimizer"]["state"]), str(b["policy.optimizer"]["state"]), f"{name}: optimizer state differs")


class restart_at:
    """Make a run stop to be started again at the given step counts, as if it had grown too large there."""

    def __init__(self, steps):
        self.steps = set(steps)

    def limit(self, state):
        return 1 if state["total_steps"] in self.steps else None    # 1 MB: every process holds more

    def __enter__(self):
        self.pause, self.large = run.pause, run.restart_if_large
        run.pause = lambda records, state, model, chain, folder, limit_mb: self.pause(records, state, model, chain, folder, self.limit(state))
        run.restart_if_large = lambda records, state, limit_mb: self.large(records, state, self.limit(state))
        return self

    def __exit__(self, *exc):
        run.pause, run.restart_if_large = self.pause, self.large
        return False


class Interrupted(Exception):
    """Stands for a training process that is killed."""


class interrupt:
    """Kill the run at the n-th call of a method of run.Records: before the call, or right after it."""

    def __init__(self, method, at_call, after=False):
        self.method, self.at_call, self.after, self.calls = method, at_call, after, 0

    def __enter__(self):
        self.original = getattr(run.Records, self.method)
        patch = self

        def patched(records, *args, **kwargs):
            patch.calls += 1
            if patch.calls == patch.at_call and not patch.after:
                raise Interrupted()
            result = patch.original(records, *args, **kwargs)
            if patch.calls == patch.at_call:
                raise Interrupted()
            return result

        setattr(run.Records, self.method, patched)
        return self

    def __exit__(self, *exc):
        setattr(run.Records, self.method, self.original)
        return False


# ----------------------------------------------------------------------------- no simulator

class Pure(unittest.TestCase):
    """Everything that needs no simulator."""

    @classmethod
    def setUpClass(cls):
        from myGym.envs.task import TaskModule
        from myGym.envs.rewards import HandcraftedReward
        from myGym.envs.gym_env import GymEnv

        class Task:
            distance_type = "euclidean"
            task_type = "AGM"
            goal_test = None
            calc_distance = TaskModule.calc_distance
            calc_rot_quat = TaskModule.calc_rot_quat
            rotation_matters = TaskModule.rotation_matters
            goal_test_passed = TaskModule.goal_test_passed

        class Robot:
            magnetized_objects = {}

            def check_gripper_status(self, gripper_joints):
                return None, gripper_joints[0]   # the tests pass the openness of the gripper directly

        class Env:
            def __init__(self):
                self.robot = Robot()

        cls.Task, cls.Env, cls.HandcraftedReward, cls.GymEnv = Task, Env, HandcraftedReward, GymEnv
        cls.setup = load_setup()

    @staticmethod
    def state(gripper=(0, 0, 0.4), obj=(0.2, 0, 0), goal=(0.2, 0, 0.2), openness=1.0, obj_turn=0.0, goal_turn=0.0):
        return {"actual_state": list(obj) + about_z(obj_turn), "goal_state": list(goal) + about_z(goal_turn),
                "additional_obs": {"endeff_6D": list(gripper) + IDENTITY, "gjoints_angles": [openness]}}

    def reward_of(self, variant, settings=None):
        task = self.Task()
        task.task_type = variant
        return self.HandcraftedReward(self.Env(), task, settings=settings)

    def test_rotation_distance(self):
        task = self.Task()
        pose = lambda quaternion: [0, 0, 0] + list(quaternion)
        turned = about_z(90)
        self.assertAlmostEqual(task.calc_rot_quat(pose(IDENTITY), pose(IDENTITY)), 0.0)
        self.assertAlmostEqual(task.calc_rot_quat(pose(IDENTITY), pose(turned)), math.pi / 4)
        self.assertAlmostEqual(task.calc_rot_quat(pose(IDENTITY), pose(about_z(180))), math.pi / 2)
        # a quaternion and its negative are the same orientation
        self.assertAlmostEqual(task.calc_rot_quat(pose(turned), pose([-v for v in turned])), 0.0, places=6)
        self.assertAlmostEqual(task.calc_rot_quat(pose(IDENTITY), pose([-v for v in turned])), math.pi / 4)
        self.assertEqual(task.calc_rot_quat(pose([0, 0, 0, 0]), pose(IDENTITY)), 0.0)

    def test_goal_test_is_position_and_for_turning_chains_orientation(self):
        task = self.Task()
        near, far = self.state(obj=(0.2, 0, 0.16)), self.state(obj=(0.2, 0, 0.14))
        self.assertFalse(task.goal_test_passed(near), "no goal test is set")
        task.goal_test = {"position": 0.05, "orientation_deg": 12.0}
        self.assertTrue(task.goal_test_passed(near))
        self.assertFalse(task.goal_test_passed(far))
        self.assertTrue(task.goal_test_passed(self.state(obj=(0.2, 0, 0.16), obj_turn=90)), "AGM does not look at the orientation")
        for chain in ("AGR", "AGMR"):
            task.task_type = chain
            self.assertTrue(task.goal_test_passed(self.state(obj=(0.2, 0, 0.16), obj_turn=10)))
            self.assertFalse(task.goal_test_passed(self.state(obj=(0.2, 0, 0.16), obj_turn=14)))
            self.assertFalse(task.goal_test_passed(self.state(obj=(0.2, 0, 0.14), obj_turn=0)))
            self.assertTrue(task.goal_test_passed(self.state(obj=(0.2, 0, 0.16), obj_turn=40, goal_turn=30)))

    def test_goal_test_setting(self):
        parse = self.GymEnv._parse_goal_test
        self.assertIsNone(parse(None))
        self.assertEqual(parse({"position": 0.05}), {"position": 0.05, "orientation_deg": 180.0})
        self.assertEqual(parse({"position": 0.05, "orientation_deg": 12}), {"position": 0.05, "orientation_deg": 12.0})
        for wrong in ({"orientation_deg": 12}, {"position": 0.05, "distance": 1}):
            with self.assertRaises(ValueError):
                parse(wrong)

    def test_gripper_at_distance(self):
        from myGym.envs.predicates import PredicateResolver, PredicateCall

        class Thing:
            def __init__(self, position):
                self.position = position

            def get_position(self):
                return self.position

        lookup = {"gripper": Thing([0.0, 0.0, 0.06]), "object": Thing([0.0, 0.0, 0.0])}
        at = PredicateCall("GripperAt", ["object"])
        check = PredicateResolver._check_predicate
        self.assertFalse(check(at, lookup), "the simulator's own distance is 2 cm")
        self.assertTrue(check(at, lookup, None, 0.1))
        self.assertFalse(check(at, lookup, None, 0.05))
        self.assertTrue(check(PredicateCall("GripperAt", ["object"], negated=True), lookup, None, 0.05))
        lookup["gripper"] = Thing([0.0, 0.0, 0.01])
        self.assertTrue(check(at, lookup))
        # the setup file may leave the distance out, but not give one that is no distance
        self.assertEqual(self.setup["gripper_at_distance"], 0.1)
        self.assertEqual(chain_arguments(self.setup, "AG", "multippo")["gripper_at_distance"], 0.1)
        self.assertIsNone(chain_arguments({k: v for k, v in self.setup.items() if k != "gripper_at_distance"},
                                          "AG", "multippo")["gripper_at_distance"])
        for wrong in (0, -0.1, "0.1", True):
            with tempfile.TemporaryDirectory() as folder:
                path = os.path.join(folder, "setup.json")
                with open(path, "w") as f:
                    json.dump(dict({k: v for k, v in self.setup.items() if k != "path"}, gripper_at_distance=wrong), f)
                with self.assertRaises(SetupError, msg=repr(wrong)):
                    load_setup(path)

    def test_handcrafted_reward_is_a_change_of_potential(self):
        for variant in ("AGM", "AGR", "AGMR"):
            reward = self.reward_of(variant)
            states = [self.state(), self.state(gripper=(0.1, 0, 0.2)), self.state(gripper=(0.2, 0, 0.05), openness=0.2),
                      self.state(gripper=(0.2, 0, 0.1), obj=(0.2, 0, 0.1), openness=0.0, obj_turn=20),
                      self.state(gripper=(0.2, 0, 0.19), obj=(0.2, 0, 0.19), openness=0.0, obj_turn=5)]
            reward.reset(states[0])
            first = reward.potential(states[0])
            total = sum(reward.compute(state) for state in states[1:])
            self.assertAlmostEqual(total, reward.potential(states[-1]) - first, places=9, msg=variant)
            # going back to where it started returns everything
            total += sum(reward.compute(state) for state in reversed(states[:-1]))
            self.assertAlmostEqual(total, 0.0, places=9, msg=variant)

    def test_handcrafted_reward_terms(self):
        reward = self.reward_of("AGM")
        reward.reset(self.state(gripper=(0.2, 0, 0.4)))
        self.assertAlmostEqual(reward.compute(self.state(gripper=(0.2, 0, 0.3))), 0.1)              # 10 cm closer to the object
        self.assertAlmostEqual(reward.compute(self.state(gripper=(0.2, 0, 0.3), openness=0.0)), 0.0)  # closing far away earns nothing
        reward.reset(self.state(gripper=(0.2, 0, 0.05)))
        self.assertAlmostEqual(reward.compute(self.state(gripper=(0.2, 0, 0.05), openness=0.0)), 0.5)  # closing at the object
        reward.env.robot.magnetized_objects = {"object": 1}
        self.assertAlmostEqual(reward.compute(self.state(gripper=(0.2, 0, 0.05), openness=0.0)), 1.0)  # grasp bonus, once
        self.assertAlmostEqual(reward.compute(self.state(gripper=(0.2, 0, 0.05), openness=0.0)), 0.0)
        carried = self.state(gripper=(0.2, 0, 0.15), obj=(0.2, 0, 0.1), openness=0.0)
        self.assertAlmostEqual(reward.compute(carried), 10 * 0.1 - 0.0)                              # object 10 cm closer to the goal
        self.assertAlmostEqual(reward.compute(carried, goal_reached=True), 5.0)                      # success bonus
        self.assertAlmostEqual(reward.compute(self.state(gripper=(0.2, 0, 0.15), obj=(0.2, 0, 0.1), openness=0.0, obj_turn=50)), 0.0,
                               msg="AGM does not reward turning")

    def test_handcrafted_reward_turning(self):
        at_goal = dict(gripper=(0.2, 0, 0.2), obj=(0.2, 0, 0.2), openness=0.0)
        away = dict(gripper=(0.2, 0, 0.0), obj=(0.2, 0, 0.0), openness=0.0)
        quarter = math.radians(45) / 2   # the rotation distance is half the angle
        agr = self.reward_of("AGR")
        agr.reset(self.state(obj_turn=45, **away))
        self.assertAlmostEqual(agr.compute(self.state(obj_turn=0, **away)), 4 * quarter, msg="AGR rewards turning anywhere")
        agmr = self.reward_of("AGMR")
        agmr.reset(self.state(obj_turn=45, **away))
        self.assertAlmostEqual(agmr.compute(self.state(obj_turn=0, **away)), 0.0, msg="AGMR rewards turning only near the target")
        agmr.reset(self.state(obj_turn=45, **at_goal))
        self.assertAlmostEqual(agmr.compute(self.state(obj_turn=0, **at_goal)), 4 * quarter)

    def test_handcrafted_reward_turning_only_while_held(self):
        away = dict(gripper=(0.2, 0, 0.0), obj=(0.2, 0, 0.0), openness=0.0)
        quarter = math.radians(45) / 2
        agr = self.reward_of("AGR", {"turn_while_held": True})
        agr.reset(self.state(obj_turn=0, **away))
        self.assertAlmostEqual(agr.compute(self.state(obj_turn=45, **away)), 0.0, msg="an object that is not held may turn without cost")
        agr.env.robot.magnetized_objects = {"object": 1}
        self.assertAlmostEqual(agr.compute(self.state(obj_turn=45, **away)), 1.0 + 4 * (math.pi / 2 - quarter),
                               msg="taking the object: the grasp bonus and what its orientation is worth from now on")
        self.assertAlmostEqual(agr.compute(self.state(obj_turn=0, **away)), 4 * quarter, msg="turning the held object to the target")
        agr.env.robot.magnetized_objects = {}
        self.assertAlmostEqual(agr.compute(self.state(obj_turn=0, **away)), -1.0 - 4 * math.pi / 2, msg="letting go gives it all back")
        # the other tasks do not know the setting
        state = self.state(gripper=(0.2, 0, 0.19), obj=(0.2, 0, 0.19), openness=0.0, obj_turn=25)
        for variant in ("AGM", "AGMR"):
            self.assertAlmostEqual(self.reward_of(variant, {"turn_while_held": True}).potential(state), self.reward_of(variant).potential(state))

    def test_handcrafted_reward_settings(self):
        anywhere = self.reward_of("AGM", {"close_anywhere": True, "weights": {"close": 2.0}})
        anywhere.reset(self.state(gripper=(0.2, 0, 0.4)))
        self.assertAlmostEqual(anywhere.compute(self.state(gripper=(0.2, 0, 0.4), openness=0.0)), 2.0)
        for wrong in ({"bonus": 1}, {"weights": {"lift": 1.0}}):
            with self.assertRaises(ValueError):
                self.reward_of("AGM", wrong)
        with self.assertRaises(ValueError):
            self.reward_of("AG")

    def test_chains_that_follow_symbolically(self):
        chains = list(curriculum.enumerate_chains("AGMR", 3))
        self.assertEqual(len(chains), 4 + 16 + 64)
        self.assertEqual([chain for chain in chains if curriculum.chains_symbolically(chain)], ["A", "AG", "AGM", "AGR"])
        self.assertTrue(curriculum.chains_symbolically("AGMR"))
        for chain in ("G", "AM", "AGA", "AGRM", "AGMM", "AGG"):
            self.assertFalse(curriculum.chains_symbolically(chain), chain)

    def test_stages_add_one_primitive_each(self):
        self.assertEqual(curriculum.order_stages(["AGM", "A", "AGR", "AG"]), ["A", "AG", "AGM", "AGR"])
        self.assertEqual(curriculum.order_stages(["AGR", "AG", "A", "AGM"]), ["A", "AG", "AGR", "AGM"],
                         "chains of one length keep the order in which they were generated")
        self.assertEqual(curriculum.order_stages(["A", "AGM"]), ["A"], "AGM would add two primitives at once")

    def test_step_plan_of_the_default_setup(self):
        steps = run.plan(self.setup)
        self.assertEqual(steps["rollout"], 1024)
        self.assertEqual(steps["check"], 124928)
        self.assertEqual(steps["every"], 4 * 124928)
        self.assertEqual(steps["budget"], 10 * steps["every"])
        self.assertLessEqual(steps["budget"], self.setup["budget_per_task"])
        self.assertEqual(steps["total"], 3 * steps["budget"])
        self.assertEqual(sum(steps["shares"][chain] for chain in STAGES), steps["total"])
        self.assertEqual(steps["shares"]["A"] + steps["shares"]["AG"] + steps["shares"]["AGM"], steps["budget"],
                         "the curriculum up to AGM costs what PPO gets for AGM")
        for value in [steps["check"], steps["every"], steps["budget"]] + list(steps["shares"].values()):
            self.assertEqual(value % steps["rollout"], 0)
            self.assertEqual(value % steps["check"], 0)
        self.assertEqual(steps["slice"], 16 * 1024)
        self.assertEqual(run.plan(dict(self.setup, restart_every=10 ** 9))["slice"], steps["check"], "a slice ends at the next stage check at the latest")
        self.assertEqual(run.plan(dict(self.setup, restart_every=1))["slice"], steps["rollout"], "a slice is at least one rollout")
        self.assertEqual(run.plan({key: value for key, value in self.setup.items() if key != "restart_every"})["slice"], 16 * 1024)

    def test_random_seeds_differ_between_seeds_and_chains(self):
        seeds = [run.rng_seed(seed, chain) for seed in self.setup["seeds"] for chain in run.CHAIN_ORDER]
        self.assertEqual(len(set(seeds)), len(seeds))

    def test_default_setup(self):
        setup = self.setup
        self.assertEqual(len(setup["seeds"]), 7)
        self.assertEqual(len(setup["scene"]["objects"]), len(setup["scene"]["targets"]))
        self.assertEqual(setup["curriculum"]["test_chain"], "AGMR")
        jobs = experiment.all_jobs(setup)
        self.assertEqual(len(jobs), 7 + 2 * 3 * 7)
        self.assertEqual(len(set(jobs)), len(jobs))
        self.assertTrue(all(job[0] == "protoaction" for job in jobs[:7]), "the long curriculum runs start first")
        self.assertEqual(experiment.all_jobs(setup, [101, 102], ["ppo:AGR"]), [("ppo", "AGR", 101), ("ppo", "AGR", 102)])
        self.assertEqual(len(experiment.all_jobs(setup, None, ["scratch"])), 21)
        with self.assertRaises(SetupError):
            experiment.all_jobs(setup, None, ["ppo:AG"])

    def test_actions_of_the_evaluation(self):
        from myGym.protoaction.evaluate import action_mode
        self.assertEqual(action_mode(self.setup), "sampled")
        without = dict(self.setup, evaluation={k: v for k, v in self.setup["evaluation"].items() if k != "actions"})
        self.assertEqual(action_mode(without), "mean", "a setup written before the choice existed keeps the mean action")
        with self.assertRaises(SetupError):
            action_mode(dict(self.setup, evaluation=dict(self.setup["evaluation"], actions="best")))
        for wrong in ("best", "", None, True):
            with tempfile.TemporaryDirectory() as folder:
                path = os.path.join(folder, "setup.json")
                with open(path, "w") as f:
                    json.dump(dict({k: v for k, v in self.setup.items() if k != "path"},
                                   evaluation=dict(self.setup["evaluation"], actions=wrong)), f)
                with self.assertRaises(SetupError, msg=repr(wrong)):
                    load_setup(path)

    def test_set_value(self):
        setup = {"evaluation": {"every": 5}}
        experiment.set_value(setup, "evaluation.every=128")
        experiment.set_value(setup, 'curriculum.shares={"A": 64}')
        self.assertEqual(setup, {"evaluation": {"every": 128}, "curriculum": {"shares": {"A": 64}}})
        with self.assertRaises(SetupError):
            experiment.set_value(setup, "seeds=[1,")

    def test_arguments_of_a_chain(self):
        setup = self.setup
        for chain in ("A", "AG"):
            self.assertIsNone(chain_arguments(setup, chain, "multippo")["goal_test"], "stage chains end inside the reward")
        for chain in TASKS:
            arguments = chain_arguments(setup, chain, "multippo")
            self.assertEqual(arguments["goal_test"], setup["goal_test"])
            self.assertEqual(arguments["num_networks"], len(chain))
            self.assertIsNone(arguments["handcrafted_settings"])
            self.assertEqual(list(arguments["predicates"][0]), ["init"] + [f"subgoal{i}" for i in range(1, len(chain))] + ["goal"])
        ppo = chain_arguments(setup, "AGR", "ppo", reward_mode="handcrafted")
        self.assertEqual(ppo["handcrafted_settings"], setup["handcrafted"])
        base, other = chain_arguments(setup, "AGM", "multippo"), chain_arguments(setup, "AGR", "ppo", reward_mode="handcrafted")
        for key in ("robot", "robot_action", "max_episode_steps", "observation", "max_velocity", "max_force", "workspace"):
            self.assertEqual(base[key], other[key], f"{key} must be the same for every method and task")
        self.assertEqual(base["task_objects"], other["task_objects"])
        with self.assertRaises(Exception):
            chain_arguments(setup, "AXG", "multippo")

    def test_scene_seed_puts_the_generators_back(self):
        random.seed(3)
        np.random.seed(3)
        expected = (random.random(), float(np.random.rand()))
        random.seed(3)
        np.random.seed(3)
        drawn = []
        for _ in range(2):
            with scene_seed(1000001):
                drawn.append((random.random(), float(np.random.rand())))
        self.assertEqual(drawn[0], drawn[1])
        self.assertEqual((random.random(), float(np.random.rand())), expected)

    def test_records_of_an_interrupted_run_are_dropped(self):
        folder = tempfile.mkdtemp(prefix="protoaction_test_")
        try:
            records = run.Records(folder)
            for total, stage in ((0, 0), (64, 0), (64, 1), (128, 1), (128, 2), (192, 2)):
                records.add_evaluation({"total_steps": total, "stage_index": stage, "kind": "evaluation"}, {"chain": "AGM"}, [])
            kept = lambda: [(r["total_steps"], r["stage_index"]) for r in read_records(folder)]
            records.drop_after(128)
            self.assertEqual(kept(), [(0, 0), (64, 0), (64, 1), (128, 1), (128, 2)])
            records.drop_after(128, from_stage=2)
            self.assertEqual(kept(), [(0, 0), (64, 0), (64, 1), (128, 1)])
            self.assertEqual(len(read_records(folder, "episodes.jsonl")), 4)
            self.assertIsNone(records.read_state())
            records.write_state({"status": "running", "total_steps": 128})
            self.assertEqual(records.read_state()["total_steps"], 128)
        finally:
            shutil.rmtree(folder)


# ----------------------------------------------------------------------------- report

class Buffer(unittest.TestCase):
    """The rollout buffer of MultiPPO hands every step to the network that owned it, in every epoch."""

    @staticmethod
    def wrong_per_epoch(owners, epochs=4, batch_size=64, networks=3):
        """Fill the buffer with steps whose observation is their owner; count the samples handed to another network."""
        import gymnasium as gym
        import torch
        from myGym.stable_baselines_mygym.buffersSB3 import RolloutBuffer
        box = gym.spaces.Box(-10, 10, (1,), np.float32)
        buffer = RolloutBuffer(len(owners), box, box, device="cpu", gae_lambda=0.95, gamma=0.99, n_envs=1, num_models=networks)
        buffer.reset()
        for step, owner in enumerate(owners):
            buffer.add(np.array([[float(owner)]], dtype=np.float32), np.zeros((1, 1), np.float32), np.zeros(1), np.array([step == 0]),
                       torch.zeros(1), torch.full((1,), float(step)), np.array([owner]))
        buffer.compute_returns_and_advantage(torch.zeros(1), np.array([False]))
        counts, sizes, steps = [], [], []
        for _ in range(epochs):
            wrong, seen, got = 0, [0] * networks, []
            for data, owner in buffer.get(batch_size):
                wrong += int((data.observations.flatten().round().long() != owner).sum())
                seen[owner] += len(data.observations)
                got.extend(data.old_log_prob.flatten().tolist())
            counts.append(wrong)
            sizes.append(seen)
            steps.append(sorted(got))
        return counts, sizes, steps, buffer

    def test_every_step_goes_to_its_network_in_every_epoch(self):
        episode = [0] * 80 + [1] * 34
        rollouts = {"one episode": episode + [2] * 910,
                    "the end of one episode and the start of the next": [2] * 500 + episode + [2] * 410,
                    "four short episodes": ((episode + [2] * 140) * 4 + [0] * 8),
                    "a network without steps": [0] * 600 + [2] * 424}
        for name, owners in rollouts.items():
            with self.subTest(rollout=name):
                counts, sizes, steps, buffer = self.wrong_per_epoch(owners)
                self.assertEqual(counts, [0, 0, 0, 0])
                expected = [owners.count(network) for network in range(3)]
                self.assertEqual(sizes, [expected] * 4)
                self.assertEqual(buffer.owner_sizes, expected)
                # every step is handed out exactly once per epoch (the log probability carries its number)
                self.assertEqual(steps, [[float(step) for step in range(len(owners))]] * 4)
                # and the stored order is the order of the networks, each network's steps in the order of time
                self.assertEqual(buffer.owners.flatten().tolist(), sorted(owners))
                for network in range(3):
                    inside = buffer.log_probs.flatten()[buffer.owners.flatten() == network]
                    self.assertTrue(np.all(np.diff(inside) > 0))


class Report(unittest.TestCase):
    """Curves, tables, statistics and figures, from an experiment folder written by hand (no simulator)."""

    SEEDS = (1, 2, 3)
    FINAL = {"ppo": 20.0, "scratch": 60.0, "protoaction": 90.0}

    @classmethod
    def setUpClass(cls):
        from myGym.protoaction import report
        cls.report = report
        cls.out = tempfile.mkdtemp(prefix="protoaction_test_")
        setup = load_setup()
        setup.update(seeds=list(cls.SEEDS), rollout_steps=64, budget_per_task=256)
        setup["evaluation"].update(every=128, episodes=50, final_episodes=100)
        setup["curriculum"].update(check_every=64, shares={"A": 64, "AG": 64, "AGM": 128, "AGR": 256, "AGMR": 256})
        setup["steps"] = run.plan(setup)
        setup.pop("path", None)
        with open(os.path.join(cls.out, "setup.json"), "w") as f:
            json.dump(setup, f)
        with open(os.path.join(cls.out, "curriculum.json"), "w") as f:
            json.dump({"stages": STAGES}, f)
        for seed in cls.SEEDS:
            for method in ("ppo", "scratch"):
                for task in TASKS:
                    # success grows from 0 to the method's final value; the seed moves it a little
                    rows = [cls.record(steps, task, 0, steps, "evaluation", task, cls.FINAL[method] * steps / 256 + (seed if steps else 0))
                            for steps in (0, 128, 256)]
                    cls.write_run((method, task, seed), rows, {"status": "done", "total_steps": 256, "networks": {}})
            cls.write_run(("protoaction", None, seed), *cls.curriculum_run(seed))
        os.makedirs(os.path.join(cls.out, "final"))
        for seed in cls.SEEDS:
            entries = [dict(cls.summary(task, cls.FINAL[method] + seed), method=method, task=task, seed=seed, variant="native", label="own",
                            other_actions={"actions": "mean", "success_rate": cls.FINAL[method] - 10.0 + seed})
                       for method in cls.FINAL for task in TASKS]
            entries += [dict(cls.summary(exchange["task"], 50 + seed), method="scratch", task=exchange["task"], seed=seed,
                             variant="exchanged", label=exchange["label"]) for exchange in report.EXCHANGES]
            with open(report.final_file(cls.out, seed), "w") as f:
                json.dump({"seed": seed, "scenes": 100, "missing_runs": [], "results": entries}, f)
        cls.results = report.Results(cls.out)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.out)

    @staticmethod
    def summary(chain, success):
        return {"chain": chain, "episodes": 50, "successes": int(success / 2), "success_rate": float(success), "mean_steps": 500.0,
                "mean_steps_in_primitive": [100.0] * len(chain), "primitives_finished_pct": float(success), "mean_reward": 1.0,
                "std_reward": 0.5, "mean_position_error": 0.1, "mean_rotation_error_deg": 20.0, "complete": True}

    @classmethod
    def record(cls, total, stage, stage_index, stage_steps, kind, chain, success):
        return dict(cls.summary(chain, success), total_steps=total, stage=stage, stage_index=stage_index, stage_steps=stage_steps, kind=kind)

    @classmethod
    def curriculum_run(cls, seed):
        """
        A curriculum run written by hand. Seed 2 leaves the AGR stage as learned after 64 of its 256 steps,
        so its AGMR stage gets the 192 steps that are left; the other seeds use every stage in full.
        Success of a task: 90 % once its stage is over, before that 10 % per stage the run has reached
        (and 5 % more while its own stage is running).
        """
        lengths = {"A": 64, "AG": 64, "AGM": 128, "AGR": 64 if seed == 2 else 256, "AGMR": 448 if seed == 2 else 256}
        rows, stages, total = [], [], 0
        for index, chain in enumerate(STAGES):
            def success(task, stage_steps):
                if STAGES.index(task) < index or (task == chain and stage_steps == lengths[chain]):
                    return 90.0
                return 10.0 * index + (5 if task == chain and stage_steps else 0)
            rows += [cls.record(total, chain, index, 0, "stage_start", task, success(task, 0)) for task in TASKS]
            start = total
            for stage_steps in range(64, lengths[chain] + 1, 64):
                total += 64
                if total % 128 == 0 or stage_steps % 128 == 0:
                    rows += [cls.record(total, chain, index, stage_steps, "evaluation", task, success(task, stage_steps)) for task in TASKS]
            rows += [cls.record(total, chain, index, lengths[chain], "stage_end", task, success(task, lengths[chain])) for task in TASKS]
            stages.append({"chain": chain, "start_steps": start, "end_steps": total, "steps": lengths[chain], "budget": lengths[chain],
                           "left_by": "success" if (seed == 2 and chain == "AGR") else "budget"})
        return rows, {"status": "done", "total_steps": 768, "stage_steps": lengths["AGMR"], "stages": stages, "networks": {}}

    @classmethod
    def write_run(cls, job, rows, state):
        folder = run.run_folder(cls.out, *job)
        os.makedirs(folder)
        with open(os.path.join(folder, "evaluations.jsonl"), "w") as f:
            f.writelines(json.dumps(row) + "\n" for row in rows)
        with open(os.path.join(folder, "state.json"), "w") as f:
            json.dump(dict(state, updated="2026-01-01 00:00:00"), f)

    def test_step_axes_of_the_three_methods(self):
        results = self.results
        self.assertEqual(results.first_task, "AGM")
        for method in ("ppo", "scratch"):
            points = results.task_points(method, "AGR", 1)
            self.assertEqual(sorted(points), [0, 128, 256])
            self.assertEqual(points[256]["success_rate"], self.FINAL[method] + 1)
        # ProtoAction, first task: all steps of the curriculum, with the stages A and AG before it
        first = results.task_points("protoaction", "AGM", 1)
        self.assertEqual(sorted(first), [0, 128, 256])
        self.assertEqual([first[steps]["stage"] for steps in sorted(first)], ["A", "AG", "AGM"])
        # ProtoAction, later tasks: steps of their own stage, starting from the networks trained before
        later = results.task_points("protoaction", "AGR", 1)
        self.assertEqual(sorted(later), [0, 128, 256])
        self.assertTrue(all(record["stage"] == "AGR" for record in later.values()))
        self.assertEqual(later[0]["kind"], "stage_start")
        self.assertEqual(later[0]["success_rate"], 30.0)

    def test_a_stage_left_early_keeps_its_result(self):
        points = self.results.task_points("protoaction", "AGR", 2)       # left as learned after 64 steps
        self.assertEqual(sorted(points), [0, 64, 128, 256])
        self.assertEqual([points[steps]["success_rate"] for steps in (0, 64, 128, 256)], [30.0, 90.0, 90.0, 90.0])
        self.assertEqual([bool(points[steps].get("carried")) for steps in (0, 64, 128, 256)], [False, False, True, True])
        self.assertEqual([steps for steps, _ in self.results.task_curve("protoaction", "AGR")], [0, 128, 256], "curves use the evaluation steps")
        longer = self.results.task_points("protoaction", "AGMR", 2)      # the unused steps moved on to this stage
        self.assertEqual(max(longer), 448)
        self.assertEqual(sorted(steps for steps in longer if steps % 128 == 0), [0, 128, 256, 384])

    def test_battery_puts_the_tasks_one_after_another(self):
        results = self.results
        points = results.battery_points("ppo", 1)
        self.assertEqual(sorted(points), list(range(0, 769, 128)))
        self.assertEqual(points[0], {"AGM": 0.0, "AGR": 0.0, "AGMR": 0.0})
        self.assertEqual(points[256], {"AGM": 21.0, "AGR": 0.0, "AGMR": 0.0})          # AGM trained, the others not started
        self.assertEqual(points[384], {"AGM": 21.0, "AGR": 11.0, "AGMR": 0.0})
        self.assertEqual(points[768], {"AGM": 21.0, "AGR": 21.0, "AGMR": 21.0})
        curriculum = results.battery_points("protoaction", 1)
        self.assertEqual(sorted(curriculum), list(range(0, 769, 128)))
        self.assertEqual(curriculum[768], {"AGM": 90.0, "AGR": 90.0, "AGMR": 90.0})
        self.assertEqual(results.steps_until_learned("protoaction", 1), 768)
        self.assertIsNone(results.steps_until_learned("ppo", 1))
        curve = dict(results.battery_curve("scratch"))
        self.assertEqual(len(curve[768]), len(self.SEEDS))
        self.assertAlmostEqual(float(np.mean(curve[768])), 62.0)

    def test_statistics(self):
        report = self.report
        for given, expected in (([0.01, 0.04, 0.03], [0.03, 0.06, 0.06]), ([0.5, 0.01], [0.5, 0.02]), ([0.9, 0.8, 0.7], [1.0, 1.0, 1.0])):
            np.testing.assert_allclose(report.holm(given), expected)
        self.assertIsNone(report.compare([1.0], [2.0, 3.0]))
        self.assertEqual(report.compare([5.0, 5.0], [5.0, 5.0])[1], 1.0)
        u, p = report.compare([91, 92, 93, 94, 95, 96, 97], [21, 22, 23, 24, 25, 26, 27])
        self.assertEqual(u, 49.0)
        self.assertAlmostEqual(p, 2 / 3432, places=6)      # the smallest p seven seeds against seven can give

    def test_status_and_report(self):
        report = self.report
        output, saved = io.StringIO(), sys.stdout
        sys.stdout = output
        try:
            self.assertEqual(experiment.main(["status", "--out", self.out]), 0)
            self.assertEqual(experiment.main(["report", "--out", self.out, "--no-mygym-plots"]), 0)
        finally:
            sys.stdout = saved
        text = output.getvalue()
        self.assertIn("| MultiPPO ProtoAction | curriculum | 3/3 | 0 | 0 |", text)
        self.assertIn("| 2 | 64 | 64 | 128 | 64* | 448 | 768 |", text)                  # seed 2 left AGR early
        written = open(os.path.join(self.out, "report", "report.md")).read()
        self.assertIn("| PPO classical | 22.0 ± 1.0 | 22.0 ± 1.0 | 22.0 ± 1.0 | 22.0 ± 1.0 | not reached (0 of 3 seeds) | 3 | 3 |", written)
        self.assertIn("| MultiPPO from scratch | 62.0 ± 1.0 | 62.0 ± 1.0 | 62.0 ± 1.0 | 62.0 ± 1.0 | not reached (0 of 3 seeds) | 10 | 0 |", written)
        self.assertIn("| MultiPPO ProtoAction | **92.0 ± 1.0** | **92.0 ± 1.0** | **92.0 ± 1.0** | **92.0 ± 1.0** |", written)
        self.assertIn("(3 of 3 seeds) | 4 | 0 |", written)
        self.assertIn("| AGM | A, G from the AGR run; M from the AGM run | no | 52.0 ± 1.0 (n=3) |", written)
        self.assertIn("| AGMR | A, G, M from the AGM run; R from the AGR run | no | 52.0 ± 1.0 (n=3) |", written)
        self.assertIn("before any training on it:** 40.0 ± 0.0 %", written)
        self.assertIn("Evaluation episodes act with actions sampled from the policy", written)
        self.assertIn("with **mean actions** instead", written)
        self.assertIn("| PPO classical | 12.0 ± 1.0 | 12.0 ± 1.0 | 12.0 ± 1.0 | 12.0 ± 1.0 |", written)
        self.assertIn("| MultiPPO ProtoAction | 82.0 ± 1.0 | 82.0 ± 1.0 | 82.0 ± 1.0 | 82.0 ± 1.0 |", written)
        self.assertNotIn("Not final", written)
        self.assertIn("| 2 | 22 | 22 | 22 | 62 | 62 | 62 | 92 | 92 | 92 |", written)        # every seed of Table 1
        for name in ("figure1_learning_curves.png", "figure2_steps_per_protoaction.png"):
            self.assertGreater(os.path.getsize(os.path.join(self.out, "report", name)), 20000)

    def test_overview_of_the_pictures_of_mygym(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.image as mpimg
        folder = os.path.join(self.out, "pictures")
        os.makedirs(folder, exist_ok=True)
        pictures = []
        for method, algo in (("ppo", "ppo"), ("scratch", "multippo"), ("protoaction", "multippo")):
            for task in TASKS:
                for kind in ("goals", "train"):
                    if (method, task, kind) == ("scratch", "AGR", "train"):
                        continue                                                    # a missing picture leaves its place empty
                    path = os.path.join(folder, f"{method}_g1_{task}_{algo}_{kind}.png")
                    mpimg.imsave(path, np.full((30, 40, 3), 0.5))
                    pictures.append(path)
        written = self.report.overview_of_pictures(pictures, folder)
        self.assertEqual([os.path.basename(path) for path in written],
                         ["visualize_results_goals_overview.png", "visualize_results_train_overview.png"])
        for path in written:
            self.assertGreater(os.path.getsize(path), 20000)
        self.assertEqual(self.report.overview_of_pictures([], folder), [])

    def test_export_in_the_format_of_mygym(self):
        folder = os.path.join(self.out, "export")
        written = self.report.export_for_visualize_results(self.results, folder)
        self.assertEqual(len(written), 9)
        with open(os.path.join(folder, "protoaction", "AGR", "seed_1", "evaluation_results.json"), "r") as f:
            evaluations = json.load(f)
        self.assertEqual(list(evaluations), ["evaluation_after_0_steps", "evaluation_after_128_steps", "evaluation_after_256_steps"])
        first = evaluations["evaluation_after_0_steps"]
        self.assertEqual(list(first)[:6], ["episode", "n_eval_episodes", "success_episodes_num", "success_rate", "mean_distance_error", "mean_steps_num"])
        self.assertEqual(list(first)[-3:], ["mean subgoals finished", "mean subgoal reward", "mean subgoal steps"])
        self.assertEqual(first["mean subgoal steps"], "[100.00 100.00 100.00]")
        with open(os.path.join(folder, "ppo", "AGR", "seed_1", "train.json"), "r") as f:
            arguments = json.load(f)
        self.assertEqual((arguments["task_type"], arguments["algo"], arguments["robot"]), ("AGR", "ppo", "g1"))


# ----------------------------------------------------------------------------- scenes

class Scenes(unittest.TestCase):
    """How scenes are drawn and stored (one environment, the robot is not moved)."""

    @classmethod
    def setUpClass(cls):
        cls.setup = load_setup()
        cls.env = make_env(chain_arguments(cls.setup, "AGMR", "multippo"))
        cls.folder = tempfile.mkdtemp(prefix="protoaction_test_")

    @classmethod
    def tearDownClass(cls):
        with quiet():
            cls.env.close()
        shutil.rmtree(cls.folder)

    def draw(self, seed):
        from myGym.protoaction.scenes import draw_scene
        draw_scene(self.env, seed)
        return scene_of(self.env)

    def test_object_and_target_go_together(self):
        import pybullet
        scene_setup = self.setup["scene"]
        limits = np.array(scene_setup["target_rot_range_deg"]) + 1e-3
        area, target_area = scene_setup["object_area"], scene_setup["target_area"]
        seen, turned = set(), 0
        for seed in range(40):
            scene = self.draw(seed)
            goal = self.env.unwrapped.task_objects["goal_state"]
            target_model = os.path.splitext(os.path.basename(goal.urdf_path))[0]
            index = scene_setup["objects"].index(scene["object"])
            self.assertEqual(target_model, scene_setup["targets"][index], "the target is the see-through copy of the object")
            seen.add(scene["object"])
            x, y, z = scene["target_pose"][:3]
            self.assertTrue(target_area[0] - 1e-6 <= x <= target_area[1] + 1e-6 and target_area[2] - 1e-6 <= y <= target_area[3] + 1e-6,
                            f"target at {x}, {y} outside its area")
            self.assertGreater(z, 0.1, "the target is in the air")
            ox, oy = scene["object_pose"][:2]
            self.assertTrue(area[0] - 0.03 <= ox <= area[1] + 0.03 and area[2] - 0.03 <= oy <= area[3] + 0.03,
                            f"object at {ox}, {oy} outside its area")
            euler = np.abs(np.degrees(pybullet.getEulerFromQuaternion(scene["target_pose"][3:])))
            self.assertTrue((euler <= limits).all(), f"target turned by {euler}, more than {limits}")
            turned += bool(euler.max() > 5)
        self.assertEqual(seen, set(scene_setup["objects"]), "every object of the setup is drawn")
        self.assertGreater(turned, 30, "targets have random orientations")

    def test_a_seed_gives_the_same_scene_in_every_chain(self):
        reference = None
        for chain in ("A", "AG", "AGM", "AGR", "AGMR"):
            set_chain(self.env, self.setup, chain)
            scene = self.draw(1000123)
            self.assertEqual(self.env.unwrapped.task_type, chain)
            reference = reference or scene
            self.assertEqual(scene["object"], reference["object"])
            np.testing.assert_allclose(scene["object_pose"], reference["object_pose"], atol=1e-5)
            np.testing.assert_allclose(scene["target_pose"], reference["target_pose"], atol=1e-6)
        self.assertNotEqual(self.draw(1000124)["target_pose"], reference["target_pose"])

    def test_drawing_a_scene_leaves_the_generators_alone(self):
        random.seed(11)
        np.random.seed(11)
        before = (random.getstate(), np.random.get_state()[1].tolist())
        self.draw(1000200)
        self.assertEqual((random.getstate(), np.random.get_state()[1].tolist()), before)

    def test_stored_scenes(self):
        from myGym.protoaction import scenes
        set_chain(self.env, self.setup, "AGR")
        record = scenes.build_scene_list(self.setup, "AGR", 3, 1000300, self.folder, env=self.env)
        self.assertEqual([scene["seed"] for scene in record["scenes"]], [1000300, 1000301, 1000302])
        stored = scenes.load_scene_list(self.folder, "AGR", 2)
        self.assertEqual(stored, record["scenes"][:2])
        with self.assertRaises(scenes.SceneError):
            scenes.load_scene_list(self.folder, "AGR", 4)
        with self.assertRaises(scenes.SceneError):
            scenes.load_scene_list(self.folder, "AGM")
        scenes.draw_scene(self.env, stored[0]["seed"])
        scenes.check_scene(self.env, stored[0])            # the scene comes out as stored
        with self.assertRaises(scenes.SceneError):
            scenes.check_scene(self.env, stored[1])


# ----------------------------------------------------------------------------- scripted controller

class Controller(unittest.TestCase):
    """The chains solved by the scripted controller: grasping, carrying and turning work in the simulator."""

    @classmethod
    def setUpClass(cls):
        from myGym.protoaction.controller import CONTROL_MODE
        cls.setup = load_setup()
        cls.mode = CONTROL_MODE
        cls.env = make_env(chain_arguments(cls.setup, "AGMR", "multippo", robot_action=CONTROL_MODE))

    @classmethod
    def tearDownClass(cls):
        with quiet():
            cls.env.close()

    def episode(self, env, seed):
        from myGym.protoaction.controller import run_episode
        with scene_seed(seed):
            return run_episode(env)

    def test_turning_chains_are_solved_and_the_object_really_turns(self):
        task = self.env.unwrapped.task
        for chain in ("AGR", "AGMR"):
            set_chain(self.env, self.setup, chain)
            results = [self.episode(self.env, seed) for seed in range(201, 207)]
            solved = [result for result in results if result["success"]]
            self.assertGreaterEqual(len(solved), 5, f"{chain}: {len(solved)} of 6 scenes solved")
            turns = []
            for result in solved:
                self.assertLessEqual(result["position_error"], self.setup["goal_test"]["position"])
                self.assertLessEqual(result["rotation_error_deg"], self.setup["goal_test"]["orientation_deg"])
                self.assertEqual(result["primitives_reached"], len(chain))
                scene = result["scene"]
                turns.append(np.degrees(2 * task.calc_rot_quat(scene["object_pose"], scene["target_pose"])))
            # the scenes ask for real turns, so success means the held object followed the gripper
            self.assertGreater(max(turns), 25, f"{chain}: turns asked for were {turns}")
            self.assertGreater(np.mean(turns), self.setup["goal_test"]["orientation_deg"])

    def test_approach_ends_within_the_gripper_at_distance(self):
        from myGym.protoaction.controller import scripted_action
        inner = self.env.unwrapped
        self.assertEqual(inner.gripper_at_distance, self.setup["gripper_at_distance"])
        set_chain(self.env, self.setup, "AG")

        def distance_when_approach_ends(seed):
            with scene_seed(seed), quiet():
                self.env.reset()
                for _ in range(200):
                    _, _, terminated, truncated, info = self.env.step(scripted_action(self.env))
                    if inner.reward.owner == 1 or terminated or truncated:
                        break
            self.assertEqual(inner.reward.owner, 1, "the chain went on to Grasp")
            observation = info["o"]
            return float(np.linalg.norm(np.array(observation["additional_obs"]["endeff_6D"][:3]) - np.array(observation["actual_state"][:3])))

        try:
            with_setup = [distance_when_approach_ends(seed) for seed in (201, 202, 203)]
            inner.gripper_at_distance = None   # the simulator's own distance: 2 cm
            without = [distance_when_approach_ends(seed) for seed in (201, 202, 203)]
        finally:
            inner.gripper_at_distance = self.setup["gripper_at_distance"]
        for far, near in zip(with_setup, without):
            self.assertLess(near, 0.02)
            self.assertLess(far, self.setup["gripper_at_distance"])
            self.assertGreater(far, near, "with the distance of the setup the chain goes on earlier")
        self.assertGreater(max(with_setup), 0.02)

    def test_carrying_alone_does_not_turn_the_object_to_the_target(self):
        set_chain(self.env, self.setup, "AGM")
        results = [self.episode(self.env, seed) for seed in range(201, 205)]
        self.assertEqual(sum(result["success"] for result in results), 4)
        self.assertGreater(max(result["rotation_error_deg"] for result in results), self.setup["goal_test"]["orientation_deg"],
                           "AGM succeeds by position; the target's orientation is left to chains with Rotate")

    def test_rotation_stage_measures_the_turn_from_its_start(self):
        from myGym.protoaction.controller import scripted_action
        set_chain(self.env, self.setup, "AGR")
        unwrapped = self.env.unwrapped
        with scene_seed(203), quiet():
            self.env.reset()
            steps_in_rotate, scale = 0, None
            for _ in range(unwrapped.max_episode_steps):
                owner = unwrapped.reward.owner
                _, _, terminated, truncated, info = self.env.step(scripted_action(self.env))
                if owner == 2:
                    steps_in_rotate += 1
                    scale = scale or unwrapped.reward.max_rot_dist
                if terminated or truncated:
                    break
        self.assertFalse(info["f"])
        self.assertGreater(steps_in_rotate, 1, "the rotate stage must not count as done at its first step")
        self.assertGreater(scale, 0.02, "the scale of the rotate stage is the turn that is left when it starts")

    def reward_trace(self, chain, seed):
        """
        One episode of the scripted controller. For every step: the stage it belonged to, what the
        reward reported, and how far the object was from the target after it.
        """
        from myGym.protoaction.controller import scripted_action
        set_chain(self.env, self.setup, chain)
        unwrapped = self.env.unwrapped
        rows = []
        with scene_seed(seed), quiet():
            self.env.reset()
            for _ in range(unwrapped.max_episode_steps):
                owner = unwrapped.reward.owner
                _, reward, terminated, truncated, info = self.env.step(scripted_action(self.env))
                actual, goal = info["o"]["actual_state"], info["o"]["goal_state"]
                rows.append({"owner": owner, "reward": reward, "result": dict(unwrapped.reward.last_result),
                             "position": unwrapped.task.calc_distance(actual, goal),
                             "rotation_deg": float(np.degrees(2 * unwrapped.task.calc_rot_quat(actual, goal)))})
                if terminated or truncated:
                    break
        return rows, bool(terminated)

    def test_rotate_is_done_at_the_tolerances_of_the_goal_test(self):
        tolerance = self.setup["goal_test"]
        for chain in ("AGR", "AGMR"):
            rows, success = self.reward_trace(chain, 203)
            turning = [row for row in rows if row["owner"] == len(chain) - 1]
            self.assertTrue(success)
            self.assertGreater(len(turning), 3)
            for row in turning:
                within = row["position"] <= tolerance["position"] and row["rotation_deg"] <= tolerance["orientation_deg"]
                self.assertEqual(bool(row["result"]["arm_solved"]), within,
                                 "Rotate is done exactly when the object is within both tolerances")
            self.assertTrue(turning[-1]["result"]["arm_solved"])
            self.assertFalse(any(row["result"]["arm_solved"] for row in turning[:-1]))

    def test_rotate_reward_counts_in_tolerances_costs_the_error_and_pays_one_bonus(self):
        from myGym.envs.rewards import Rewarder
        tolerance = self.setup["goal_test"]
        settings = Rewarder(self.env.unwrapped, self.env.unwrapped.task, "relative.json").protorewards_config["rotate"]
        self.assertGreater(settings["error_cost"], 0)
        self.assertGreater(settings["goal_bonus"], 0)

        def error(row):   # in tolerances: 1 of position + 1 of orientation at the edge of the goal test
            return row["position"] / tolerance["position"] + row["rotation_deg"] / tolerance["orientation_deg"]

        for chain in ("AGR", "AGMR"):
            rows, success = self.reward_trace(chain, 204)
            first = next(index for index, row in enumerate(rows) if row["owner"] == len(chain) - 1)
            turning = rows[first:]
            self.assertTrue(success)
            for row in turning:
                self.assertAlmostEqual(row["result"]["arm_error_cost"], -settings["error_cost"] * error(row), places=6)
            # the progress adds up to the error Rotate took over (after the step that switched to it)
            # minus the error it ends with: its first step is rewarded for its own change only
            progress = sum(row["result"]["arm_relative_reward"] for row in turning)
            self.assertAlmostEqual(progress, error(rows[first - 1]) - error(turning[-1]), places=6)
            self.assertLess(abs(turning[0]["result"]["arm_relative_reward"]), 1.0)
            self.assertEqual([row["result"]["arm_goal_bonus"] for row in turning],
                             [0.0] * (len(turning) - 1) + [float(settings["goal_bonus"])])
            for row in rows[:first]:
                self.assertEqual((row["result"]["arm_error_cost"], row["result"]["arm_goal_bonus"]), (0.0, 0.0),
                                 "the other protorewards have no tolerance: no cost, no bonus")

    def test_every_stage_starts_from_the_state_it_takes_over(self):
        """
        Move measures the object to the target, Grasp before it the gripper to the object. The first
        step of Move used to be charged the difference of the two, about the whole way to the target.
        """
        rows, success = self.reward_trace("AGM", 203)
        self.assertTrue(success)
        first = next(index for index, row in enumerate(rows) if row["owner"] == 2)
        carrying = rows[first:]
        self.assertGreater(rows[first - 1]["position"], 0.1, "the target is not next to the object")
        self.assertAlmostEqual(carrying[0]["result"]["arm_relative_reward"], rows[first - 1]["position"] - carrying[0]["position"], places=6)
        self.assertLess(abs(carrying[0]["result"]["arm_relative_reward"]), 0.05)
        self.assertAlmostEqual(sum(row["result"]["arm_relative_reward"] for row in carrying),
                               rows[first - 1]["position"] - carrying[-1]["position"], places=6)
        # Move names no tolerance: it is done at 85 % of the way, as before
        threshold = self.env.unwrapped.reward.solved_threshold
        for row in carrying:
            self.assertEqual(bool(row["result"]["arm_solved"]), row["result"]["arm_progress"] >= threshold)

    def test_tolerances_of_a_protoreward(self):
        import math
        from myGym.envs.rewards import Rewarder
        set_chain(self.env, self.setup, "AGR")
        unwrapped = self.env.unwrapped
        reward, task = unwrapped.reward, unwrapped.task
        own = {"position": 0.5, "orientation_deg": 90}
        object_to_goal = (["actual_state"], ["goal_state"])
        self.assertEqual(task.goal_test, {"position": 0.05, "orientation_deg": 12.0})
        self.assertEqual(reward.stage_tolerance(own, True, *object_to_goal), (0.05, math.radians(12) / 2),
                         "object to target: the numbers of the task's goal test")
        self.assertEqual(reward.stage_tolerance(own, False, *object_to_goal), (0.05, None))
        self.assertEqual(reward.stage_tolerance(own, True, ["additional_obs", "endeff_6D"], ["actual_state"]), (0.5, math.radians(90) / 2),
                         "another pair of states: the numbers of the protoreward file")
        goal_test, task.goal_test = task.goal_test, None
        try:
            self.assertEqual(reward.stage_tolerance(own, True, *object_to_goal), (0.5, math.radians(90) / 2), "no goal test")
        finally:
            task.goal_test = goal_test
        # every protoreward file of myGym loads; files that cannot be used are refused with the reason
        folder = os.path.dirname(sys.modules[Rewarder.__module__].__file__)
        files = [name for name in sorted(os.listdir(folder)) if name.endswith(".json")
                 and "approach" in json.load(open(os.path.join(folder, name)))]
        self.assertIn("relative.json", files)
        for name in files:
            Rewarder(unwrapped, task, name)
        with open(os.path.join(folder, "relative.json")) as f:
            good = json.load(f)
        self.assertEqual(good["rotate"]["tolerance"], {"position": 0.05, "orientation_deg": 12})
        self.assertNotIn("tolerance", good["move"])
        wrong = {"a turning protoreward without orientation": ("rotate", {"tolerance": {"position": 0.05}}),
                 "a tolerance of zero": ("rotate", {"tolerance": {"position": 0, "orientation_deg": 12}}),
                 "a cost without tolerance": ("move", {"error_cost": 0.01}),
                 "a bonus without tolerance": ("move", {"goal_bonus": 1})}
        with tempfile.TemporaryDirectory() as tmp:
            for reason, (name, change) in wrong.items():
                changed = copy.deepcopy(good)
                changed[name].update(change)
                path = os.path.join(tmp, "protorewards.json")
                with open(path, "w") as f:
                    json.dump(changed, f)
                with self.assertRaises(ValueError, msg=reason):
                    Rewarder(unwrapped, task, path)
            changed = copy.deepcopy(good)
            changed["move"]["tolerance"] = {"position": 0.03}      # allowed: Move needs no orientation
            with open(path, "w") as f:
                json.dump(changed, f)
            Rewarder(unwrapped, task, path)

    def test_oraculum_commands_the_orientation_while_turning(self):
        """
        test.py -ct oraculum drives the robot to the goal position of the active protoaction. In a
        turning protoaction it must command the target's orientation too, or no chain with Rotate
        can pass the check; elsewhere its actions stay position and gripper.
        """
        from myGym import oraculum
        unwrapped = self.env.unwrapped
        gripper = unwrapped.robot.gjoints_num
        oracle = oraculum.Oraculum(self.env, None, self.mode, None, None)
        for chain, turning in (("AGR", True), ("AGMR", True), ("AGM", False)):
            set_chain(self.env, self.setup, chain)
            solved = 0
            for seed in (203, 204, 205):
                with scene_seed(seed), quiet():
                    _, info = self.env.reset()
                    action, lengths = None, set()
                    for t in range(unwrapped.max_episode_steps):
                        action = oracle.perform_oraculum_task(t, self.env, action, info)
                        if t > 0:
                            self.assertEqual(len(action), (7 if unwrapped.reward.params["rot"] else 3) + gripper)
                            lengths.add(len(action))
                        _, _, terminated, truncated, info = self.env.step(action)
                        if terminated or truncated:
                            break
                solved += bool(terminated)
                self.assertEqual(lengths, {3 + gripper, 7 + gripper} if turning else {3 + gripper})
            self.assertGreaterEqual(solved, 2, f"{chain}: the oraculum solved {solved} of 3 scenes")

    def test_chains_are_solvable_and_repeatable_with_joint_control(self):
        """
        The learners act by joint control. The motion of the scripted controller, repeated with joint
        control, must solve the scene too, and the same actions must give the very same episode:
        in an environment that was switched from another chain, in a fresh one, and when repeated.
        (The scripted controller itself is not exactly repeatable: its inverse kinematics for a
        commanded orientation depends on more than the state of the simulator.)
        """
        set_chain(self.env, self.setup, "AGR")
        motions = {seed: scripted_motion(self.env, seed) for seed in (301, 302, 303)}
        self.assertTrue(all(success for _, success in motions.values()))
        switched = make_env(chain_arguments(self.setup, "AGMR", "multippo"))
        fresh = make_env(chain_arguments(self.setup, "AGR", "multippo"))
        try:
            set_chain(switched, self.setup, "AGM")
            replay_with_joint_control(switched, 303, motions[303][0], self.setup)     # leave another chain's state behind
            set_chain(switched, self.setup, "AGR")
            for seed in (301, 302):
                motion = motions[seed][0]
                first = replay_with_joint_control(switched, seed, motion, self.setup)
                again = replay_with_joint_control(switched, seed, motion, self.setup)
                reference = replay_with_joint_control(fresh, seed, motion, self.setup)
                self.assertTrue(first["success"], "the chain is solvable in the action space of the learners")
                for other in (again, reference):
                    self.assertEqual((first["success"], first["steps"]), (other["success"], other["steps"]))
                    self.assertEqual(float(np.abs(first["poses"] - other["poses"]).max()), 0.0)
        finally:
            with quiet():
                switched.close()
                fresh.close()

    def test_handcrafted_reward_in_the_simulator(self):
        from myGym.protoaction.controller import scripted_action
        env = make_env(chain_arguments(self.setup, "AGMR", "ppo", reward_mode="handcrafted", robot_action=self.mode))
        try:
            unwrapped = env.unwrapped
            with self.assertRaises(ValueError):
                unwrapped.set_task_chain("AGM")              # this reward is written for one task
            reward_function = unwrapped.handcrafted_reward
            with scene_seed(202), quiet():
                observation, _ = env.reset()
                start = reward_function.prev_potential
                total, held = 0.0, False
                for _ in range(unwrapped.max_episode_steps):
                    _, reward, terminated, truncated, info = env.step(scripted_action(env))
                    total += reward
                    held = held or reward_function.last_terms["grasp"] == 1.0
                    if terminated or truncated:
                        break
            self.assertFalse(info["f"], "the scripted controller solves the scene under the hand-crafted reward too")
            self.assertTrue(held)
            self.assertAlmostEqual(total, reward_function.prev_potential - start + reward_function.weights["success"], places=6)
            self.assertGreater(total, reward_function.weights["success"], "progress towards the goal is rewarded")
        finally:
            with quiet():
                env.close()


# ----------------------------------------------------------------------------- networks

class Networks(unittest.TestCase):
    """Networks: freezing, assembling a chain from trained ones, storing, loading, evaluating."""

    @classmethod
    def setUpClass(cls):
        from myGym.protoaction import models, scenes
        cls.models = models
        cls.setup = load_setup()
        cls.setup["simulator"]["max_episode_steps"] = 60
        cls.folder = tempfile.mkdtemp(prefix="protoaction_test_")
        cls.env = make_env(chain_arguments(cls.setup, "AG", "multippo"), monitor_dir=cls.folder)
        cls.model = models.new_model("multippo", cls.env, "AG", 1, cls.folder, 64)
        cls.scenes = scenes.build_scene_list(cls.setup, "AG", 2, 1000400, cls.folder, env=cls.env.env)["scenes"]

    @classmethod
    def tearDownClass(cls):
        with quiet():
            cls.env.close()
        shutil.rmtree(cls.folder)

    def test_1_frozen_networks_are_not_trained(self):
        policies = self.models.policies_of(self.model, "AG")
        self.assertEqual(list(policies), ["approach", "grasp"])
        before = parameters(policies["approach"])
        self.model.frozen_models = frozenset({0})
        run.learn(self.model, 128)                       # untrained networks stay in the first primitive
        self.assertTrue(same(before, parameters(policies["approach"])), "a frozen network changed")
        self.model.frozen_models = frozenset()
        run.learn(self.model, 128)
        self.assertFalse(same(before, parameters(policies["approach"])), "a network that is not frozen must train")
        self.assertEqual(self.model.num_timesteps, 256)

    def test_2_stored_networks_load_into_other_policies(self):
        policies = self.models.policies_of(self.model, "AG")
        files = self.models.save_networks(self.model, "AG", self.folder, 256)
        self.assertEqual(sorted(files), ["approach", "grasp"])
        for name, path in files.items():
            self.assertTrue(os.path.isfile(path), path)
            copy = self.models.new_policy(policies[name])
            self.assertFalse(same(parameters(copy), parameters(policies[name])))
            self.models.load_network(copy, path)
            self.assertTrue(same(parameters(copy), parameters(policies[name])))
            self.assertEqual(str(copy.optimizer.state_dict()["state"]), str(policies[name].optimizer.state_dict()["state"]))
        with self.assertRaises(self.models.NetworkError):
            self.models.load_network(policies["grasp"], os.path.join(self.folder, "nowhere.zip"))

    def test_3_a_chain_is_assembled_from_given_networks(self):
        library = dict(self.models.policies_of(self.model, "AG"))
        set_chain(self.env, self.setup, "AGM")
        longer = self.models.new_model("multippo", self.env, "AGM", 2, self.folder, 64)
        library["move"] = self.models.policies_of(longer, "AGM")["move"]
        self.models.use_policies(longer, "AGM", library)
        assembled = self.models.policies_of(longer, "AGM")
        self.assertIs(assembled["approach"], library["approach"])
        self.assertIs(assembled["grasp"], library["grasp"])
        before = parameters(library["approach"])
        run.continue_training(longer)
        run.learn(longer, 64)
        self.assertFalse(same(before, parameters(library["approach"])), "the assembled model trains the very networks it was given")
        set_chain(self.env, self.setup, "AG")

    def test_4_evaluation_repeats_and_does_not_disturb_training(self):
        from myGym.protoaction.evaluate import evaluate
        policies = self.models.policies_of(self.model, "AG")
        inner = self.env.env
        random.seed(5)
        np.random.seed(5)
        before = (random.getstate(), np.random.get_state()[1].tolist())
        first, first_episodes = evaluate(policies, "AG", inner, self.scenes)
        second, second_episodes = evaluate(policies, "AG", inner, self.scenes)
        self.assertEqual((random.getstate(), np.random.get_state()[1].tolist()), before, "evaluation must not move the generators")
        self.assertEqual(first_episodes, second_episodes, "the same networks on the same scenes give the same episodes")
        self.assertEqual(first, second)
        self.assertEqual(first["episodes"], 2)
        self.assertTrue(first["complete"])
        self.assertEqual(len(first["mean_steps_in_primitive"]), 2)
        for episode in first_episodes:
            self.assertEqual(sum(episode["steps_in_primitive"]), episode["steps"])
            self.assertLessEqual(episode["steps"], 60)
        if first["successes"] == 0:
            early, episodes = evaluate(policies, "AG", inner, self.scenes, stop_below=80)
            self.assertFalse(early["complete"])
            self.assertEqual((len(episodes), early["success_rate_at_most"]), (1, 50.0))
        # actions sampled from the policy: seeded by the scene, so they repeat too, and no generator is moved
        import torch
        self.assertEqual(first["actions"], "mean")
        torch.manual_seed(7)
        torch_before = torch.get_rng_state()
        sampled, sampled_episodes = evaluate(policies, "AG", inner, self.scenes, actions="sampled")
        again, again_episodes = evaluate(policies, "AG", inner, list(reversed(self.scenes)), actions="sampled")
        self.assertTrue(bool((torch.get_rng_state() == torch_before).all()), "evaluation must not move the generator training samples from")
        self.assertEqual((random.getstate(), np.random.get_state()[1].tolist()), before)
        self.assertEqual(sampled["actions"], "sampled")
        self.assertEqual(sampled_episodes, list(reversed(again_episodes)), "an episode depends on its scene only, not on what ran before")
        self.assertNotEqual([episode["reward"] for episode in sampled_episodes], [episode["reward"] for episode in first_episodes],
                            "sampled actions are not the mean action")
        with self.assertRaises(ValueError):
            evaluate(policies, "AG", inner, self.scenes, actions="best")
        run.continue_training(self.model)
        run.learn(self.model, 64)                        # training goes on in the same environment


# ----------------------------------------------------------------------------- runs

class TinyExperiment(unittest.TestCase):
    """Base of the groups that train: a prepared experiment of a few hundred steps."""

    @classmethod
    def setUpClass(cls):
        cls.out, cls.own = tiny_experiment()
        cls.setup = load_setup(os.path.join(cls.out, "setup.json"))
        cls.steps = run.plan(cls.setup)

    @classmethod
    def tearDownClass(cls):
        if cls.own:
            shutil.rmtree(cls.out)

    def expected_curriculum_records(self):
        """What a curriculum run that leaves every stage by its budget has to record, in order."""
        check, every, shares = self.steps["check"], self.steps["every"], self.steps["shares"]
        records, total = [], 0
        for index, chain in enumerate(STAGES):
            records += [(total, index, "stage_start", task) for task in TASKS]
            for stage_steps in range(check, shares[chain] + 1, check):
                total += check
                on_grid = total % every == 0 or stage_steps % every == 0
                if on_grid:
                    records += [(total, index, "evaluation", task) for task in TASKS]
                if index < len(STAGES) - 1 and not (on_grid and chain in TASKS):
                    records.append((total, index, "stage_check", chain))
                if stage_steps == shares[chain]:
                    records += [(total, index, "stage_end", task) for task in TASKS]
                    if chain not in TASKS:
                        records.append((total, index, "stage_end", chain))      # the stage's own chain, in full
        return records

    def check_curriculum_run(self, seed):
        folder = run.run_folder(self.out, "protoaction", None, seed)
        state = run.Records(folder).read_state()
        self.assertEqual(state["status"], "done")
        self.assertEqual(state["total_steps"], self.steps["total"])
        self.assertEqual([stage["chain"] for stage in state["stages"]], STAGES)
        self.assertEqual([stage["steps"] for stage in state["stages"]], [self.steps["shares"][chain] for chain in STAGES])
        self.assertEqual({stage["left_by"] for stage in state["stages"]}, {"budget"})
        self.assertTrue(all(0 <= stage["success_rate"] <= 100 for stage in state["stages"]))
        records = [(r["total_steps"], r["stage_index"], r["kind"], r["chain"]) for r in read_records(folder)]
        self.assertEqual(records, self.expected_curriculum_records())
        episodes = read_records(folder, "episodes.jsonl")
        self.assertEqual(len(episodes), len(records))
        self.assertEqual(sorted(state["networks"]), ["approach", "grasp", "move", "rotate"])
        for name, path in state["networks"].items():
            self.assertTrue(os.path.isfile(path), path)
            self.assertIn(f"steps_{self.steps['total']}.zip", path)
        for name in ("approach", "grasp", "move", "rotate"):
            self.assertTrue(os.path.isfile(os.path.join(folder, "final", name, "best_model.zip")))
        self.assertTrue(os.path.isfile(os.path.join(folder, "final", "train.json")))
        return state

    def run_curriculum_with_interruptions(self, seed, interruptions):
        for method, at_call, after in interruptions:
            with interrupt(method, at_call, after):
                with self.assertRaises(Interrupted):
                    run.train_protoaction(self.setup, self.out, seed)
        with quiet():
            run.train_protoaction(self.setup, self.out, seed)
        log = open(os.path.join(run.run_folder(self.out, "protoaction", None, seed), "progress.log")).read()
        self.assertEqual(log.count("Going on from"), len(interruptions))
        return self.check_curriculum_run(seed)


class SingleRun(TinyExperiment):
    """Preparation, a run of each single-task method, an interrupted run, the launcher and the status table."""

    def test_1_prepared_experiment(self):
        self.assertEqual(self.steps, self.setup["steps"])
        self.assertEqual((self.steps["rollout"], self.steps["check"], self.steps["every"], self.steps["budget"]), (64, 64, 128, 256))
        with open(os.path.join(self.out, "curriculum.json"), "r") as f:
            found = json.load(f)
        self.assertEqual(found["stages"], STAGES)
        self.assertEqual(found["symbolic"], ["A", "AG", "AGM", "AGR"])
        self.assertEqual(found["generated"], 84)
        from myGym.protoaction.scenes import load_scene_list
        lists = {chain: load_scene_list(os.path.join(self.out, "scenes"), chain, 2) for chain in STAGES}
        seeds = [scene["seed"] for scenes in lists.values() for scene in scenes]
        self.assertEqual(len(set(seeds)), len(seeds), "every chain has its own scenes")
        with quiet():
            self.assertEqual(experiment.main(["prepare", "--out", self.out] + TINY), 1, "a prepared setup is never changed")

    def test_2_ppo_run_interrupted_before_its_state_is_stored(self):
        seed = 1
        with interrupt("save_rng", 2):
            with self.assertRaises(Interrupted):
                run.train_single(self.setup, self.out, "ppo", "AGR", seed)
        folder = run.run_folder(self.out, "ppo", "AGR", seed)
        self.assertEqual([r["total_steps"] for r in read_records(folder)], [0, 128], "the evaluation was recorded, the state was not")
        self.assertEqual(run.Records(folder).read_state()["total_steps"], 0)
        with quiet():
            run.train_single(self.setup, self.out, "ppo", "AGR", seed)
        state = run.Records(folder).read_state()
        self.assertEqual((state["status"], state["total_steps"]), ("done", 256))
        records = read_records(folder)
        self.assertEqual([(r["total_steps"], r["chain"], r["kind"]) for r in records], [(step, "AGR", "evaluation") for step in (0, 128, 256)])
        self.assertTrue(all(r["episodes"] == 2 and r["complete"] for r in records))
        for step in (0, 128, 256):
            self.assertTrue(os.path.isfile(os.path.join(folder, f"steps_{step}.zip")))
        self.assertTrue(os.path.isfile(os.path.join(folder, "final", "best_model.zip")))
        self.assertTrue(os.path.isfile(os.path.join(folder, "monitor.csv")))
        with quiet():
            run.train_single(self.setup, self.out, "ppo", "AGR", seed)          # a finished run is left alone
        self.assertEqual(len(read_records(folder)), 3)

    def test_3_scratch_run_interrupted_after_its_state_is_stored(self):
        seed = 1
        with interrupt("write_state", 2, after=True):
            with self.assertRaises(Interrupted):
                run.train_single(self.setup, self.out, "scratch", "AGMR", seed)
        folder = run.run_folder(self.out, "scratch", "AGMR", seed)
        self.assertEqual(run.Records(folder).read_state()["total_steps"], 128)
        with quiet():
            run.train_single(self.setup, self.out, "scratch", "AGMR", seed)
        self.assertEqual([r["total_steps"] for r in read_records(folder)], [0, 128, 256])
        for name in ("approach", "grasp", "move", "rotate"):
            self.assertTrue(os.path.isfile(os.path.join(folder, name, "steps_256.zip")))
            self.assertTrue(os.path.isfile(os.path.join(folder, "final", name, "best_model.zip")))

    def test_4_launcher_and_status(self):
        # A limit of 1 MB makes every run stop wherever it can: after the evaluations at 0 and 128
        # steps and between the slices at 64 and 192. The launcher has to start it again each time.
        self.assertEqual(self.steps["slice"], 64)
        with quiet():
            code = experiment.main(["launch", "--out", self.out, "--only", "ppo:AGM", "--only", "scratch:AGM", "--jobs", "2",
                                    "--poll", "1", "--restart-above-mb", "1", "--retries", "0"])
        self.assertEqual(code, 0)
        other = copy_of_experiment(self.out)
        try:
            for method in ("ppo", "scratch"):
                folder = run.run_folder(self.out, method, "AGM", 1)
                state = run.Records(folder).read_state()
                self.assertEqual((state["status"], state["total_steps"]), ("done", 256))
                self.assertGreater(state["memory_mb"], 100)
                self.assertEqual([r["total_steps"] for r in read_records(folder)], [0, 128, 256])
                log = open(os.path.join(folder, "progress.log")).read()
                self.assertEqual([line.split("Going on from ")[1].split()[0] for line in log.splitlines() if "Going on from" in line],
                                 ["0", "64", "128", "192"])
                # the same run trained in one go gives the very same evaluations and networks
                with quiet():
                    run.train_single(self.setup, other, method, "AGM", 1)
                assert_same_run(self, folder, run.run_folder(other, method, "AGM", 1))
        finally:
            shutil.rmtree(other)
        launcher_log = open(os.path.join(self.out, "launcher.log")).read()
        self.assertEqual(launcher_log.count("stopped to free memory"), 8)
        self.assertIn("Launcher done: 2 of 2 runs finished", launcher_log)

    def test_5_a_run_is_never_trained_twice_at_once(self):
        folder = run.run_folder(self.out, "ppo", "AGMR", 1)
        self.assertFalse(run.is_locked(folder))
        lock = run.lock_run(folder)
        try:
            self.assertTrue(run.is_locked(folder))
            self.assertIsNone(run.lock_run(folder))
            with quiet():
                code = run.main(["--out", self.out, "--method", "ppo", "--task", "AGMR", "--seed", "1"])
            self.assertEqual(code, run.EXIT_LOCKED)
            self.assertIsNone(run.Records(folder).read_state(), "the second process must not touch the run")
        finally:
            lock.close()
        self.assertFalse(run.is_locked(folder))
        output, saved = io.StringIO(), sys.stdout
        sys.stdout = output
        try:
            self.assertEqual(experiment.main(["status", "--out", self.out]), 0)
        finally:
            sys.stdout = saved
        text = output.getvalue()
        for expected in ("PPO classical", "MultiPPO from scratch", "MultiPPO ProtoAction", "**AGM**"):
            self.assertIn(expected, text)
        self.assertTrue(os.path.isfile(os.path.join(self.out, "status.md")))


class Curriculum(TinyExperiment):
    """A whole curriculum run without interruption."""

    def test_run_follows_the_plan(self):
        with quiet():
            run.train_protoaction(self.setup, self.out, 1)
        state = self.check_curriculum_run(1)
        self.assertEqual([stage["start_steps"] for stage in state["stages"]], [0, 64, 128, 256, 512])
        folder = run.run_folder(self.out, "protoaction", None, 1)
        log = open(os.path.join(folder, "progress.log")).read()
        self.assertIn("Stage 4/5 AGR: budget 256 steps; new: rotate; frozen: approach, grasp", log)
        self.assertIn("Stage 5/5 AGMR: budget 256 steps; new: none; frozen: none", log)
        self.assertTrue(os.path.isfile(os.path.join(folder, "initial", "rotate", "steps_0.zip")), "the random networks of step 0 are kept")
        # the networks of a stage are stored under their own names, also at the steps where all tasks are evaluated
        for step in (320, 384, 448, 512):
            self.assertTrue(os.path.isfile(os.path.join(folder, "stage_4_AGR", "rotate", f"steps_{step}.zip")), step)
        self.assertFalse(os.path.isdir(os.path.join(folder, "stage_4_AGR", "move")), "a network was stored under another one's name")


class ResumeStored(TinyExperiment):
    """A curriculum run killed right after its state was stored: between two stages, then inside a stage."""

    def test_run_goes_on_where_it_stopped(self):
        self.run_curriculum_with_interruptions(2, [("write_state", 3, True), ("write_state", 4, True)])


class ResumeAhead(TinyExperiment):
    """A curriculum run killed when its records were ahead of its stored state: at a stage start, then at a stage check."""

    def test_records_ahead_of_the_state_are_redone(self):
        self.run_curriculum_with_interruptions(3, [("save_rng", 5, False), ("save_rng", 2, False)])


class Final(TinyExperiment):
    """Every run of one seed through the launcher, then the final evaluation with the exchange test, and the report."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.folder = copy_of_experiment(cls.out)         # the other groups train in the shared folder

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.folder)
        super().tearDownClass()

    def test_final_evaluation_and_report(self):
        from myGym.protoaction import report
        output, saved = io.StringIO(), sys.stdout
        sys.stdout = output
        try:
            self.assertEqual(experiment.main(["launch", "--out", self.folder, "--jobs", "4", "--poll", "1"]), 0)
            self.assertEqual(experiment.main(["final", "--out", self.folder, "--jobs", "1"]), 0)
            self.assertEqual(experiment.main(["report", "--out", self.folder, "--no-mygym-plots"]), 0)
        finally:
            sys.stdout = saved
        with open(report.final_file(self.folder, 1), "r") as f:
            final = json.load(f)
        self.assertEqual(final["missing_runs"], [])
        found = {(entry["method"], entry["task"], entry["variant"]): entry for entry in final["results"]}
        self.assertEqual(len(found), len(final["results"]))
        self.assertEqual(sorted(found), sorted([(method, task, "native") for method in ("ppo", "scratch", "protoaction") for task in TASKS]
                                               + [("scratch", exchange["task"], "exchanged") for exchange in report.EXCHANGES]))
        for key, entry in found.items():
            self.assertEqual((entry["actions"], entry["episodes"], len(entry["episode_records"])), ("sampled", 2, 2), key)
            self.assertEqual("other_actions" in entry, key[2] == "native", key)
            if key[2] == "native":
                self.assertEqual((entry["other_actions"]["actions"], entry["other_actions"]["episodes"]), ("mean", 2), key)
            for path in entry["networks"].values():
                self.assertTrue(os.path.isfile(os.path.join(self.folder, path)), path)
        # The final evaluation runs in another process and another environment than the training did.
        # With the same networks, scenes and way of acting it has to see the same episodes as the
        # run's own last evaluation (rewards aside for classical PPO: it trained on its own reward).
        for method, task in [(method, task) for method in ("ppo", "scratch") for task in TASKS] + [("protoaction", TASKS[-1])]:
            folder = run.run_folder(self.folder, method, None if method == "protoaction" else task, 1)
            last = [record for record in read_records(folder) if record["chain"] == task][-1]
            self.assertEqual(last["total_steps"], self.steps["total"] if method == "protoaction" else self.steps["budget"])
            entry = found[(method, task, "native")]
            for key in ("successes", "mean_steps", "mean_steps_in_primitive", "primitives_finished_pct", "mean_position_error",
                        "mean_rotation_error_deg") + (() if method == "ppo" else ("mean_reward",)):
                self.assertEqual(entry[key], last[key], f"{method} {task}: {key}")
        written = open(os.path.join(self.folder, "report", "report.md")).read()
        self.assertNotIn("Not final", written)
        self.assertNotIn("has not been run yet", written)
        self.assertIn("## Table 1. Success at equal budget", written)
        self.assertIn("with **mean actions** instead", written)
        self.assertIn("## Table 2. Exchanging ProtoAction networks", written)
        for name in ("figure1_learning_curves.png", "figure2_steps_per_protoaction.png"):
            self.assertGreater(os.path.getsize(os.path.join(self.folder, "report", name)), 20000)


class RotatePose(TinyExperiment):
    """Rotate with pose steps: the action, the last ProtoAction behind other networks, and runs of the module."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from myGym.protoaction.rotate_pose import PoseSteps
        cls.full = load_setup()
        cls.env = make_env(chain_arguments(cls.full, "AGR", "multippo"))
        cls.robot = cls.env.unwrapped.robot
        cls.pose = PoseSteps(cls.env)
        cls.joints, cls.fingers = cls.robot.joints_num, cls.robot.gjoints_num

    @classmethod
    def tearDownClass(cls):
        with quiet():
            cls.env.close()
        super().tearDownClass()

    def command(self, numbers, steps=20):
        """Give the same pose step `steps` times in the scene 301. Returns (shift of the gripper in metres, its turn as a rotation vector)."""
        from scipy.spatial.transform import Rotation
        with scene_seed(301), quiet():
            self.env.reset()
            position, orientation = np.array(self.robot.get_position()), Rotation.from_quat(self.robot.get_orientation())
            for _ in range(steps):
                self.env.step(self.pose.motors(np.array(list(numbers) + [-1.0] * self.fingers)))
            return (np.array(self.robot.get_position()) - position,
                    (Rotation.from_quat(self.robot.get_orientation()) * orientation.inv()).as_rotvec())

    def test_1_numbers_of_the_action(self):
        self.assertEqual(self.pose.numbers, 6 + self.fingers)
        self.assertEqual(self.pose.action_space().shape, (6 + self.fingers,))
        with scene_seed(301), quiet():
            self.env.reset()
        low, high = self.env.action_space.low, self.env.action_space.high
        still = self.pose.motors(np.zeros(self.pose.numbers))
        self.assertEqual(still.shape, self.env.action_space.shape)
        simulator = self.full["simulator"]
        self.assertTrue(np.all(still[self.joints:2 * self.joints] == simulator["max_velocity"][1]))
        self.assertTrue(np.all(still[2 * self.joints:3 * self.joints] == simulator["max_force"][1]))
        opened = self.pose.motors(np.array([0.0] * 6 + [-1.0] * self.fingers))[3 * self.joints:]
        closed = self.pose.motors(np.array([0.0] * 6 + [1.0] * self.fingers))[3 * self.joints:]
        self.assertTrue(np.allclose(opened, low[3 * self.joints:]) and np.allclose(closed, high[3 * self.joints:]))
        # numbers beyond -1 and 1 count as -1 and 1
        self.assertTrue(np.allclose(self.pose.motors(np.full(self.pose.numbers, 7.0)), self.pose.motors(np.ones(self.pose.numbers))))
        position, _ = self.pose.gripper_pose_after(np.array([1.0, -1.0, 0.5] + [0.0] * (3 + self.fingers)))
        self.assertTrue(np.allclose(position - np.array(self.robot.get_position()), [0.01, -0.01, 0.005]))

    def test_2_pose_steps_move_the_gripper_the_commanded_way(self):
        shift, _ = self.command([1, 0, 0, 0, 0, 0])
        self.assertGreater(shift[0], 0.10, "20 steps of 1 cm along x")
        self.assertEqual(int(np.argmax(np.abs(shift))), 0)
        shift, _ = self.command([0, 0, 1, 0, 0, 0])
        self.assertGreater(shift[2], 0.10, "20 steps of 1 cm upwards")
        self.assertEqual(int(np.argmax(np.abs(shift))), 2)
        _, turn = self.command([0, 0, 0, 0, 0, 1])
        self.assertGreater(turn[2], 0.5, "20 steps of 0.05 rad about the vertical axis")
        self.assertEqual(int(np.argmax(np.abs(turn))), 2)

    def test_3_rotate_is_solved_through_pose_steps_behind_other_networks(self):
        """
        Approach and Grasp act in the action of the stored networks (here by inverse kinematics), then
        a controller that only follows the errors of the object solves Rotate through pose steps.
        """
        from scipy.spatial.transform import Rotation
        from myGym.protoaction.rotate_pose import PoseStepPolicy, PoseSteps, last_protoaction_env
        sim, robot, pose = self.env.unwrapped, self.robot, self.pose

        class ByInverseKinematics:
            def predict(self, observation, deterministic=False):
                reward = sim.reward
                params = reward.protoreward_params(reward.network_names[reward.owner])
                joints = robot._calculate_joint_poses(list(reward.last_result["goal_state"][:3]))
                return np.concatenate([joints, pose.fast, pose.strong, robot.gripper_dict[params["gripper"]]]), None

        class FollowTheErrors:
            def predict(self, observation, deterministic=False):
                seen = sim._observation
                actual, goal = np.array(seen["actual_state"], dtype=float), np.array(seen["goal_state"], dtype=float)
                turn = (Rotation.from_quat(goal[3:7]) * Rotation.from_quat(actual[3:7]).inv()).as_rotvec()
                closed = np.array(robot.gripper_dict["close"], dtype=float)
                fingers = 2.0 * (closed - pose.gripper_low) / (pose.gripper_high - pose.gripper_low) - 1.0
                return np.concatenate([np.clip(0.5 * (goal[:3] - actual[:3]) / pose.shift, -1, 1), np.clip(0.5 * turn / pose.turn, -1, 1), fingers]), None

        before = ByInverseKinematics()
        stage = last_protoaction_env(self.env, "AGR", {"approach": before, "grasp": before}, pose)
        controller = FollowTheErrors()
        self.assertEqual(stage.action_space.shape, (pose.numbers,))
        for count, seed in enumerate((301, 302, 303), start=1):
            with scene_seed(seed):
                observation, _ = stage.reset()
            self.assertEqual(sim.reward.current_network, 2, "Rotate is in charge after the reset")
            self.assertEqual(len(observation), self.env.observation_space.shape[0])
            start = np.degrees(2 * sim.task.calc_rot_quat(sim._observation["goal_state"], sim._observation["actual_state"]))
            terminated = truncated = False
            while not (terminated or truncated):
                observation, reward, terminated, truncated, info = stage.step(controller.predict(observation)[0])
            self.assertTrue(terminated and not info["f"], f"scene {seed}")
            self.assertGreater(start, self.full["goal_test"]["orientation_deg"], "the object had to be turned")
            self.assertEqual((stage.episodes, stage.solved, stage.not_handed_over), (count, count, 0))
        self.assertGreater(stage.steps_before, 0)
        self.assertLess(stage.steps_own, 3 * 100, "three scenes in fewer than 100 steps of Rotate each")
        # in a chain, the network of pose steps gives the action of the motors
        with scene_seed(301), quiet():
            observation, _ = stage.reset()
        chained = PoseStepPolicy(controller, pose)
        self.assertTrue(np.allclose(chained.predict(observation)[0], pose.motors(controller.predict(observation)[0])))
        # with the errors in the observation: the way to the goal in the world's frame, then in the gripper's
        wide = PoseSteps(self.env, errors=True)
        seen = sim._observation
        added = wide.observation(observation)[len(observation):]
        self.assertEqual(wide.observation_space(self.env.observation_space).shape[0], len(observation) + 12)
        self.assertTrue(np.allclose(added[:3], np.array(seen["goal_state"][:3]) - np.array(seen["actual_state"][:3]), atol=1e-6))
        self.assertAlmostEqual(float(np.linalg.norm(added[3:6])), 2 * sim.task.calc_rot_quat(seen["goal_state"], seen["actual_state"]), places=4)
        for world, own in ((added[:3], added[6:9]), (added[3:6], added[9:12])):
            self.assertAlmostEqual(float(np.linalg.norm(world)), float(np.linalg.norm(own)), places=5)

    def module(self, out, *more):
        environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        return subprocess.run([sys.executable, "-m", "myGym.protoaction.rotate_pose", "--experiment", self.out, "--seed", "1", "--chain", "A",
                               "--out", out, *more], cwd=common.PROJECT_ROOT, env=environment, capture_output=True, text=True)

    def test_4_runs_of_the_module(self):
        """
        The module on the chain A of the tiny experiment (no network acts before Approach, so nothing
        stored is needed): its records, a run that starts itself again after every slice, and a run
        that starts from a stored network.
        """
        from myGym.protoaction import rotate_pose
        self.assertEqual((self.steps["rollout"], self.steps["slice"], self.steps["every"], self.steps["budget"]), (64, 64, 128, 256))
        folder = tempfile.mkdtemp(prefix="protoaction_test_")
        try:
            straight, restarted, continued = (os.path.join(folder, name) for name in ("straight", "restarted", "continued"))
            done = self.module(straight)
            self.assertEqual(done.returncode, 0, done.stderr[-3000:])
            state = run.Records(straight).read_state()
            self.assertEqual((state["status"], state["simulator_steps"], state["learner_steps"], state["steps_before"]), ("done", 256, 256, 0))
            records = read_records(straight)
            self.assertEqual([(r["total_steps"], r["kind"], r["chain"], r["actions"], r["goal"], r["goal_test"]) for r in records],
                             [(steps, "evaluation", "A", "sampled", "setup", None) for steps in (0, 128, 256)]
                             + [(256, "final", "A", mode, "setup", None) for mode in ("sampled", "mean")])
            self.assertTrue(all(r["episodes"] == 2 and r["complete"] for r in records))
            self.assertEqual(len(read_records(straight, "episodes.jsonl")), len(records))
            for name in ("approach/steps_128.zip", "approach/steps_256.zip", "approach/final.zip", "checkpoint.zip", "final.json", "monitor.csv"):
                self.assertTrue(os.path.isfile(os.path.join(straight, name)), name)
            with open(os.path.join(straight, "final.json"), "r") as f:
                final = json.load(f)
            self.assertEqual(sorted(final["results"]["A"]["setup"]), ["mean", "sampled"])
            self.assertEqual(self.module(straight).returncode, 0)                 # a finished run is left alone
            self.assertEqual(len(read_records(straight)), len(records))
            self.assertEqual(self.module(straight, "--noise", "0.5").returncode, 2, "a run is not continued with other settings")

            done = self.module(restarted, "--restart-above-mb", "1")
            self.assertEqual(done.returncode, 0, done.stderr[-3000:])
            log = open(os.path.join(restarted, "progress.log")).read()
            self.assertEqual([line.split("Going on from ")[1].split()[0] for line in log.splitlines() if "Going on from" in line], ["64", "128", "192"])
            self.assertEqual(run.Records(restarted).read_state()["restarts"], 3)
            # The same evaluations are made at the same steps. Their numbers are not compared: the inverse
            # kinematics of the simulator depends on what the process did before, so a run that was started
            # again does not move exactly as one that was not (two runs started again the same way do).
            again = read_records(restarted)
            self.assertEqual([(r["total_steps"], r["simulator_steps"], r["kind"], r["actions"]) for r in again],
                             [(r["total_steps"], r["simulator_steps"], r["kind"], r["actions"]) for r in records])
            self.assertEqual(again[0]["mean_reward"], records[0]["mean_reward"], "before the first restart the two runs are the same")
            self.assertTrue(os.path.isfile(os.path.join(restarted, "approach", "final.zip")))

            done = self.module(continued, "--start-from", os.path.join(straight, "approach", "final.zip"), "--budget", "128")
            self.assertEqual(done.returncode, 0, done.stderr[-3000:])
            start = read_records(continued)[0]
            self.assertEqual(start["total_steps"], 0)
            for key in ("successes", "mean_reward", "mean_position_error", "mean_steps"):
                self.assertEqual(start[key], records[3][key], f"{key}: the run starts with the stored network")
            with self.assertRaises(rotate_pose.NetworkError):
                rotate_pose.stored_networks(self.out, 99, ["approach"])
        finally:
            shutil.rmtree(folder)

    def test_5_curriculum_goes_on_with_pose_steps(self):
        """
        The curriculum run of a seed, taken up at its AGR stage with Rotate trained through pose
        steps: the same records at the same steps as the curriculum run itself writes, the stages
        before copied from it, and the report takes the new run as the ProtoAction method.
        """
        from myGym.protoaction import report, rotate_pose
        out = copy_of_experiment(self.out)
        environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        command = [sys.executable, "-m", "myGym.protoaction.rotate_pose", "--experiment", out, "--seed", "1", "--curriculum", "--errors"]
        try:
            missing = subprocess.run(command, cwd=common.PROJECT_ROOT, env=environment, capture_output=True, text=True)
            self.assertNotEqual(missing.returncode, 0)
            self.assertIn("There is no curriculum run", missing.stderr)
            with quiet():
                run.train_protoaction(self.setup, out, 1)
            before = read_records(run.run_folder(out, "protoaction", None, 1))
            done = subprocess.run(command, cwd=common.PROJECT_ROOT, env=environment, capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stderr[-3000:])
            folder = rotate_pose.curriculum_folder(out, 1)
            records = read_records(folder)
            self.assertEqual([(r["total_steps"], r["stage_index"], r["kind"], r["chain"]) for r in records], self.expected_curriculum_records())
            self.assertEqual([r for r in records if r["stage_index"] < 3], [r for r in before if r["stage_index"] < 3])
            self.assertEqual(len(read_records(folder, "episodes.jsonl")), len(records))
            state = run.Records(folder).read_state()
            self.assertEqual((state["status"], state["method"], state["total_steps"]), ("done", "protoaction_pose", self.steps["total"]))
            self.assertEqual([(stage["chain"], stage["start_steps"], stage["steps"]) for stage in state["stages"]],
                             [(chain, start, self.steps["shares"][chain]) for chain, start in zip(STAGES, [0, 64, 128, 256, 512])])
            # the networks of this tiny curriculum hardly ever hand over to Rotate: the steps are spent all the same
            self.assertGreaterEqual(state["simulator_steps"], state["total_steps"])
            self.assertEqual(state["simulator_steps"], 256 + state["learner_steps"] + state["steps_before"])
            self.assertEqual(state["episodes"] == 0, state["learner_steps"] == 0)
            self.assertGreater(state["not_handed_over"], 0)
            for name in ("approach", "grasp", "move"):
                self.assertTrue(os.path.isfile(state["networks"][name]) and state["networks"][name].startswith(folder), name)
            # the looser goal test: the tasks with Rotate at the start and end of both stages and at every second evaluation of the run
            loose = read_records(folder, "evaluations_loose.jsonl")
            self.assertEqual({r["chain"] for r in loose}, {"AGR", "AGMR"})
            self.assertEqual(sorted({(r["total_steps"], r["kind"]) for r in loose}),
                             [(256, "stage_start"), (512, "evaluation"), (512, "stage_end"), (512, "stage_start"), (768, "evaluation"), (768, "stage_end")])
            self.assertTrue(all(r["goal_test"] == rotate_pose.LOOSE_GOAL for r in loose))
            final = report.read_json(os.path.join(folder, "final.json"))
            self.assertEqual(sorted({(r["task"], r["goal"], r["actions"]) for r in final["results"]}),
                             sorted((task, goal, mode) for task in TASKS for goal in ("setup", "loose") for mode in ("sampled", "mean")))
            self.assertTrue(os.path.isfile(final["networks"]["rotate"]))

            results = report.Results(out)
            self.assertEqual(results.curriculum, "protoaction_pose")
            self.assertEqual(results.state(("protoaction", None, 1))["method"], "protoaction_pose")
            self.assertEqual(sorted(results.task_points("protoaction", "AGMR", 1)), [0, 128, 256])
            self.assertEqual(report.Results(out, curriculum="protoaction").state(("protoaction", None, 1))["method"], "protoaction")
            finals = report.read_finals(results)
            for task in TASKS:
                entry = finals[("protoaction", task, "native", "the networks at the end of the curriculum")][1]
                expected = next(r for r in final["results"] if (r["task"], r["goal"], r["actions"]) == (task, "setup", self.setup["evaluation"]["actions"]))
                self.assertEqual(entry["success_rate"], expected["success_rate"])
                self.assertIn("other_actions", entry)

            # the graphs of the report for some tasks and methods only, in folders of their own
            from myGym.protoaction import rotate_report
            with quiet():
                self.assertEqual(rotate_report.main(["graphs", "--out", out, "--no-mygym-plots"]), 0)
                self.assertEqual(rotate_report.main(["graphs", "--out", out, "--no-mygym-plots", "--tasks", "AGMR", "--methods", "ppo,protoaction"]), 0)
                self.assertEqual(rotate_report.main(["graphs", "--out", out, "--tasks", "XYZ"]), 2)
            for name in ("agr_agmr", "agmr_with_ppo"):
                for file in ("figure1_learning_curves.png", "figure2_steps_per_protoaction.png", "graphs.md"):
                    self.assertGreater(os.path.getsize(os.path.join(out, "report", name, file)), 500, (name, file))
            with open(os.path.join(out, "report", "agr_agmr", "graphs.md"), "r") as f:
                text = f.read()
            self.assertIn("| MultiPPO ProtoAction |", text)
            self.assertIn("**AGMR**", text)
            self.assertNotIn("PPO classical", text)
            self.assertNotIn("**AGM**", text)
            # the final evaluation of seed 1: at the goal test of the setup, and with --both-goals at the looser one too
            with quiet():
                self.assertEqual(rotate_report.main(["graphs", "--out", out, "--no-mygym-plots", "--both-goals", "--name", "both"]), 0)
            for name, goals in (("agr_agmr", ("setup",)), ("both", ("setup", "loose"))):
                with open(os.path.join(out, "report", name, "graphs.md"), "r") as f:
                    shown = next(line for line in f.read().splitlines() if line.startswith("| 1 |"))
                self.assertEqual([float(cell) for cell in shown.split("|")[2:-1]],
                                 [next(r["success_rate"] for r in final["results"] if (r["task"], r["goal"], r["actions"]) ==
                                       (task, goal, self.setup["evaluation"]["actions"])) for task in ("AGR", "AGMR") for goal in goals], name)

            # the same graphs against the steps since the new training started (here step 256 of the run)
            new = rotate_report.NewTraining(out)
            own = {r["total_steps"]: r for r in records if r["chain"] == "AGMR" and r["stage_index"] >= 3 and r["kind"] != "stage_check"}
            self.assertEqual(sorted(new.task_points("protoaction", "AGMR", 1)), [0, 128, 256])
            self.assertEqual({steps: point["success_rate"] for steps, point in new.task_points("protoaction", "AGMR", 1).items()},
                             {steps: own[256 + steps]["success_rate"] for steps in (0, 128, 256)})
            self.assertEqual(sorted(new.battery_points("protoaction", 1)), [0, 128, 256])
            self.assertEqual(new.interpolated(["AGR", "AGMR"]), [])
            self.assertEqual(new.task_points("ppo", "AGR", 1), results.task_points("ppo", "AGR", 1))
            mixed = rotate_report.NewTraining.between({"success_rate": 0.0, "episodes": 2, "mean_steps_in_primitive": [10.0, 30.0], "mean_reward": None},
                                                      {"success_rate": 100.0, "episodes": 2, "mean_steps_in_primitive": [20.0, 10.0], "mean_reward": 4.0}, 0.25)
            self.assertEqual((mixed["success_rate"], mixed["episodes"], mixed["mean_steps_in_primitive"], mixed["mean_reward"], mixed["interpolated"]),
                             (25.0, 2, [12.5, 25.0], 4.0, True))
            with quiet():
                self.assertEqual(rotate_report.main(["graphs", "--out", out, "--no-mygym-plots", "--new-training", "--name", "first_steps"]), 0)
                self.assertEqual(rotate_report.main(["graphs", "--out", out, "--new-training", "--methods", "ppo,protoaction"]), 2)
            with open(os.path.join(out, "report", "first_steps", "graphs.md"), "r") as f:
                text = f.read()
            self.assertIn("## After", text)
            self.assertNotIn("interpolated", text)
            self.assertGreater(os.path.getsize(os.path.join(out, "report", "first_steps", "figure1_learning_curves.png")), 500)
            # evaluations of stored networks made after the run count where the run has none; between evaluations a value is interpolated
            with open(os.path.join(folder, rotate_report.LATER_FILE), "w") as f:
                for task in TASKS:
                    f.write(json.dumps(dict(own[384], chain=task, total_steps=320, success_rate=100.0, later=True)) + "\n")
                    f.write(json.dumps(dict(own[384], chain=task, total_steps=384, success_rate=-1.0, later=True)) + "\n")     # the run has this step
            later = rotate_report.NewTraining(out)
            self.assertEqual([steps for steps, _ in later.measured(1)["AGR"]], [0, 64, 128, 256, 384, 512])
            self.assertEqual(later.task_points("protoaction", "AGMR", 1)[128]["success_rate"], own[384]["success_rate"])
            later.steps = dict(later.steps, every=96)
            point = later.task_points("protoaction", "AGMR", 1)[96]
            self.assertTrue(point["interpolated"])
            self.assertAlmostEqual(point["success_rate"], 100.0 + 0.5 * (own[384]["success_rate"] - 100.0))
            self.assertEqual(later.interpolated(["AGMR"]), [1])
            os.remove(os.path.join(folder, rotate_report.LATER_FILE))

            again = subprocess.run(command, cwd=common.PROJECT_ROOT, env=environment, capture_output=True, text=True)
            self.assertEqual(again.returncode, 0, again.stderr[-3000:])
            self.assertIn("The run is done", again.stdout)
            self.assertEqual(read_records(folder), records)
            other = subprocess.run(command + ["--turn", "0.1"], cwd=common.PROJECT_ROOT, env=environment, capture_output=True, text=True)
            self.assertEqual(other.returncode, 2, "a run is not continued with other settings")
        finally:
            shutil.rmtree(out)


class Restarts(unittest.TestCase):
    """
    A curriculum run that is stopped and started again between slices and after a stage check gives
    the very same evaluations and networks as one trained in one go. The experiment here has
    rollouts of 32 steps, so that a stage check every 64 steps has a slice boundary inside.
    """

    @classmethod
    def setUpClass(cls):
        cls.out = tempfile.mkdtemp(prefix="protoaction_test_")
        with quiet():
            code = experiment.main(["prepare", "--out", cls.out] + TINY + ["--set", "rollout_steps=32", "--set", "restart_every=32"])
        assert code == 0, "the tiny experiment could not be prepared"
        cls.other = copy_of_experiment(cls.out)
        cls.setup = load_setup(os.path.join(cls.out, "setup.json"))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.out)
        shutil.rmtree(cls.other)

    def test_restarted_curriculum_run_gives_the_same_result(self):
        steps = run.plan(self.setup)
        self.assertEqual((steps["rollout"], steps["slice"], steps["check"], steps["every"]), (32, 32, 64, 128))
        with quiet():
            run.train_protoaction(self.setup, self.out, 1)
        # 32: inside the first stage check of A; 288: inside a check of AGR, where two networks are
        # frozen; 384: after an evaluation of all tasks; 544: inside a check of the last stage
        stops = [32, 288, 384, 544]
        with restart_at(stops):
            for _ in stops:
                with self.assertRaises(run.Restart):
                    with quiet():
                        run.train_protoaction(self.setup, self.other, 1)
            with quiet():
                run.train_protoaction(self.setup, self.other, 1)
        first, second = (run.run_folder(folder, "protoaction", None, 1) for folder in (self.out, self.other))
        log = open(os.path.join(second, "progress.log")).read()
        self.assertEqual([line.split("Going on from ")[1].split()[0] for line in log.splitlines() if "Going on from" in line],
                         [str(stop) for stop in stops])
        for stage, stop in (("stage_1_A", 32), ("stage_4_AGR", 288), ("stage_5_AGMR", 544)):
            self.assertTrue(os.path.isfile(os.path.join(second, stage, "restart", "approach", f"steps_{stop}.zip")))
        states = [run.Records(folder).read_state() for folder in (first, second)]
        self.assertEqual(states[0]["status"], "done")
        self.assertEqual(states[0]["stages"], states[1]["stages"])
        assert_same_run(self, first, second)


# ----------------------------------------------------------------------------- runner

def run_groups_here(names):
    suite = unittest.TestSuite()
    for name in names:
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(globals()[name]))
    result = unittest.TextTestRunner(verbosity=1, stream=sys.stderr).run(suite)
    return 0 if result.wasSuccessful() else 1


def run_groups_in_parallel(names):
    started = time.time()
    shared = None
    environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    if any(issubclass(globals()[name], TinyExperiment) for name in names):
        shared = tempfile.mkdtemp(prefix="protoaction_test_")
        prepared = subprocess.run([sys.executable, "-m", "myGym.protoaction.experiment", "prepare", "--out", shared] + TINY,
                                  cwd=common.PROJECT_ROOT, env=environment, capture_output=True, text=True)
        if prepared.returncode != 0:
            print(prepared.stdout[-3000:], prepared.stderr[-3000:])
            print("FAILED: the tiny experiment could not be prepared")
            return 1
        environment[SHARED_EXPERIMENT] = shared
    processes = {name: subprocess.Popen([sys.executable, os.path.abspath(__file__), "--serial", name], cwd=common.PROJECT_ROOT,
                                        env=environment, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
                 for name in names}
    failed = []
    for name, process in processes.items():
        _, errors = process.communicate()
        verdict = [line for line in errors.splitlines() if line.startswith(("Ran ", "OK", "FAILED"))]
        print(f"{name:13s} {' - '.join(verdict) or 'no result'}")
        if process.returncode != 0:
            failed.append(name)
            print(errors[-6000:])
    if shared:
        shutil.rmtree(shared)
    print(f"{'FAILED: ' + ', '.join(failed) if failed else 'All groups passed'} ({time.time() - started:.0f} s)")
    return 1 if failed else 0


def main():
    arguments = sys.argv[1:]
    serial = "--serial" in arguments
    names = [argument for argument in arguments if not argument.startswith("--")] or list(GROUPS)
    unknown = [name for name in names if name not in GROUPS]
    if unknown:
        print(f"Unknown group(s): {', '.join(unknown)}. Groups: {', '.join(GROUPS)}")
        return 2
    os.chdir(common.PROJECT_ROOT)
    return run_groups_here(names) if serial or len(names) == 1 else run_groups_in_parallel(names)


if __name__ == "__main__":
    sys.exit(main())
