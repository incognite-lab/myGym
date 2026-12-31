#!/usr/bin/env python3
"""
Tests for the RDDL/PRAG task pipeline in myGym/rddl: generator start-up, the translation of
generated tasks to myGym configs, the task filters, the feasibility verdict and the
per-episode reset of the Rewarder. No simulator is started, so the file runs in seconds.

Usage:
    python3 myGym/unittest/test_rddl_pipeline.py
"""

import json
import os
import subprocess
import sys
import tempfile
import traceback

import yaml

from myGym.rddl import rddl_to_mygym, rddl_train
from myGym.rddl.rddl_filters import filter_tasks, find_degeneracy, task_signature
from myGym.rddl.rddl_to_mygym import CONFIG_PATH, TaskTranslationError, build_config_from_task

GRIPPER, APPLE, CAN = "entity_TiagoGripper_1", "entity_Apple_2", "entity_Tuna_Can_3"
ACTION_NAMES = {"A": "Approach", "W": "Withdraw", "G": "Grasp", "D": "Drop", "M": "Move"}


def make_task(letters: str, gripper: str = GRIPPER, obj: str = APPLE, target: str = CAN,
              types: dict = None) -> dict:
    """Build a task record the way generate.py writes it at detail level "detailed".

    letters: the action sequence, e.g. "AGMD". The state after each action follows the
    effects defined in rddl/rddl/src/rddl/actions.py.
    """
    types = dict(types or {GRIPPER: "TiagoGripper", APPLE: "Apple", CAN: "Tuna_Can"})
    facts = {
        ("GripperAt", (gripper, obj)): False,
        ("GripperOpen", (gripper,)): True,
        ("IsReachable", (gripper, obj)): True,
    }

    def render():
        return sorted(f"{name}({', '.join(args)}) -> {value}" for (name, args), value in facts.items())

    task = {"action_list": [], "sequence": [], "initial_state": render(),
            "all_objects": {gripper: types[gripper], obj: types[obj]}}
    for letter in letters:
        bound = {"gripper": gripper, "object": obj}
        if letter == "A":
            facts[("GripperAt", (gripper, obj))] = True
        elif letter == "W":
            facts[("GripperAt", (gripper, obj))] = False
        elif letter == "G":
            facts[("IsHolding", (gripper, obj))] = True
            facts[("GripperOpen", (gripper,))] = False
        elif letter == "D":
            facts[("IsHolding", (gripper, obj))] = False
            facts[("GripperOpen", (gripper,))] = True
        elif letter == "M":
            bound["location"] = target
            task["all_objects"][target] = types[target]
            facts[("IsReachable", (gripper, target))] = True  # precondition on the new object
            facts[("ObjectAt", (obj, target))] = True
        else:
            raise ValueError(letter)
        task["action_list"].append(ACTION_NAMES[letter])
        task["sequence"].append({"action": f"{ACTION_NAMES[letter]}(...)", "action_objects": bound,
                                 "predicates": render()})
    task["final_state"] = render()
    return task


class Stub:
    """Object with the given attributes, standing in for the simulator-backed ones."""

    def __init__(self, **attributes):
        self.__dict__.update(attributes)


def expect_rejected(task: dict, *words: str, reason: str = None) -> None:
    """The task must be rejected, with every word in the message and, if given, that general reason."""
    try:
        build_config_from_task(task)
    except TaskTranslationError as error:
        missing = [w for w in words if w not in str(error)]
        assert not missing, f"error message lacks {missing}: {error}"
        assert reason is None or error.reason == reason, f"reason is {error.reason!r}, not {reason!r}"
    else:
        raise AssertionError("the task was translated, but it should have been rejected")


# ---------- translation ----------

def test_translation_of_pick_and_place():
    config = build_config_from_task(make_task("AGMD"))
    assert config["task_type"] == "AGMD"
    objects = config["task_objects"][0]
    assert (objects["init"]["obj_name"], objects["init"]["urdf_name"]) == ("apple1", "apple")
    assert (objects["goal"]["obj_name"], objects["goal"]["urdf_name"]) == ("tuna_can1", "tuna_can")

    predicates = config["predicates"][0]
    assert list(predicates) == ["init", "subgoal1", "subgoal2", "subgoal3", "goal"]
    # the gripper is implicit in myGym predicates
    assert "GripperAt(apple1): True" in predicates["subgoal1"]
    assert "GripperOpen(): False" in predicates["subgoal2"]
    # "the object is at the target" is checked with Near: two bodies cannot share a position
    assert "Near(apple1,tuna_can1): True" in predicates["subgoal3"]
    assert "Near(apple1,tuna_can1): True" in predicates["goal"]
    assert not any(p.startswith("ObjectAt") for group in predicates.values() for p in group)
    assert "IsHolding(apple1): False" in predicates["goal"]
    # the target only enters the plan with the Move, yet it has to be reachable and on the
    # table from the start, exactly like the manipulated object
    for expected in ("IsReachable(apple1): True", "OnTop(apple1,table): True",
                     "IsReachable(tuna_can1): True", "OnTop(tuna_can1,table): True",
                     "GripperAt(apple1): False", "GripperOpen(): True"):
        assert expected in predicates["init"], f"{expected} missing from init: {predicates['init']}"
    assert not any(p.startswith(("ObjectAt", "Near")) for p in predicates["init"]), "an effect leaked into init"

    with open(CONFIG_PATH) as f:
        base = json.load(f)
    for key in ("allowed_actions", "n_repeats", "dedupe", "feasibility_trials"):
        assert key in base and key not in config, f"pipeline key '{key}' must not reach train.py"


def test_object_at_stays_a_placement_instruction_in_init():
    """Only subgoal and goal checks use Near; in init, ObjectAt tells where to put the object."""
    task = make_task("AGM")
    task["initial_state"] += [f"IsReachable({GRIPPER}, {CAN}) -> True", f"ObjectAt({APPLE}, {CAN}) -> True"]
    predicates = build_config_from_task(task)["predicates"][0]
    assert "ObjectAt(apple1,tuna_can1): True" in predicates["init"]
    assert not any(p.startswith("Near") for p in predicates["init"])
    assert "Near(apple1,tuna_can1): True" in predicates["goal"]


def test_task_without_target_gets_placeholder_goal():
    config = build_config_from_task(make_task("AG"))
    objects = config["task_objects"][0]
    assert objects["init"]["obj_name"] == "apple1" and objects["goal"]["obj_name"] == "apple2"
    assert not any("apple2" in p for group in config["predicates"][0].values() for p in group)


def test_roles_do_not_depend_on_object_order():
    task = make_task("AGM")
    task["all_objects"] = dict(reversed(list(task["all_objects"].items())))  # target listed first
    objects = build_config_from_task(task)["task_objects"][0]
    assert (objects["init"]["obj_name"], objects["goal"]["obj_name"]) == ("apple1", "tuna_can1")


def test_gripper_as_target_is_rejected():
    second = "entity_TiagoGripper_9"
    types = {GRIPPER: "TiagoGripper", APPLE: "Apple", second: "TiagoGripper"}
    expect_rejected(make_task("AGM", target=second, types=types), "grippers")
    # even with a single gripper it may not end up as an object or a place
    task = make_task("AGM")
    task["sequence"][2]["action_objects"]["location"] = GRIPPER
    expect_rejected(task, "gripper")
    task = make_task("AGM")
    task["sequence"][2]["predicates"].append(f"ObjectAt({APPLE}, {GRIPPER}) -> True")
    expect_rejected(task, "gripper")


def test_malformed_tasks_are_rejected():
    task = make_task("AG")
    task["sequence"][1]["predicates"].append(f"Near({APPLE}, entity_Bowl_77) -> True")
    expect_rejected(task, "entity_Bowl_77")

    task = make_task("AG")
    task["sequence"][1]["predicates"].append("this is not a predicate")
    expect_rejected(task, "Unrecognized")

    task = make_task("AG")
    del task["sequence"][0]["predicates"]  # generated without per-step states
    expect_rejected(task, "detailed")


def test_plans_a_config_cannot_hold_are_rejected():
    banana, bowl = "entity_Banana_5", "entity_Bowl_6"
    task = make_task("AGMD")
    task["all_objects"][banana] = "Banana"
    task["sequence"][3]["action_objects"]["object"] = banana
    expect_rejected(task, "one manipulated object", "banana1", reason=rddl_to_mygym.REASON_SECOND_OBJECT)

    task = make_task("AGMM")
    task["all_objects"][bowl] = "Bowl"
    task["sequence"][3]["action_objects"]["location"] = bowl
    expect_rejected(task, "one target", "bowl1", reason=rddl_to_mygym.REASON_SECOND_TARGET)

    # a task has one target, so the object can be turned to one angle only
    task = make_task("AGG")
    task["all_objects"].update({"angle_1": "RandomRotation", "angle_2": "RandomRotation"})
    task["sequence"][1]["action_objects"]["angle"] = "angle_1"
    task["sequence"][2]["action_objects"]["angle"] = "angle_2"
    expect_rejected(task, "step 3", "second angle", reason=rddl_to_mygym.REASON_SECOND_ANGLE)

    task = make_task("AG")
    task["sequence"][1]["action_objects"]["angle"] = APPLE
    expect_rejected(task, "step 2", "not a rotation")

    task = make_task("AG")
    task["sequence"][1]["action_objects"]["speed"] = "fast"
    expect_rejected(task, "not supported")


# ---------- filters ----------

def test_degenerate_sequences():
    for letters in ("A", "AG", "AW", "AGD", "AGM", "AGMD", "AGMDW"):
        assert find_degeneracy(make_task(letters)) is None, f"{letters} wrongly judged degenerate"
    for letters in ("AWA", "AWAW", "AWAG", "AGDG", "AGDW", "AGDGM", "AGMM", "AGMMD", "AGMDG", "AGMDWA"):
        assert find_degeneracy(make_task(letters)), f"{letters} should be degenerate"
    assert "changes nothing" in find_degeneracy(make_task("AGMM"))


def test_duplicates():
    banana_types = {GRIPPER: "TiagoGripper", "entity_Banana_8": "Banana", CAN: "Tuna_Can"}
    first = make_task("AG")
    resampled = make_task("AG", gripper="entity_TiagoGripper_41", obj="entity_Apple_42",
                          types={"entity_TiagoGripper_41": "TiagoGripper", "entity_Apple_42": "Apple"})
    other_object = make_task("AG", obj="entity_Banana_8", types=banana_types)
    assert task_signature(first) == task_signature(resampled)
    assert task_signature(first) != task_signature(other_object)
    assert task_signature(first, "chain") == task_signature(other_object, "chain")

    tasks = {2: [first, resampled, other_object, make_task("AW")], 3: [make_task("AWA"), make_task("AGM")]}
    counts = {}
    for level in ("task", "chain", "none"):
        kept, dropped = filter_tasks(tasks, dedupe=level)
        counts[level] = (sum(len(v) for v in kept.values()), sorted(kind for _l, _i, kind, _r in dropped))
    assert counts["task"] == (4, ["degenerate", "duplicate"]), counts
    assert counts["chain"] == (3, ["degenerate", "duplicate", "duplicate"]), counts
    assert counts["none"] == (5, ["degenerate"]), counts
    kept, _dropped = filter_tasks(tasks, dedupe="task")
    assert kept[2][0] is first, "the first occurrence of a task has to be the one that is kept"
    kept, dropped = filter_tasks(tasks, dedupe="none", drop_degenerate=False)
    assert sum(len(v) for v in kept.values()) == 6 and not dropped

    def reject_withdraw(task):
        if "Withdraw" in task["action_list"]:
            raise TaskTranslationError("no withdraw today")
    _kept, dropped = filter_tasks(tasks, validate=reject_withdraw)
    # validation comes first: AW and AWA are both reported as invalid, not as degenerate
    assert sorted(kind for _l, _i, kind, _r in dropped) == ["duplicate", "invalid", "invalid"], dropped


# ---------- generator + filter stage, on real generator output ----------

SAMPLER_ORDER_CHECK = """
import itertools, sys
sys.path.insert(0, "tests")
import testing_utils  # the domain: registers the world functions the action definitions need
import numpy as np
from rddl.rddl_sampler import RDDLWorld

find = RDDLWorld._find_allowed_subclasses.__wrapped__  # the method itself, without its cache


class Alpha: pass
class Beta: pass
class Gamma: pass


def world(allowed):
    return type("World", (), {"_allowed_entities": allowed})()


for order in itertools.permutations([Alpha, Beta, Gamma]):
    base = type("Base", (), {"list_subclasses": staticmethod(lambda order=order: list(order))})
    assert list(find(world(None), base)) == [Alpha, Beta, Gamma], order
    assert list(find(world(np.asanyarray([Gamma, Alpha])), base)) == [Alpha, Gamma], order
print("fixed order")
"""


def test_sampler_offers_entity_classes_in_a_fixed_order():
    """The same seed must give the same tasks in every run.

    The sampler gets the entity classes as a set, which Python walks through in the order of
    memory addresses; picking from them in that order made a seeded run come out differently
    every few dozen runs.
    """
    result = subprocess.run([sys.executable, "-c", SAMPLER_ORDER_CHECK],
                            cwd=os.path.dirname(rddl_train.GENERATOR_SCRIPT), env=rddl_train._generator_env(),
                            capture_output=True, text=True)
    assert result.returncode == 0 and "fixed order" in result.stdout, result.stderr[-1500:]


def test_generator_and_filter_stage():
    with tempfile.TemporaryDirectory() as tmp:
        with open(CONFIG_PATH) as f:
            cfg = json.load(f)
        cfg.update(sequence_lengths=[2, 3, 4, 5], n_repeats=60)
        config_path = os.path.join(tmp, "config.json")
        with open(config_path, "w") as f:
            json.dump(cfg, f)
        tasks_path = os.path.join(tmp, "tasks.yaml")

        assert rddl_train.generate_tasks(config_path, tasks_path) == 0, "the generator did not start"
        with open(tasks_path) as f:
            generated = yaml.safe_load(f)["tasks"]
        total = sum(len(v) for v in generated.values())
        assert 200 <= total <= 240, total  # 4 lengths x 60 samples; a sample may fail to generate
        for task_list in generated.values():
            for task in task_list:
                grippers = [e for e, kind in task["all_objects"].items() if "gripper" in kind.lower()]
                assert len(grippers) == 1, f"{task['action_list']} uses {len(grippers)} grippers"
                for step in task["sequence"]:
                    assert step["action_objects"].get("location") not in grippers, "a gripper is a Move target"

        summary = rddl_train.filter_generated_tasks(tasks_path, config_path)
        assert summary["generated"] == total and summary["invalid"] == 0, summary
        assert summary["kept"] + summary["degenerate"] + summary["duplicate"] == total, summary
        assert 0 < summary["kept"] < total and summary["degenerate"] > 0 and summary["duplicate"] > 0, summary

        with open(tasks_path) as f:
            data = yaml.safe_load(f)
        assert data["metadata"]["filtered"] == summary and data["metadata"]["total_tasks"] == summary["kept"]
        signatures = set()
        for length, task_list in data["tasks"].items():
            for task in task_list:
                assert len(task["action_list"]) == length
                assert find_degeneracy(task) is None
                build_config_from_task(task, config_path)
                signatures.add(task_signature(task))
        assert len(signatures) == summary["kept"], "a repeated task survived the filter"

        rddl_train.mark_task(tasks_path, 2, 0, True, success_rate=0.8)
        with open(tasks_path) as f:
            marked = yaml.safe_load(f)["tasks"][2][0]
        assert marked["feasible"] is True and marked["oracle_success_rate"] == 0.8


# ---------- feasibility verdict ----------

def test_feasibility_is_a_success_rate():
    assert rddl_train.first_unsolved_stage("A: True, G: True, M: False, D: False") == "M"
    assert rddl_train.first_unsolved_stage("A: False, G: False") == "A"

    originals = (rddl_train.run_test, rddl_train.parse_oraculum_results, rddl_train.ORACULUM_RESULTS_DIR)
    with tempfile.TemporaryDirectory() as tmp:
        try:
            rddl_train.ORACULUM_RESULTS_DIR = tmp
            rddl_train.run_test = lambda *args, **kwargs: Stub(stderr="")

            def outcome(successes, trials=10):
                failed = [(run, "A: True, G: True, M: False") for run in range(trials - successes)]
                rddl_train.parse_oraculum_results = lambda results_dir: (successes, failed, None)
                return rddl_train.check_feasibility("unused.json", trials=trials, min_success_rate=0.6)

            assert outcome(10) == (True, 10, None)
            assert outcome(6) == (True, 6, None)          # 6 of 10 is enough at a 60 % threshold
            feasible, successes, error = outcome(5)
            assert (feasible, successes) == (False, 5)
            assert "5/10" in error and "at least 6" in error and "M x5" in error, error
            assert outcome(3, trials=5)[0] is True and outcome(2, trials=5)[0] is False

            # a run that produced no results is infeasible, and reports no success count
            rddl_train.parse_oraculum_results = lambda results_dir: (0, [], "No results CSV file was created")
            assert rddl_train.check_feasibility("unused.json", trials=10)[:2] == (False, None)
        finally:
            rddl_train.run_test, rddl_train.parse_oraculum_results, rddl_train.ORACULUM_RESULTS_DIR = originals


# ---------- Rewarder ----------

def test_rewarder_reset_clears_finished_flag():
    """A goal reached in one episode must not count for the following episodes."""
    from myGym.envs.rewards import Rewarder

    rewarder = object.__new__(Rewarder)  # no simulator: only what reset() touches is provided
    rewarder.network_names = ["approach", "grasp"]
    rewarder.num_networks = 2
    rewarder.protorewards_config = {name: {"rot": False, "actual_state": ["actual_state"],
                                           "goal_state": ["goal_state"]} for name in rewarder.network_names}
    rewarder.task = Stub(calc_distance=lambda a, b: 0.5, calc_rot_quat=lambda a, b: 0.0)
    rewarder.env = Stub(robot=Stub(check_gripper_status=lambda states: ("open", 0.0)))
    rewarder.calculate = lambda observation, **params: {"total_reward": 0.0}
    observation = {"actual_state": [0, 0, 0], "goal_state": [1, 0, 0], "additional_obs": {"gjoints_states": [0, 0]}}

    rewarder.finished = True  # as left behind by an episode that reached its goal
    rewarder.owner = 1
    rewarder.reset(observation)
    assert rewarder.finished is False, "Rewarder.reset() has to clear the finished flag"
    assert rewarder.owner == 0


def main():
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_") and callable(fn)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception:
            failed += 1
            print(f"FAIL  {name}")
            traceback.print_exc()
    if failed:
        print(f"\n{failed} of {len(tests)} tests failed.")
        sys.exit(1)
    print("\nAll tests passed!")


if __name__ == "__main__":
    main()
