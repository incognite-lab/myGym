#!/usr/bin/env python3
"""
Tests for the automatic PRAG trainer (myGym/prag_train.py): its config, the creation and
symbolic check of scenarios (with the real generator), the oraculum verdict, the reading of
training results and a whole run with the simulator replaced by a stand-in. No simulator is
started, so the file runs in well under a minute.

Usage:
    python3 myGym/unittest/test_prag_train.py
"""

import concurrent.futures
import csv
import json
import os
import sys
import tempfile
import time
import traceback

import yaml

# train.py imports its sibling modules by their bare names, so its folder has to be on the path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from myGym import prag_train as pt
from myGym.rddl.rddl_filters import task_signature

# keys of a trainer config that mean nothing to myGym and must not reach a task config
TRAINER_ONLY_KEYS = (set(pt.DEFAULTS) | {"objects", "protoactions"}) - {"eval_episodes"}

SIMPLE = {
    "robot": "g1",
    "objects": ["apple", "tuna_can", "banana"],
    "predicates": ["GripperAt", "IsHolding", "Near"],
    "protoactions": ["approach", "grasp", "move", "rotate", "drop", "withdraw"],
    "sequence_length": 5,
    "scenarios": 3,
}


def write_setup(folder: str, **changes) -> str:
    """Write SIMPLE with the given keys changed (a value of None removes the key); returns the path."""
    content = dict(SIMPLE, **changes)
    content = {key: value for key, value in content.items() if value is not None}
    path = os.path.join(folder, "setup.json")
    with open(path, "w") as f:
        json.dump(content, f)
    return path


def expect_setup_error(*words: str, **changes) -> None:
    with tempfile.TemporaryDirectory() as folder:
        try:
            pt.load_setup(write_setup(folder, **changes))
        except pt.SetupError as error:
            missing = [w for w in words if w not in str(error)]
            assert not missing, f"error message lacks {missing}: {error}"
        else:
            raise AssertionError(f"the config with {changes} was accepted")


# ---------- config ----------

def test_simple_config_is_what_was_asked_for():
    setup, base = pt.load_setup(pt.DEFAULT_CONFIG)
    assert setup["robot"] == base["robot"] == "g1"
    assert 2 <= len(setup["objects"]) <= 3
    assert len(setup["predicates"]) == 3
    assert set(setup["protoactions"]) == {"approach", "withdraw", "grasp", "drop", "move", "rotate"}
    assert setup["sequence_length"] == 5 and setup["scenarios"] == 10
    assert setup["train_steps"] == 10000 and setup["eval_episodes"] == 10
    # training is told to train that long and to evaluate the trained model once
    assert base["steps"] == base["eval_freq"] == 10000 and base["eval_episodes"] == 10


def test_config_errors_are_explained():
    expect_setup_error("lacks", "predicates", predicates=None)
    expect_setup_error("unknown robot", "panda_gripper", robot="no_such_robot")
    expect_setup_error("no gripper", robot="kuka")
    expect_setup_error("no object model", "unicorn", objects=["apple", "unicorn"])
    expect_setup_error("unknown predicate", "Hovering", "Near", predicates=["GripperAt", "Hovering"])
    expect_setup_error("unknown protoaction", "juggle", protoactions=["approach", "juggle"])
    expect_setup_error("approach", protoactions=["grasp", "move"])
    expect_setup_error("more than once", objects=["apple", "apple"])
    expect_setup_error("list of names", objects="apple")
    expect_setup_error("unknown key", "trian_steps", trian_steps=5000)
    expect_setup_error("n_repeats", "not used here", n_repeats=50)
    expect_setup_error("train_steps", train_steps=0)
    expect_setup_error("oraculum_min_success_rate", oraculum_min_success_rate=1.5)
    expect_setup_error("jobs", jobs=0)
    try:
        pt.load_setup("/nonexistent/setup.json")
    except pt.SetupError as error:
        assert "cannot read" in str(error)
    else:
        raise AssertionError("a missing config file was accepted")


def test_other_keys_override_the_base_config():
    with tempfile.TemporaryDirectory() as folder:
        setup, base = pt.load_setup(write_setup(folder, algo="multippo", max_episode_steps=512, train_steps=4096))
    assert base["algo"] == "multippo" and base["max_episode_steps"] == 512
    assert base["steps"] == base["eval_freq"] == 4096
    assert "algo" not in setup and "max_episode_steps" not in setup
    # the trainer's own keys stay out of the myGym configs
    assert not set(base) & TRAINER_ONLY_KEYS, set(base) & TRAINER_ONLY_KEYS


def test_rotate_brings_its_angle_into_the_generator():
    with tempfile.TemporaryDirectory() as folder:
        setup, _base = pt.load_setup(write_setup(folder))
        settings = pt._generator_settings(setup, 50)
        assert settings["allowed_actions"] == ["Approach", "Grasp", "Move", "Rotate", "Drop", "Withdraw"]
        assert settings["allowed_entities"] == [pt.GENERATOR_GRIPPER, "apple", "tuna_can", "banana", pt.GENERATOR_ROTATION]
        assert settings["sequence_lengths"] == [5] and settings["n_repeats"] == 50

        setup, _base = pt.load_setup(write_setup(folder, protoactions=["approach", "grasp", "drop"]))
        assert pt.GENERATOR_ROTATION not in pt._generator_settings(setup, 50)["allowed_entities"]


# ---------- scenarios ----------

def test_scenarios_are_created_and_checked_symbolically():
    """With the real generator: what passes is loop-free, new, and a myGym task built as configured."""
    with tempfile.TemporaryDirectory() as folder:
        setup, base = pt.load_setup(write_setup(folder, scenarios=4, train_steps=3000, eval_episodes=7))
    passed, stats = pt.create_scenarios(setup, base)

    assert len(passed) >= 4, f"only {len(passed)} scenarios passed: {stats}"
    assert stats["sampled"] >= stats["created"] > stats["passed"] == len(passed)
    # every distinct sequence is either passed or rejected for exactly one cause
    assert stats["created"] == stats["passed"] + stats["loops"] + stats["not_runnable"], stats
    assert stats["loops"] > 0
    turning = [scenario for scenario in passed if "R" in scenario.config["task_type"]]
    assert turning, "sequences with a Rotate have to become myGym tasks"
    assert all(scenario.config["task_objects"][0]["goal"]["rand_rot"] == 1 for scenario in turning), \
        "the target of a task with a Rotate has to be turned: its orientation is the angle"
    assert sum(stats["reasons"].values()) == stats["not_runnable"]

    assert len({scenario.name for scenario in passed}) == len(passed), "a scenario is repeated"
    for scenario in passed:
        config = scenario.config
        assert len(config["task_type"]) == 5, config["task_type"]
        objects = config["task_objects"][0]
        assert objects["init"]["urdf_name"] in setup["objects"]
        if "R" in config["task_type"] and "M" not in config["task_type"]:
            # turned, but moved to no other object: the target is a pose, a model without a collision shape
            assert objects["goal"]["urdf_name"].endswith("_target"), objects["goal"]
        else:
            assert objects["goal"]["urdf_name"] in setup["objects"]
        assert scenario.name.startswith(config["task_type"] + " " + objects["init"]["urdf_name"])
        assert (config["robot"], config["steps"], config["eval_freq"], config["eval_episodes"]) == ("g1", 3000, 3000, 7)
        predicates = config["predicates"][0]
        assert list(predicates) == ["init", "subgoal1", "subgoal2", "subgoal3", "subgoal4", "goal"]
        for stage, checks in predicates.items():
            if stage == "init":  # the scene set-up is not a check and keeps all its predicates
                assert any(check.startswith("IsReachable") for check in checks)
                continue
            assert checks, f"{scenario.name}: nothing is checked at {stage}"
            assert {check.split("(")[0] for check in checks} <= set(setup["predicates"]), checks
        assert not set(config) & TRAINER_ONLY_KEYS, f"trainer keys leaked: {set(config) & TRAINER_ONLY_KEYS}"

    selected = pt.select_scenarios(passed, 4)
    assert [scenario.number for scenario in selected] == [1, 2, 3, 4]
    assert [scenario.name for scenario in selected] == sorted(scenario.name for scenario in selected)


def test_sampling_is_repeatable():
    """The same config gives the same scenarios in every run (left alone, the generator varies)."""
    with tempfile.TemporaryDirectory() as folder:
        setup, base = pt.load_setup(write_setup(folder, scenarios=2))

    def sampled(_run):
        return [str(task_signature(task)) for task in pt._sample_sequences(setup, 300, seed=1)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        runs = list(pool.map(sampled, range(8)))
    assert all(run == runs[0] for run in runs), f"{len(set(map(tuple, runs)))} different outcomes in 8 runs"
    assert sampled(0) != [str(task_signature(task)) for task in pt._sample_sequences(setup, 300, seed=2)]

    first, first_stats = pt.create_scenarios(setup, base)
    second, second_stats = pt.create_scenarios(setup, base)
    assert [s.name for s in first] == [s.name for s in second]
    assert first_stats == second_stats


def test_selection_goes_round_the_sequences():
    def fake(task_type, name):
        return pt.Scenario(task={}, config={"task_type": task_type}, name=name)
    passed = [fake("AGMDW", "AGMDW b"), fake("AGMDW", "AGMDW a"), fake("AGMDW", "AGMDW c"),
              fake("AGRDW", "AGRDW a"), fake("AGMRD", "AGMRD a")]
    selected = pt.select_scenarios(list(passed), 3)
    assert sorted(s.config["task_type"] for s in selected) == ["AGMDW", "AGMRD", "AGRDW"], "one of each first"
    assert [s.number for s in selected] == [1, 2, 3]
    assert len(pt.select_scenarios(list(passed), 10)) == 5
    assert pt.select_scenarios([], 3) == []


# ---------- simulator stages, with a stand-in for test.py and train.py ----------

class FakeSimulator:
    """Stands in for pt._run_logged: writes the files test.py and train.py would write."""

    def __init__(self, oraculum_successes=lambda name: 10, exit_code=0, final_evaluation=True,
                 training_crashes=False):
        self.oraculum_successes = oraculum_successes
        self.exit_code = exit_code
        self.final_evaluation = final_evaluation
        self.training_crashes = training_crashes
        self.commands = []

    def __call__(self, cmd, log_path, timeout):
        self.commands.append(cmd)
        exit_code = 1 if self.training_crashes and cmd[1] == pt.TRAIN_SCRIPT else self.exit_code
        with open(log_path, "w") as log:
            log.write("starting\nRuntimeError: Object initialization error\n" if exit_code else "fine\n")
        if exit_code is None or exit_code != 0:
            return exit_code
        config_path = cmd[cmd.index("-cfg") + 1]
        with open(config_path) as f:
            config = json.load(f)
        if cmd[1] == pt.TEST_SCRIPT:
            assert cmd[cmd.index("-ct") + 1] == "oraculum"
            episodes = int(cmd[cmd.index("--eval_episodes") + 1])
            results_dir = cmd[cmd.index("-rd") + 1]
            name = os.path.basename(os.path.dirname(config_path))
            successes = self.oraculum_successes(name)
            os.makedirs(results_dir, exist_ok=True)
            with open(os.path.join(results_dir, "results1.csv"), "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["Task type", "Subtasks", "Success"])
                for episode in range(episodes):
                    ok = episode < successes
                    writer.writerow([config["task_type"], "A: True, G: True, M: True, D: True, W: True" if ok
                                     else "A: True, G: True, M: False, D: False, W: False", str(ok)])
        else:
            assert cmd[1] == pt.TRAIN_SCRIPT
            model_dir = os.path.join(cmd[cmd.index("-l") + 1], "joints_gripper_ppo_relative")
            os.makedirs(model_dir)

            def evaluation(successes, reward):
                return {"n_eval_episodes": str(config["eval_episodes"]), "success_episodes_num": str(successes),
                        "success_rate": str(100.0 * successes / config["eval_episodes"]),
                        "mean subgoals finished": "40.0", "mean_reward": f"{reward:.2f}"}
            entries = {"evaluation_after_1_steps": evaluation(0, 0.05)}
            if self.final_evaluation:
                entries[f"evaluation_after_{config['steps']}_steps"] = evaluation(3, 0.75)
            with open(os.path.join(model_dir, "evaluation_results.json"), "w") as f:
                json.dump(entries, f)
        return 0


def with_fake_simulator(fake, action):
    original = pt._run_logged
    pt._run_logged = fake
    try:
        return action()
    finally:
        pt._run_logged = original


def one_scenario(folder: str, **changes) -> tuple:
    setup, base = pt.load_setup(write_setup(folder, scenarios=1, **changes))
    passed, _stats = pt.create_scenarios(setup, base)
    scenarios = pt.select_scenarios(passed, 1)
    pt.prepare_folders(scenarios, folder)
    return setup, scenarios[0]


def test_oraculum_verdict_is_a_success_rate():
    with tempfile.TemporaryDirectory() as folder:
        setup, scenario = one_scenario(folder, oraculum_episodes=10, oraculum_min_success_rate=0.6)
        assert pt.needed_successes(setup) == 6

        for successes, feasible in ((10, True), (6, True), (5, False), (0, False)):
            fake = FakeSimulator(oraculum_successes=lambda name: successes)
            with_fake_simulator(fake, lambda: pt.check_with_oraculum(scenario, setup))
            assert (scenario.oraculum_successes, scenario.feasible) == (successes, feasible)
            assert ("stuck at M" in scenario.oraculum_note) == (successes < 10), scenario.oraculum_note
            assert f"{successes}/10" in pt.oraculum_line(scenario, setup)
            for stale in os.listdir(os.path.join(scenario.folder, "oraculum")):
                os.remove(os.path.join(scenario.folder, "oraculum", stale))
            scenario.oraculum_note = ""

        # a run that crashes or hangs is a failed check, reported with what is known
        scenario.oraculum_successes = None
        with_fake_simulator(FakeSimulator(exit_code=1), lambda: pt.check_with_oraculum(scenario, setup))
        assert scenario.feasible is False and scenario.oraculum_successes is None
        assert "Object initialization error" in scenario.oraculum_note
        assert pt.oraculum_line(scenario, setup).startswith("failed")
        with_fake_simulator(FakeSimulator(exit_code=None), lambda: pt.check_with_oraculum(scenario, setup))
        assert scenario.feasible is False and "timed out" in scenario.oraculum_note


def test_training_result_is_the_evaluation_of_the_trained_model():
    with tempfile.TemporaryDirectory() as folder:
        setup, scenario = one_scenario(folder, train_steps=3000, eval_episodes=10)
        fake = FakeSimulator()
        with_fake_simulator(fake, lambda: pt.train_and_evaluate(scenario, setup))
        assert fake.commands[0][-2:] == ["-l", scenario.folder], "each scenario trains into its own folder"
        result = scenario.evaluation
        assert (result["steps"], result["episodes"], result["successes"]) == (3000, 10, 3)
        assert result["success_rate"] == 30.0 and result["subgoals_finished"] == 40.0
        assert (result["mean_reward"], result["untrained_mean_reward"]) == (0.75, 0.05)
        assert "30 %" in pt.training_line(scenario) and "(3/10)" in pt.training_line(scenario)

    # the untrained evaluation alone is not a result, nor is a run that failed or hung
    for fake, word in ((FakeSimulator(final_evaluation=False), "without an evaluation"),
                       (FakeSimulator(exit_code=1), "error"), (FakeSimulator(exit_code=None), "timed out")):
        with tempfile.TemporaryDirectory() as folder:
            setup, scenario = one_scenario(folder, train_steps=3000)
            with_fake_simulator(fake, lambda: pt.train_and_evaluate(scenario, setup))
            assert scenario.evaluation is None and word in scenario.training_note, scenario.training_note
            assert pt.training_line(scenario) == scenario.training_note

    assert pt.read_evaluation("/nonexistent") is None


def count_in(lines: list, label: str) -> int:
    """The number printed in the last line that starts with label, e.g. "Scenarios created:   154"."""
    matching = [line for line in lines if line.strip().startswith(label)]
    assert matching, f"no line starts with {label!r}:\n" + "\n".join(lines)
    return int(matching[-1].split(":")[1].split()[0])


def test_whole_run_prints_the_funnel_and_the_success_rates():
    with tempfile.TemporaryDirectory() as folder:
        config_path = write_setup(folder, output_dir=os.path.join(folder, "out"), train_steps=3000, eval_episodes=10)
        # the oraculum fails the second scenario; the other two go on to training
        fake = FakeSimulator(oraculum_successes=lambda name: 2 if name.startswith("02_") else 9)
        lines = []
        code = with_fake_simulator(fake, lambda: pt.run(config_path, jobs=2, out=lines.append))
        text = "\n".join(lines)
        assert code == 0, text

        def count(label):
            return count_in(lines, label)
        assert count("Scenarios created") > count("Passed the symbolic checker") >= 3
        assert count("Passed the oraculum simulator checker") == 2
        assert count("Trained and evaluated") == 2
        assert text.count("30 %  (3/10)") == 2, text
        assert "not trained (failed the oraculum check)" in text
        assert sum(cmd[1] == pt.TRAIN_SCRIPT for cmd in fake.commands) == 2, "a failed scenario was trained"

        run_dirs = os.listdir(os.path.join(folder, "out"))
        assert len(run_dirs) == 1 and run_dirs[0].startswith("setup_")
        run_dir = os.path.join(folder, "out", run_dirs[0])
        with open(os.path.join(run_dir, "results.json")) as f:
            results = json.load(f)
        assert results["oraculum_check"] == {"passed": 2, "checked": 3}
        assert [s["oraculum"]["successes"] for s in results["scenarios"]] == [9, 2, 9]
        assert [bool(s["training"]) for s in results["scenarios"]] == [True, False, True]
        assert results["scenarios"][0]["training"]["success_rate"] == 30.0
        for scenario in results["scenarios"]:
            assert os.path.isfile(os.path.join(run_dir, scenario["folder"], "config.json"))
        with open(os.path.join(run_dir, "tasks.yaml")) as f:
            tasks = yaml.safe_load(f)["tasks"][5]
        assert [task["feasible"] for task in tasks] == [True, False, True]
        assert [task["oracle_success_rate"] for task in tasks] == [0.9, 0.2, 0.9]

        # a training that crashes is reported and makes the run end with an error code
        fake, lines = FakeSimulator(training_crashes=True), []
        assert with_fake_simulator(fake, lambda: pt.run(config_path, out=lines.append)) == 1
        text = "\n".join(lines)
        assert "3 training run(s) gave no result" in text and "Object initialization error" in text, text
        assert count_in(lines, "Trained and evaluated") == 0

        # --check-only stops before training
        fake = FakeSimulator()
        lines = []
        assert with_fake_simulator(fake, lambda: pt.run(config_path, check_only=True, out=lines.append)) == 0
        assert not any(cmd[1] == pt.TRAIN_SCRIPT for cmd in fake.commands)
        assert any("Training skipped" in line for line in lines)

        # a config problem ends the run before anything is created
        lines = []
        assert pt.run(write_setup(folder, robot="no_such_robot"), out=lines.append) == 1
        assert "Configuration error" in lines[0]


def test_run_without_usable_scenario_says_so():
    with tempfile.TemporaryDirectory() as folder:
        # nothing loop-free can be built from approach and withdraw at this length
        config_path = write_setup(folder, output_dir=os.path.join(folder, "out"),
                                  protoactions=["approach", "withdraw"], sequence_length=4, max_samples=300)
        fake, lines = FakeSimulator(), []
        assert with_fake_simulator(fake, lambda: pt.run(config_path, out=lines.append)) == 1
        assert any("No scenario passed the symbolic checker" in line for line in lines), lines
        assert not fake.commands, "the simulator was started although there was nothing to run"


def test_fewer_scenarios_than_asked_for_is_explained():
    with tempfile.TemporaryDirectory() as folder:
        # one object allows a single pick-and-place scenario, however long the sampling goes on
        config_path = write_setup(folder, output_dir=os.path.join(folder, "out"), objects=["apple"],
                                  protoactions=["approach", "grasp", "move", "drop", "withdraw"],
                                  scenarios=5, max_samples=600)
        fake, lines = FakeSimulator(), []
        assert with_fake_simulator(fake, lambda: pt.run(config_path, check_only=True, out=lines.append)) == 0
        text = "\n".join(lines)
        assert 1 <= count_in(lines, "Passed the symbolic checker") < 5, text
        assert "fewer than the 5 asked for" in text and '"max_samples"' in text, text


def test_rewards_are_printed_without_a_negative_zero():
    assert (pt._reward(-0.001), pt._reward(0.137), pt._reward(-0.25)) == ("0.00", "0.14", "-0.25")


# ---------- real child processes ----------

def _gone(pid: int) -> bool:
    """Whether the process has ended (a zombie waiting to be reaped counts as ended)."""
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] == "Z"
    except OSError:
        return True


def _wait_until_gone(pid: int, seconds: float = 5.0) -> bool:
    deadline = time.time() + seconds
    while time.time() < deadline:
        if _gone(pid):
            return True
        time.sleep(0.05)
    return _gone(pid)


SLEEPER = "import subprocess, sys, time\n" \
          "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n" \
          "open(sys.argv[1], 'w').write(f'{child.pid}')\n" \
          "print('started', flush=True)\n" \
          "time.sleep(60)\n"


def test_simulator_process_is_logged_and_stopped_on_timeout():
    with tempfile.TemporaryDirectory() as folder:
        log = os.path.join(folder, "run.log")
        assert pt._run_logged([sys.executable, "-c", "import os; print('in', os.getcwd()); raise SystemExit(3)"],
                              log, 30) == 3
        with open(log) as f:
            assert f.read().strip() == f"in {pt.PROJECT_ROOT}", "runs from the myGym folder, output in the log"

        # a run over its time limit is stopped together with the process it started
        pid_file = os.path.join(folder, "pid")
        started = time.time()
        assert pt._run_logged([sys.executable, "-c", SLEEPER, pid_file], log, 2) is None
        assert time.time() - started < 15
        with open(pid_file) as f:
            assert _wait_until_gone(int(f.read())), "a process started by the stopped run is still going"
        assert not pt._running


def test_interrupt_stops_the_simulator_runs():
    with tempfile.TemporaryDirectory() as folder:
        started_files = [os.path.join(folder, f"started_{n}") for n in range(4)]
        pid_files = [os.path.join(folder, f"pid_{n}") for n in range(4)]

        def stage(n, setup):
            if n == 0:  # ends at once, which triggers the interrupt below
                return pt._run_logged([sys.executable, "-c", "pass"], os.path.join(folder, "log_0"), 30)
            open(started_files[n], "w").close()
            return pt._run_logged([sys.executable, "-c", SLEEPER, pid_files[n]], os.path.join(folder, f"log_{n}"), 60)

        def interrupt(n):
            deadline = time.time() + 10
            while not os.path.exists(pid_files[1]) and time.time() < deadline:
                time.sleep(0.05)  # let the long run get going first
            raise KeyboardInterrupt

        started = time.time()
        try:
            pt.run_in_parallel(stage, [0, 1, 2, 3], None, 2, interrupt)
        except KeyboardInterrupt:
            pass
        else:
            raise AssertionError("the interrupt was swallowed")
        finally:
            pt._stopping.clear()
        assert time.time() - started < 30, "the interrupted run waited for its simulator runs"
        assert not pt._running
        with open(pid_files[1]) as f:
            assert _wait_until_gone(int(f.read())), "a simulator run survived the interrupt"
        for pid_file in pid_files[2:]:
            if os.path.exists(pid_file):
                with open(pid_file) as f:
                    assert _wait_until_gone(int(f.read()))
        with open(os.path.join(folder, "log_1")) as f:
            assert f.read().strip() == "started"

    # afterwards runs can be started again
    with tempfile.TemporaryDirectory() as folder:
        done = []
        pt.run_in_parallel(lambda n, setup: pt._run_logged([sys.executable, "-c", "pass"],
                                                           os.path.join(folder, f"log_{n}"), 30),
                           [0, 1, 2], None, 2, done.append)
        assert sorted(done) == [0, 1, 2]


# ---------- train.py ----------

def test_training_keeps_a_log_folder_given_explicitly():
    from myGym.train import automatic_argument_assignment

    def arguments(**extra):
        return dict({"task_type": "AG", "robot": "g1", "max_episode_steps": 512,
                     "max_velocity": 1, "max_force": 70}, **extra)
    assert automatic_argument_assignment(arguments(logdir="/tmp/mine"), keep_logdir=True)["logdir"] == "/tmp/mine"
    # the default stays as it was: a folder named after the robot and the task type
    assert automatic_argument_assignment(arguments(logdir="/tmp/mine"))["logdir"] == "./trained_models/g1/AG"
    assert automatic_argument_assignment(arguments(), keep_logdir=True)["logdir"] == "./trained_models/g1/AG"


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
