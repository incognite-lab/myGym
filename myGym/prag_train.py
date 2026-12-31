"""
Automatic PRAG-style task trainer.

Name a robot, a few objects, the predicates to check and the protoactions to combine. The
script creates protoaction sequences from them, checks each one symbolically and in the
simulator, trains every scenario that passes and prints the success rates:

    python prag_train.py                      # uses rddl/prag_simple.json (run from myGym/myGym)
    python prag_train.py -cfg my_setup.json
    python prag_train.py --check-only         # stop before training
    python prag_train.py --jobs 2             # simulator runs and trainings done at the same time

Stages
  1. create     the bundled RDDL/PRAG generator samples protoaction sequences; every distinct
                one (the same protoactions on the same kinds of objects count once) is a scenario
  2. symbolic   a scenario passes if it does not go in circles and can be set up as a myGym task
  3. oraculum   the oraculum runs each scenario in the simulator; it passes if enough episodes succeed
  4. train      every scenario that passed is trained with train.py and evaluated

Config keys (see rddl/prag_simple.json)
  robot, objects, protoactions       what the scenarios are built from
  predicates                         what the simulator checks after each protoaction
  sequence_length, scenarios         protoactions per scenario, and how many scenarios to take on
  oraculum_episodes, oraculum_min_success_rate
  train_steps, eval_episodes
Optional: base_config (myGym settings shared by all scenarios, default rddl/rddl_config.json),
jobs, max_samples, output_dir, and any key of the base config to override it for this run
(algo, seed, max_episode_steps, max_velocity, ...).

Everything a run produces is kept in <output_dir>/<config name>_<date>_<time>/: results.json,
the generated tasks, and one folder per scenario with its myGym config, logs and trained model.
"""

import argparse
import collections
import concurrent.futures
import dataclasses
import datetime
import glob
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time

import commentjson
import yaml

from myGym.rddl.rddl_filters import find_degeneracy, task_signature
from myGym.rddl.rddl_to_mygym import (ACTION_TO_CODE, CHECKABLE_PREDICATES, GENERATION_ONLY_KEYS,
                                      TaskTranslationError, build_config_from_task)
from myGym.rddl.rddl_train import first_unsolved_stage, parse_oraculum_results, run_generator, write_config

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG = os.path.join(PROJECT_ROOT, "rddl", "prag_simple.json")
TEST_SCRIPT = os.path.join(PROJECT_ROOT, "test.py")
TRAIN_SCRIPT = os.path.join(PROJECT_ROOT, "train.py")
OBJECTS_DIR = os.path.join(PROJECT_ROOT, "envs", "objects")

# The generator's own names for the robot's gripper and for the angle of a Rotate.
GENERATOR_GRIPPER = "TiagoGripper"
GENERATOR_ROTATION = "RandomRotation"

REQUIRED_KEYS = ("robot", "objects", "predicates", "protoactions")
DEFAULTS = {
    "base_config": os.path.join("rddl", "rddl_config.json"),
    "sequence_length": 5,
    "scenarios": 10,
    "oraculum_episodes": 10,
    "oraculum_min_success_rate": 0.6,
    "train_steps": 10000,
    "eval_episodes": 10,
    "max_samples": 6000,
    "jobs": None,
    "output_dir": os.path.join("trained_models", "prag"),
}

# Sequences asked from the generator per call, and how many further sequences without a new
# usable scenario end the sampling (the scenarios the config allows may be fewer than wanted).
SAMPLES_PER_ROUND = 300
SAMPLING_PATIENCE = 1500


class SetupError(Exception):
    """The config cannot be used, or the scenarios could not be created from it."""


# ---------- config ----------

def _names(raw: dict, key: str) -> list:
    value = raw[key]
    if not isinstance(value, list) or not value or not all(isinstance(v, str) and v.strip() for v in value):
        raise SetupError(f'"{key}" must be a list of names, e.g. {json.dumps(_EXAMPLES[key])}')
    names = [v.strip() for v in value]
    repeated = sorted({n for n in names if names.count(n) > 1})
    if repeated:
        raise SetupError(f'"{key}" lists {", ".join(repeated)} more than once')
    return names


_EXAMPLES = {
    "objects": ["apple", "tuna_can"],
    "predicates": ["GripperAt", "IsHolding", "Near"],
    "protoactions": ["approach", "grasp", "move", "drop", "withdraw"],
}


def _object_model_exists(name: str) -> bool:
    """Whether myGym has a model of the object (looked up the way the environment does it)."""
    for dirpath, _dirnames, filenames in os.walk(OBJECTS_DIR):
        if "_old" not in dirpath and "urdf" in dirpath and any(f.startswith(name + ".") for f in filenames):
            return True
    return False


def _check_robot(robot) -> None:
    from myGym.utils.helpers import get_gripper_dict, get_robot_dict
    robots, grippers = get_robot_dict(), get_gripper_dict()
    if robot not in robots:
        raise SetupError(f'unknown robot "{robot}"; myGym knows: {", ".join(sorted(robots))}')
    if robot not in grippers:
        raise SetupError(f'robot "{robot}" has no gripper defined in myGym, so it cannot grasp; '
                         f'robots with a gripper: {", ".join(sorted(grippers))}')


def _resolve(path: str) -> str:
    """Paths in a config are relative to the myGym folder this script is in."""
    return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)


def load_setup(path: str) -> tuple:
    """Read a trainer config; returns (setup, base).

    setup holds the trainer's own keys with the defaults filled in. base is the myGym config
    every scenario starts from: the base config file with this config's overrides applied.
    """
    try:
        with open(path, encoding="utf-8") as f:
            raw = commentjson.load(f)
    except OSError as error:
        raise SetupError(f"cannot read the config: {error}")
    except Exception as error:  # commentjson raises its own parser errors
        raise SetupError(f"{path} is not valid JSON: {error}")
    if not isinstance(raw, dict):
        raise SetupError(f"{path} must hold a JSON object")
    missing = [key for key in REQUIRED_KEYS if key not in raw]
    if missing:
        raise SetupError(f'the config lacks {", ".join(missing)}')

    base_path = _resolve(raw.get("base_config", DEFAULTS["base_config"]))
    try:
        with open(base_path, encoding="utf-8") as f:
            base = commentjson.load(f)
    except Exception as error:
        raise SetupError(f"cannot read the base config {base_path}: {error}")

    generator_keys = sorted(key for key in raw if key in GENERATION_ONLY_KEYS)
    if generator_keys:
        raise SetupError(f'{", ".join(generator_keys)}: these keys of rddl_config.json are not used here; '
                         'set "protoactions", "objects", "sequence_length" and "scenarios" instead')
    unknown = sorted(key for key in raw if key not in REQUIRED_KEYS and key not in DEFAULTS and key not in base)
    if unknown:
        raise SetupError(f'unknown key(s) {", ".join(unknown)}; the trainer\'s own keys are '
                         f'{", ".join(REQUIRED_KEYS + tuple(DEFAULTS))}, any other key must exist in the base config')

    setup = dict(DEFAULTS)
    for key, value in raw.items():
        if key in DEFAULTS:
            setup[key] = value
        elif key not in REQUIRED_KEYS:
            base[key] = value  # a myGym setting overridden for this run
    setup["config_name"] = os.path.splitext(os.path.basename(path))[0]
    setup["base_config"] = base_path

    if not isinstance(raw["robot"], str):
        raise SetupError('"robot" must be the name of one robot, e.g. "g1"')
    _check_robot(raw["robot"])
    setup["robot"] = base["robot"] = raw["robot"]

    setup["objects"] = _names(raw, "objects")
    without_model = [name for name in setup["objects"] if not _object_model_exists(name)]
    if without_model:
        raise SetupError(f'no object model (urdf) in myGym for: {", ".join(without_model)}')

    setup["predicates"] = _names(raw, "predicates")
    unknown = [name for name in setup["predicates"] if name not in CHECKABLE_PREDICATES]
    if unknown:
        raise SetupError(f'unknown predicate(s) {", ".join(unknown)}; the generated tasks can be checked with: '
                         f'{", ".join(CHECKABLE_PREDICATES)}')

    setup["protoactions"] = [name.lower() for name in _names(raw, "protoactions")]
    unknown = [name for name in setup["protoactions"] if name not in ACTION_TO_CODE]
    if unknown:
        raise SetupError(f'unknown protoaction(s) {", ".join(unknown)}; choose from: {", ".join(ACTION_TO_CODE)}')
    if "approach" not in setup["protoactions"]:
        raise SetupError('"protoactions" must include approach: every sequence starts by approaching an object')

    for key in ("sequence_length", "scenarios", "oraculum_episodes", "train_steps", "eval_episodes", "max_samples"):
        if isinstance(setup[key], bool) or not isinstance(setup[key], int) or setup[key] < 1:
            raise SetupError(f'"{key}" must be a whole number of 1 or more')
    rate = setup["oraculum_min_success_rate"]
    if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not 0 < rate <= 1:
        raise SetupError('"oraculum_min_success_rate" must be a number above 0 and at most 1')
    if setup["jobs"] is not None and (isinstance(setup["jobs"], bool) or not isinstance(setup["jobs"], int)
                                      or setup["jobs"] < 1):
        raise SetupError('"jobs" must be a whole number of 1 or more')

    # train.py evaluates every eval_freq steps: once before training and once after it
    base["steps"] = base["eval_freq"] = setup["train_steps"]
    base["eval_episodes"] = setup["eval_episodes"]
    return setup, base


def default_jobs() -> int:
    """Simulator runs done at the same time: a third of the cores, at most four."""
    return max(1, min(4, (os.cpu_count() or 1) // 3))


# ---------- scenarios ----------

@dataclasses.dataclass
class Scenario:
    task: dict                       # the generator's record of the sequence
    config: dict                     # the myGym config built from it
    name: str                        # e.g. "AGMDW apple -> banana"
    number: int = 0
    folder: str = ""
    feasible: bool = None            # verdict of the oraculum check (None: not checked)
    oraculum_successes: int = None
    oraculum_note: str = ""
    evaluation: dict = None          # result of the evaluation after training
    training_note: str = ""

    @property
    def config_path(self) -> str:
        return os.path.join(self.folder, "config.json")


def _scenario_name(task: dict, config: dict) -> str:
    objects = config["task_objects"][0]
    name = f'{config["task_type"]} {objects["init"]["urdf_name"]}'
    if any("location" in step["action_objects"] for step in task["sequence"]):
        name += f' -> {objects["goal"]["urdf_name"]}'
    return name


def _generator_settings(setup: dict, count: int) -> dict:
    entities = [GENERATOR_GRIPPER] + setup["objects"]
    if "rotate" in setup["protoactions"]:
        entities.append(GENERATOR_ROTATION)  # a Rotate turns the object to an angle
    return {
        "sequence_lengths": [setup["sequence_length"]],
        "n_repeats": count,
        "allowed_actions": [name.capitalize() for name in setup["protoactions"]],
        "allowed_entities": entities,
    }


def _sample_sequences(setup: dict, count: int, seed: int) -> list:
    """One call of the generator: `count` sampled sequences of the configured length."""
    with tempfile.TemporaryDirectory() as folder:
        output = os.path.join(folder, "sampled.yaml")
        result = run_generator(_generator_settings(setup, count), output, seed=seed)
        if result.returncode != 0 or not os.path.exists(output):
            tail = "\n".join((result.stdout + result.stderr).strip().splitlines()[-6:])
            raise SetupError(f"the generator could not create sequences:\n{tail}")
        with open(output) as f:
            tasks = (yaml.safe_load(f).get("tasks") or {}).get(setup["sequence_length"], [])
    if not tasks:
        raise SetupError(f'the generator returned no sequence of length {setup["sequence_length"]}')
    return tasks


def create_scenarios(setup: dict, base: dict) -> tuple:
    """Stages 1 and 2: sample sequences and keep the scenarios that pass the symbolic checks.

    Sequences are sampled in rounds until setup["scenarios"] of them pass, the last
    SAMPLING_PATIENCE samples brought nothing new, or setup["max_samples"] is reached.
    Returns (scenarios that passed, statistics).
    """
    seed = base.get("seed") if isinstance(base.get("seed"), int) else 1
    seen, passed = set(), []
    stats = {"sampled": 0, "created": 0, "loops": 0, "not_runnable": 0, "reasons": collections.Counter()}
    last_gain = round_number = 0

    while stats["sampled"] < setup["max_samples"]:
        count = min(SAMPLES_PER_ROUND, setup["max_samples"] - stats["sampled"])
        tasks = _sample_sequences(setup, count, seed + round_number)

        for task in tasks:
            stats["sampled"] += 1
            signature = task_signature(task)
            if signature in seen:
                continue
            seen.add(signature)
            if find_degeneracy(task):
                stats["loops"] += 1
                continue
            try:
                config = build_config_from_task(task, base_config=base, checked_predicates=setup["predicates"])
            except TaskTranslationError as error:
                stats["not_runnable"] += 1
                stats["reasons"][error.reason] += 1
                continue
            passed.append(Scenario(task=task, config=config, name=_scenario_name(task, config)))
            last_gain = stats["sampled"]

        round_number += 1
        if len(passed) >= setup["scenarios"] or stats["sampled"] - last_gain >= SAMPLING_PATIENCE:
            break

    stats["created"] = len(seen)
    stats["passed"] = len(passed)
    stats["sampled_since_last_new"] = stats["sampled"] - last_gain
    return passed, stats


def chain_family(setup: dict, max_length: int = 8, samples: int = 600, seed: int = 1) -> dict:
    """The protoaction sequences the generator gives for a setup, length by length, without the simulator.

    For every length from 1 on, `samples` sequences are sampled and those that go in circles are
    left out (find_degeneracy). What is left is counted once per order of protoactions, whatever
    the objects ("AGM" for approach, grasp, move). The search ends at the first length above 1 that
    gives no sequence, or at max_length.

    Returns {"chains": [code, ...] ordered by length and then by letters,
             "lengths": {length: {"sampled", "orders_sampled", "in_circles", "kept": {code: tasks}}}}
    where "tasks" is the number of distinct tasks of a chain (the same chain on other kinds of objects).
    """
    lengths, chains = {}, []
    for length in range(1, max_length + 1):
        orders, kept = collections.Counter(), collections.OrderedDict()
        sampled, rounds = 0, 0
        while sampled < samples:
            count = min(SAMPLES_PER_ROUND, samples - sampled)
            for task in _sample_sequences(dict(setup, sequence_length=length), count, seed + rounds):
                code = "".join(ACTION_TO_CODE[action.lower()] for action in task["action_list"])
                orders[code] += 1
                if find_degeneracy(task) is None:
                    kept.setdefault(code, set()).add(task_signature(task))
            sampled += count
            rounds += 1
        lengths[length] = {"sampled": sampled, "orders_sampled": len(orders), "in_circles": len(orders) - len(kept),
                           "kept": {code: len(kept[code]) for code in sorted(kept)}}
        chains += sorted(kept)
        if length > 1 and not kept:
            break
    return {"chains": chains, "lengths": lengths}


def select_scenarios(passed: list, wanted: int) -> list:
    """Take up to `wanted` scenarios, going round the different protoaction sequences in turn."""
    by_sequence = collections.OrderedDict()
    for scenario in passed:
        by_sequence.setdefault(scenario.config["task_type"], []).append(scenario)
    selected = []
    while len(selected) < wanted and any(by_sequence.values()):
        for group in by_sequence.values():
            if group and len(selected) < wanted:
                selected.append(group.pop(0))
    selected.sort(key=lambda scenario: scenario.name)
    for number, scenario in enumerate(selected, start=1):
        scenario.number = number
    return selected


def prepare_folders(scenarios: list, run_dir: str) -> None:
    """Give every scenario its folder and write its myGym config there."""
    for scenario in scenarios:
        slug = re.sub(r"[^A-Za-z0-9_]+", "-", scenario.name.replace(" -> ", "-to-").replace(" ", "_")).strip("-")
        scenario.folder = os.path.join(run_dir, f"{scenario.number:02d}_{slug}")
        os.makedirs(scenario.folder, exist_ok=True)
        write_config(scenario.config, scenario.config_path)


# ---------- simulator stages ----------

_running = set()                 # simulator processes that have not ended yet
_running_lock = threading.Lock()
_stopping = threading.Event()    # set while a run is being abandoned: nothing new is started


def _stop(process) -> None:
    """End a simulator process together with everything it started."""
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    process.wait()


def stop_running() -> None:
    """Abandon the run: end every simulator process still going and start no further one."""
    _stopping.set()
    with _running_lock:
        processes = list(_running)
    for process in processes:
        _stop(process)


def _run_logged(cmd: list, log_path: str, timeout: float):
    """Run cmd from the myGym folder with its output in log_path.

    Returns the exit code, or None if the process was stopped because it ran longer than
    `timeout` seconds or because the run is being abandoned.
    """
    with open(log_path, "w") as log:
        if _stopping.is_set():
            return None
        # a session of its own, so that stopping it also ends whatever it started
        process = subprocess.Popen(cmd, cwd=PROJECT_ROOT, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        with _running_lock:
            _running.add(process)
        try:
            if _stopping.is_set():
                _stop(process)
                return None
            return process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            _stop(process)
            return None
        finally:
            with _running_lock:
                _running.discard(process)


def _last_line(log_path: str) -> str:
    try:
        with open(log_path, errors="replace") as f:
            lines = [line.strip() for line in f.read().splitlines() if line.strip()]
    except OSError:
        return ""
    return lines[-1][:160] if lines else ""


def needed_successes(setup: dict) -> int:
    return math.ceil(setup["oraculum_episodes"] * setup["oraculum_min_success_rate"] - 1e-9)


def check_with_oraculum(scenario: Scenario, setup: dict) -> None:
    """Stage 3 for one scenario: let the oraculum run it and record the verdict in the scenario."""
    episodes = setup["oraculum_episodes"]
    results_dir = os.path.join(scenario.folder, "oraculum")
    log_path = os.path.join(scenario.folder, "oraculum.log")
    cmd = [sys.executable, TEST_SCRIPT, "-cfg", scenario.config_path, "-ct", "oraculum", "-ba", "absolute_gripper",
           "--eval_episodes", str(episodes), "-rr", "True", "-rd", results_dir]
    # start-up plus a generous budget for episodes that run to the step limit
    timeout = 120 + episodes * int(scenario.config.get("max_episode_steps", 1024)) * 0.02
    scenario.feasible = False
    if _run_logged(cmd, log_path, timeout) is None:
        scenario.oraculum_note = f"timed out after {timeout:.0f} s"
        return
    successes, failed, error = parse_oraculum_results(results_dir)
    if error:
        scenario.oraculum_note = f"the run gave no result: {_last_line(log_path) or error}"
        return
    scenario.oraculum_successes = successes
    scenario.feasible = successes >= needed_successes(setup)
    if failed:
        stuck = collections.Counter(first_unsolved_stage(subtasks) for _run, subtasks in failed)
        scenario.oraculum_note = "stuck at " + ", ".join(f"{stage} x{count}" for stage, count in stuck.most_common())


def read_evaluation(folder: str):
    """The evaluations train.py stored under a scenario folder, as one summary dict (None if there are none).

    train.py evaluates once before training and then every eval_freq steps; the last entry is
    the result of the trained model, the first one the untrained baseline.
    """
    files = glob.glob(os.path.join(folder, "*", "evaluation_results.json"))
    if not files:
        return None
    try:
        with open(max(files, key=os.path.getmtime)) as f:
            entries = json.load(f)
        by_steps = sorted((int(re.search(r"\d+", key).group()), entry) for key, entry in entries.items())
        steps, last = by_steps[-1]
        summary = {
            "steps": steps,
            "episodes": int(last["n_eval_episodes"]),
            "successes": int(last["success_episodes_num"]),
            "success_rate": float(last["success_rate"]),
            "subgoals_finished": float(last["mean subgoals finished"]),
            "mean_reward": float(last["mean_reward"]),
        }
        if len(by_steps) > 1:
            summary["untrained_success_rate"] = float(by_steps[0][1]["success_rate"])
            summary["untrained_mean_reward"] = float(by_steps[0][1]["mean_reward"])
        return summary
    except (OSError, ValueError, KeyError, AttributeError, IndexError):
        return None


def train_and_evaluate(scenario: Scenario, setup: dict) -> None:
    """Stage 4 for one scenario: train it and record the evaluation of the trained model."""
    log_path = os.path.join(scenario.folder, "train.log")
    cmd = [sys.executable, TRAIN_SCRIPT, "-cfg", scenario.config_path, "-l", scenario.folder]
    evaluation_steps = 2 * setup["eval_episodes"] * int(scenario.config.get("max_episode_steps", 1024))
    timeout = 300 + (setup["train_steps"] + evaluation_steps) * 0.05
    exit_code = _run_logged(cmd, log_path, timeout)
    evaluation = read_evaluation(scenario.folder)
    if exit_code is None:
        scenario.training_note = f"timed out after {timeout:.0f} s"
    elif exit_code != 0:
        scenario.training_note = f"training stopped with an error: {_last_line(log_path)}"
    elif evaluation is None or evaluation["steps"] < setup["train_steps"]:
        scenario.training_note = "training ended without an evaluation of the trained model"
    else:
        scenario.evaluation = evaluation


def run_in_parallel(stage, scenarios: list, setup: dict, jobs: int, report) -> None:
    """Run stage(scenario, setup) for every scenario, `jobs` at a time; report(scenario) as each one ends.

    If the run is interrupted or a stage fails unexpectedly, the simulator processes still
    going are stopped before the error is passed on.
    """
    _stopping.clear()
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=jobs)
    try:
        futures = {pool.submit(stage, scenario, setup): scenario for scenario in scenarios}
        for future in concurrent.futures.as_completed(futures):
            future.result()
            report(futures[future])
    except BaseException:
        stop_running()
        pool.shutdown(wait=True, cancel_futures=True)
        raise
    pool.shutdown(wait=True)


# ---------- reporting ----------

def _percent(value: float) -> str:
    return f"{value:.0f} %"


def _reward(value: float) -> str:
    return f"{round(value, 2) + 0.0:.2f}"  # adding 0.0 turns a rounded "-0.00" into "0.00"


def oraculum_line(scenario: Scenario, setup: dict) -> str:
    if scenario.oraculum_successes is None:
        return f"failed: {scenario.oraculum_note}"
    text = f'{scenario.oraculum_successes}/{setup["oraculum_episodes"]}  ' + ("passed" if scenario.feasible else "failed")
    return text + (f" ({scenario.oraculum_note})" if scenario.oraculum_note else "")


def training_line(scenario: Scenario) -> str:
    result = scenario.evaluation
    if result is None:
        return scenario.training_note or "not trained"
    text = (f'success rate {_percent(result["success_rate"])} ({result["successes"]}/{result["episodes"]}), '
            f'subgoals finished {_percent(result["subgoals_finished"])}, '
            f'mean reward {_reward(result["mean_reward"])}')
    if "untrained_mean_reward" in result:
        text += f' (untrained {_reward(result["untrained_mean_reward"])})'
    return text


def describe_symbolic_check(stats: dict) -> list:
    """Lines explaining what the symbolic checker rejected."""
    lines = []
    if stats["loops"]:
        lines.append(f'{stats["loops"]:>6} rejected: they go in circles (a step changes nothing, or an earlier '
                     'state comes back)')
    if stats["not_runnable"]:
        lines.append(f'{stats["not_runnable"]:>6} rejected: they cannot be set up as a myGym task')
        for reason, count in stats["reasons"].most_common():
            lines.append(f'{"":>10}{count} x {reason}')
    return lines


def funnel_lines(stats: dict, scenarios: list, checked: bool) -> list:
    width = len("Passed the oraculum simulator checker:")
    lines = [f'{"Scenarios created:":<{width}} {stats["created"]:>5}',
             f'{"Passed the symbolic checker:":<{width}} {stats["passed"]:>5}']
    if checked:
        lines.append(f'{"Passed the oraculum simulator checker:":<{width}} '
                     f'{sum(bool(s.feasible) for s in scenarios):>5}')
    return lines


def summary_table(scenarios: list, setup: dict, trained: bool) -> list:
    name_width = max([len(s.name) for s in scenarios] + [len("scenario")])
    header = f'{"#":>3}  {"scenario":<{name_width}}  {"oraculum":<9}'
    if trained:
        header += f'  success rate after {setup["train_steps"]} steps ({setup["eval_episodes"]} episodes)'
    lines = [header]
    for scenario in scenarios:
        if scenario.oraculum_successes is None:
            oraculum = "no result"
        else:
            oraculum = f'{scenario.oraculum_successes}/{setup["oraculum_episodes"]}'
        line = f"{scenario.number:>3}  {scenario.name:<{name_width}}  {oraculum:<9}"
        if trained:
            if scenario.evaluation is not None:
                result = scenario.evaluation
                line += (f'  {_percent(result["success_rate"]):>5}  ({result["successes"]}/{result["episodes"]}), '
                         f'subgoals finished {_percent(result["subgoals_finished"])}')
            elif scenario.feasible:
                line += f"  {scenario.training_note}"
            else:
                line += "  not trained (failed the oraculum check)"
        lines.append(line)
    return lines


def save_results(run_dir: str, setup: dict, stats: dict, scenarios: list) -> str:
    """Write results.json and tasks.yaml (the generator's records of the scenarios) to the run folder."""
    results = {
        "setup": setup,
        "created": {"sequences_sampled": stats["sampled"], "scenarios_created": stats["created"]},
        "symbolic_check": {"passed": stats["passed"], "go_in_circles": stats["loops"],
                           "not_runnable_in_mygym": stats["not_runnable"], "reasons": dict(stats["reasons"])},
        "oraculum_check": {"passed": sum(bool(s.feasible) for s in scenarios),
                           "checked": sum(s.feasible is not None for s in scenarios)},
        "scenarios": [{
            "number": s.number, "name": s.name, "task_type": s.config["task_type"],
            "folder": os.path.relpath(s.folder, run_dir) if s.folder else "",
            "oraculum": {"feasible": s.feasible, "successes": s.oraculum_successes,
                         "episodes": setup["oraculum_episodes"], "note": s.oraculum_note},
            "training": s.evaluation if s.evaluation is not None else ({"note": s.training_note}
                                                                    if s.training_note else None),
        } for s in scenarios],
    }
    path = os.path.join(run_dir, "results.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)

    tasks = []  # in the format of rddl/generated_tasks.yaml, with the same marks as rddl_train.py sets
    for s in scenarios:
        task = dict(s.task, scenario=s.name)
        if s.feasible is not None:
            task["feasible"] = s.feasible
        if s.oraculum_successes is not None:
            task["oracle_success_rate"] = round(s.oraculum_successes / setup["oraculum_episodes"], 3)
        tasks.append(task)
    with open(os.path.join(run_dir, "tasks.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump({"tasks": {setup["sequence_length"]: tasks}}, f, sort_keys=False)
    return path


# ---------- main ----------

def _minutes(seconds: float) -> str:
    return f"{seconds:.0f} s" if seconds < 90 else f"{seconds / 60:.1f} min"


def _say(text: str) -> None:
    print(text, flush=True)  # progress shows up at once, also when the output goes to a file or a pipe


def _new_run_dir(setup: dict) -> str:
    """Create and return this run's own folder: <output_dir>/<config name>_<date>_<time>."""
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(_resolve(setup["output_dir"]), f'{setup["config_name"]}_{stamp}')
    attempt = 1
    while True:
        try:
            os.makedirs(path if attempt == 1 else f"{path}_{attempt}")
            return path if attempt == 1 else f"{path}_{attempt}"
        except FileExistsError:
            attempt += 1


def run(config_path: str, jobs: int = None, check_only: bool = False, out=_say) -> int:
    """Run the whole pipeline for one config; returns the process exit code.

    The code is 0 when the pipeline ran through, whatever the success rates are, and 1 when the
    config is unusable, no scenario could be created, or a training gave no result.
    """
    try:
        setup, base = load_setup(config_path)
    except SetupError as error:
        out(f"Configuration error: {error}")
        return 1
    jobs = jobs or setup["jobs"] or default_jobs()

    out(f"PRAG trainer, config {config_path}")
    out(f'  robot         {setup["robot"]}')
    out(f'  objects       {", ".join(setup["objects"])}')
    out(f'  predicates    {", ".join(setup["predicates"])}')
    out(f'  protoactions  {", ".join(setup["protoactions"])}')
    out(f'  scenarios     up to {setup["scenarios"]}, each {setup["sequence_length"]} protoactions long')

    out("\n1. Creating scenarios")
    try:
        passed, stats = create_scenarios(setup, base)
    except SetupError as error:
        out(f"   {error}")
        return 1
    scenarios = select_scenarios(passed, setup["scenarios"])
    run_dir = _new_run_dir(setup)
    prepare_folders(scenarios, run_dir)
    funnel = funnel_lines(stats, scenarios, checked=False)
    out(f'   {funnel[0]}   (distinct sequences among {stats["sampled"]} sampled)')

    out("\n2. Symbolic checker")
    out(f"   {funnel[1]}")
    for line in describe_symbolic_check(stats):
        out(f"   {line}")
    if len(scenarios) < stats["passed"]:
        out(f'   {len(scenarios)} of them are taken on ("scenarios": {setup["scenarios"]}).')
    elif stats["passed"] < setup["scenarios"]:
        if stats["sampled"] >= setup["max_samples"]:
            why = f'the limit of {setup["max_samples"]} sampled sequences ("max_samples") was reached'
        else:
            why = f'the last {stats["sampled_since_last_new"]} sampled sequences brought no further one'
        out(f'   That is fewer than the {setup["scenarios"]} asked for: {why}.')
    if not scenarios:
        out("\nNo scenario passed the symbolic checker, so there is nothing to check or train.")
        save_results(run_dir, setup, stats, scenarios)
        return 1

    name_width = max(len(s.name) for s in scenarios)

    def report(text_of):
        return lambda scenario: out(f"   {scenario.number:>3}  {scenario.name:<{name_width}}  {text_of(scenario)}")

    out(f'\n3. Oraculum check in the simulator ({setup["oraculum_episodes"]} episodes each, '
        f"passed with {needed_successes(setup)} or more)")
    started = time.time()
    run_in_parallel(check_with_oraculum, scenarios, setup, jobs, report(lambda s: oraculum_line(s, setup)))
    feasible = [s for s in scenarios if s.feasible]
    out(f"   {funnel_lines(stats, scenarios, checked=True)[2]}   ({_minutes(time.time() - started)})")
    save_results(run_dir, setup, stats, scenarios)

    trained = False
    if check_only:
        out("\n4. Training skipped (--check-only)")
    elif not feasible:
        out("\n4. Training skipped: no scenario passed the oraculum check")
    else:
        trained = True
        out(f'\n4. Training {len(feasible)} scenario(s) for {setup["train_steps"]} steps each ({base.get("algo")}), '
            f'then {setup["eval_episodes"]} evaluation episodes')
        started = time.time()
        run_in_parallel(train_and_evaluate, feasible, setup, jobs, report(training_line))
        out(f"   done in {_minutes(time.time() - started)}")

    out("\nSummary")
    for line in funnel_lines(stats, scenarios, checked=True):
        out(f"   {line}")
    if trained:
        done = sum(s.evaluation is not None for s in scenarios)
        out(f'   {"Trained and evaluated:":<{len("Passed the oraculum simulator checker:")}} {done:>5}')
    out("")
    for line in summary_table(scenarios, setup, trained):
        out(f"   {line}")
    results_path = save_results(run_dir, setup, stats, scenarios)
    out(f"\nResults: {os.path.relpath(results_path)}")
    without_result = [s for s in feasible if trained and s.evaluation is None]
    if without_result:
        out(f"{len(without_result)} training run(s) gave no result; see train.log in the scenario folder.")
        return 1
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Create, check and train protoaction scenarios (PRAG).")
    parser.add_argument("-cfg", "--config", default=DEFAULT_CONFIG, help="Trainer config (default: rddl/prag_simple.json)")
    parser.add_argument("-j", "--jobs", type=int, default=None,
                        help="Simulator runs and trainings done at the same time (default: from the config, "
                             "else about a third of the processor cores, at most 4)")
    parser.add_argument("--check-only", action="store_true", help="Create and check the scenarios, do not train")
    args = parser.parse_args(argv)
    if args.jobs is not None and args.jobs < 1:
        parser.error("--jobs must be 1 or more")

    def interrupt(signum, frame):  # a terminated run stops its simulator processes like Ctrl+C does
        raise KeyboardInterrupt
    for name in ("SIGTERM", "SIGHUP"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), interrupt)
    try:
        return run(args.config, jobs=args.jobs, check_only=args.check_only)
    except KeyboardInterrupt:
        stop_running()
        print("\nInterrupted: the simulator runs that were going have been stopped.")
        return 130


if __name__ == "__main__":
    sys.exit(main())
