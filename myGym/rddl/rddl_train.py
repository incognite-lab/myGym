"""
Generate tasks with the bundled RDDL/PRAG generator, check each one with the oraculum and
train the feasible ones. Everything is configured in rddl_config.json.

    python rddl/rddl_train.py                    # generate, check, train (run from myGym/myGym)
    python rddl/rddl_train.py --dry-run          # generate and check only
    python rddl/rddl_train.py --reuse-tasks feasible   # train what an earlier run found feasible

Stages:
  1. generate    rddl/generate.py writes generated_tasks.yaml
  2. filter      tasks that cannot be translated, go in circles or repeat another task are removed
  3. translate   each task becomes a myGym config (rddl_to_mygym.py)
  4. check       the oraculum runs the task; it is feasible if enough episodes succeed
  5. train       train.py is started for every feasible task
"""

import argparse
import collections
import contextlib
import csv
import glob
import json
import math
import os
import subprocess
import sys
import tempfile
import yaml

from myGym.rddl.rddl_filters import filter_tasks
from myGym.rddl.rddl_to_mygym import (RDDL_DIR, CONFIG_PATH, TASKS_PATH, TaskTranslationError,
                                      build_config_from_task)

# Feasibility check defaults, overridden by "feasibility_trials" /
# "feasibility_min_success_rate" in the config.
DEFAULT_FEASIBILITY_TRIALS = 10
DEFAULT_MIN_SUCCESS_RATE = 0.6

PROJECT_ROOT = os.path.dirname(RDDL_DIR)
GENERATOR_SCRIPT = os.path.join(RDDL_DIR, "rddl", "generate.py")
# The bundled generator is a plain source tree (not pip-installed): its "rddl" package lives here.
GENERATOR_SRC = os.path.join(RDDL_DIR, "rddl", "src")
TEST_SCRIPT = os.path.join(PROJECT_ROOT, "test.py")
TRAIN_SCRIPT = os.path.join(PROJECT_ROOT, "train.py")
ORACULUM_RESULTS_DIR = os.path.join(PROJECT_ROOT, "oraculum_results")
GENERATED_CONFIGS_DIR = os.path.join(RDDL_DIR, "generated_configs")


def _generator_env() -> dict:
    """Environment for the generator subprocess, with the bundled "rddl" package importable.

    The bundled sources go first on PYTHONPATH so that they win over any other "rddl" that
    happens to be importable (another checkout, or the myGym/rddl folder itself, which Python
    would otherwise pick up as an empty namespace package).
    """
    env = dict(os.environ)
    inherited = env.get("PYTHONPATH")
    env["PYTHONPATH"] = GENERATOR_SRC if not inherited else os.pathsep.join([GENERATOR_SRC, inherited])
    return env


def run_generator(settings: dict, output: str, seed: int = None) -> subprocess.CompletedProcess:
    """Run the bundled generator once, writing the tasks it samples to output.

    settings holds the generator keys of a pipeline config (sequence_lengths, n_repeats,
    method, allowed_actions, allowed_entities, action_weights, object_weights, weight_mode,
    sample_single_object_per_class, add_robots, retry_ad_infinitum); a missing key takes the
    default used here. seed makes the sampling repeatable: the same seed gives the same tasks
    in every run. The output (stdout, stderr) is captured in the returned object.
    """
    def flags(flag, values): return sum([[flag, str(v)] for v in values], [])
    def bool_flag(true_flag, false_flag, value): return [true_flag] if value else [false_flag]

    actions = settings.get("allowed_actions", [])
    # a plan starts by approaching an object; nothing else is possible from the initial state
    first_action = [a for a in actions if a.lower() == "approach"] or ([] if actions else ["Approach"])
    cmd = (
        [sys.executable, GENERATOR_SCRIPT]
        + flags("-l", settings.get("sequence_lengths", [4]))
        + ["-n", str(settings.get("n_repeats", 1))]
        + ["-m", settings.get("method", "one-shot")]
        + flags("-a", actions)
        + flags("-e", settings.get("allowed_entities", []))
        + flags("-W", settings.get("action_weights") or [])
        + flags("-O", [f"{n}={w}" for n, w in (settings.get("object_weights") or {}).items()])
        + flags("-w", settings.get("weight_mode") or [])
        + bool_flag("--single-object", "--multi-object", settings.get("sample_single_object_per_class", False))
        + bool_flag("--robots", "--no-robots", settings.get("add_robots", True))
        + bool_flag("--retry", "--no-retry", settings.get("retry_ad_infinitum", True))
        + flags("-i", first_action)
        + ([] if seed is None else ["-s", str(seed)])
        + ["-D", "detailed", "--output", output]
    )
    return subprocess.run(cmd, cwd=os.path.dirname(GENERATOR_SCRIPT), env=_generator_env(),
                          capture_output=True, text=True)


def generate_tasks(config_path: str = CONFIG_PATH, output: str = TASKS_PATH) -> int:
    """Run the RDDL generator using params from config_body, writing results to output."""
    with open(config_path) as f:
        cfg = json.load(f)
    result = run_generator(cfg, output)
    if result.returncode != 0:
        tail = "\n".join((result.stdout + result.stderr).splitlines()[-50:])
        print(f"Generator failed:\n{tail}")
    return result.returncode


def filter_generated_tasks(tasks_yaml_path: str = TASKS_PATH, config_path: str = CONFIG_PATH) -> dict:
    """Remove the tasks that are not worth a feasibility check from a freshly generated YAML.

    Removed are tasks the translation rejects, sequences that go in circles (config key
    "filter_degenerate", default true) and repetitions of an earlier task (config key
    "dedupe": "task" (default, same actions on the same kinds of objects), "chain" (same
    action sequence) or "none"). The YAML is rewritten in place; the counts are stored in
    its metadata under "filtered" and returned.
    """
    with open(config_path) as f:
        cfg = json.load(f)
    with open(tasks_yaml_path) as f:
        data = yaml.safe_load(f)

    kept, dropped = filter_tasks(
        data["tasks"],
        dedupe=cfg.get("dedupe", "task"),
        drop_degenerate=cfg.get("filter_degenerate", True),
        validate=lambda task: build_config_from_task(task, config_path),
    )
    counts = collections.Counter(kind for _length, _idx, kind, _reason in dropped)
    summary = {
        "generated": sum(len(task_list) for task_list in data["tasks"].values()),
        "kept": sum(len(task_list) for task_list in kept.values()),
        "invalid": counts["invalid"],
        "degenerate": counts["degenerate"],
        "duplicate": counts["duplicate"],
    }
    invalid_reasons = sorted({reason for _length, _idx, kind, reason in dropped if kind == "invalid"})
    if invalid_reasons:
        summary["invalid_reasons"] = invalid_reasons

    data["tasks"] = kept
    metadata = data.setdefault("metadata", {})
    metadata["filtered"] = summary
    metadata["total_tasks"] = summary["kept"]
    with open(tasks_yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(data, f, allow_unicode=True, sort_keys=False)
    return summary


def _describe_filtering(summary: dict) -> str:
    text = (f"Generated {summary['generated']} tasks, kept {summary['kept']}: removed "
            f"{summary['degenerate']} going in circles, {summary['duplicate']} repeated, "
            f"{summary['invalid']} not translatable.")
    for reason in summary.get("invalid_reasons", []):
        text += f"\n  not translatable: {reason}"
    return text


def mark_task(tasks_yaml_path: str, length, idx: int, feasible: bool, success_rate: float = None) -> None:
    """Set the feasible flag on a single task in the YAML (true/false; absent = untested).

    success_rate, when given, is stored next to it as "oracle_success_rate".
    """
    with open(tasks_yaml_path) as f:
        data = yaml.safe_load(f)
    data["tasks"][length][idx]["feasible"] = feasible
    if success_rate is not None:
        data["tasks"][length][idx]["oracle_success_rate"] = round(success_rate, 3)
    with open(tasks_yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(data, f, allow_unicode=True, sort_keys=False)


def iter_tasks(tasks_yaml_path: str, status: str = "all"):
    """Yield (length, idx, task) for tasks in the YAML.

    status: 'all' | 'untested' (feasible field absent) | 'feasible' (feasible == True)
    """
    with open(tasks_yaml_path) as f:
        data = yaml.safe_load(f)
    for length, task_list in data["tasks"].items():
        for idx, task in enumerate(task_list):
            f = task.get("feasible")
            if status == "untested" and f is not None:
                continue
            if status == "feasible" and f is not True:
                continue
            yield length, idx, task


def write_config(config: dict, output_path: str) -> str:
    # test.py/train.py currently only accept a config file path
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4)
    return output_path


def parse_oraculum_results(results_dir: str):
    """Read the most recent oraculum results*.csv, returning (success_count, failed_subtask_sequences, error)."""
    result_files = glob.glob(os.path.join(results_dir, "results*.csv"))
    if not result_files:
        return 0, [], "No results CSV file was created"

    latest_file = max(result_files, key=os.path.getctime)
    success_count = 0
    failed_subtask_sequences = []
    try:
        with open(latest_file, "r") as f:
            reader = csv.DictReader(f)
            for run_idx, row in enumerate(reader, 1):
                if row["Success"].strip() == "True":
                    success_count += 1
                else:
                    failed_subtask_sequences.append((run_idx, row["Subtasks"].strip()))
    except Exception as e:
        return 0, [], f"Failed to parse results file: {e}"

    return success_count, failed_subtask_sequences, None


def run_test(config_path: str, args: list = None, capture_output: bool = False,
             timeout: float = None) -> subprocess.CompletedProcess:
    """Run test.py against config_path.

    args: raw CLI args (test.py's own argparse interprets them).
    capture_output: capture stdout/stderr as text instead of printing to the terminal.
    timeout: forwarded to subprocess.run.
    """
    cmd = [sys.executable, TEST_SCRIPT, "-cfg", config_path] + (args or [])
    return subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=capture_output,
                          text=capture_output, timeout=timeout)


def run_train(config_path: str, args: list = None) -> int:
    """Run train.py against config_path."""
    cmd = [sys.executable, TRAIN_SCRIPT, "-cfg", config_path] + (args or [])
    result = subprocess.run(cmd, cwd=PROJECT_ROOT)
    return result.returncode


def first_unsolved_stage(subtasks: str) -> str:
    """'A: True, G: True, M: False, D: False' -> 'M': the stage an episode got stuck in."""
    for part in (subtasks or "").split(","):
        stage, _, status = part.partition(":")
        if status.strip() != "True":
            return stage.strip() or "?"
    return "?"


def _feasibility_timeout(config_path: str, trials: int) -> float:
    """Time limit for one check: start-up plus a generous budget for episodes that run to the step limit."""
    try:
        with open(config_path) as f:
            max_episode_steps = int(json.load(f).get("max_episode_steps", 1024))
    except (OSError, ValueError, TypeError):
        max_episode_steps = 1024
    return 60 + trials * max_episode_steps * 0.01


def check_feasibility(config_path: str, args: list = None, trials: int = DEFAULT_FEASIBILITY_TRIALS,
                      min_success_rate: float = DEFAULT_MIN_SUCCESS_RATE, timeout: float = None):
    """
    Check config feasibility with oraculum before training.

    The task is feasible if the oraculum solves it in at least min_success_rate of the
    trials. A rate over several episodes is used rather than "all of a few": even a sound
    task fails now and then (an object placed where the arm cannot quite reach it, an object
    rolling away after a drop), so demanding every episode rejects good tasks by chance.

    Returns (feasible: bool, success_count: int or None, error: str or None); success_count is
    None when the check produced no episode results at all (crash, timeout).
    """
    os.makedirs(ORACULUM_RESULTS_DIR, exist_ok=True)
    for stale_file in glob.glob(os.path.join(ORACULUM_RESULTS_DIR, "results*.csv")):
        os.remove(stale_file)

    oraculum_args = (args or []) + [
        "-ct", "oraculum",
        "-ba", "absolute_gripper",
        "--eval_episodes", str(trials),
        "-rr", "True",  # Enable results report
    ]
    if timeout is None:
        timeout = _feasibility_timeout(config_path, trials)

    try:
        result = run_test(config_path, oraculum_args, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return False, None, f"Feasibility check timed out after {timeout:.0f} seconds"

    success_count, failed_subtasks, parse_error = parse_oraculum_results(ORACULUM_RESULTS_DIR)
    if parse_error:
        stderr_tail = "\n".join((result.stderr or "").strip().splitlines()[-8:])
        return False, None, stderr_tail or parse_error

    min_success = math.ceil(trials * min_success_rate - 1e-9)
    if success_count < min_success:
        stuck = collections.Counter(first_unsolved_stage(subtasks) for _run, subtasks in failed_subtasks)
        stuck_at = ", ".join(f"{stage} x{count}" for stage, count in stuck.most_common())
        return False, success_count, (f"only {success_count}/{trials} oraculum episodes succeeded "
                                      f"(at least {min_success} required); stuck at: {stuck_at}")

    return True, success_count, None


def _task_selected(task: dict, select: str) -> bool:
    """Whether `select` ('untested' | 'feasible' | 'both') selects this task.
    Tasks already marked infeasible are never selected.
    """
    feasible = task.get("feasible")
    if feasible is False:
        return False
    if select == "untested":
        return feasible is None
    if select == "feasible":
        return feasible is True
    return True  # select == "both"


@contextlib.contextmanager
def _temp_config_file(config: dict):
    """Write config to a temp file and yield its path (test.py/train.py take a config path)."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        yield write_config(config, os.path.join(tmp_dir, "config.json"))


def _maybe_save_config(config: dict, length, idx: int, save_mode: str, feasible: bool) -> None:
    """Persist a copy of config to generated_configs/, per save_mode:

    'none' (default) -> never; 'all' -> always; 'feasible' -> only if feasible is True.
    """
    if save_mode == "none" or (save_mode == "feasible" and not feasible):
        return
    os.makedirs(GENERATED_CONFIGS_DIR, exist_ok=True)
    config_path = os.path.join(GENERATED_CONFIGS_DIR, f"{config['task_type']}_len{length}_idx{idx}.json")
    write_config(config, config_path)


def _should_generate(reuse: bool, tasks_yaml_path: str) -> bool:
    if reuse and os.path.exists(tasks_yaml_path):
        return False
    return True


def _parse_args():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--reuse-tasks", dest="select", default=None, choices=["untested", "feasible", "both"],
                        help="Reuse generated_tasks.yaml (skip regeneration unless missing); act on: "
                             "untested (new only), feasible (retrain), or both.")
    parser.add_argument("--save-configs", default="none", choices=["none", "all", "feasible"],
                        help=f"Persist configs to {GENERATED_CONFIGS_DIR}/: none (default), all, "
                             "or only those that pass the feasibility check.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Run only feasibility checks without training.")
    # Unrecognized flags (e.g. -e, -ct) fall through to `remaining` and get forwarded as-is.
    return parser.parse_known_args()


def main():
    args, remaining = _parse_args()
    select = args.select or "untested"
    with open(CONFIG_PATH) as f:
        cfg = json.load(f)
    trials = int(cfg.get("feasibility_trials", DEFAULT_FEASIBILITY_TRIALS))
    min_success_rate = float(cfg.get("feasibility_min_success_rate", DEFAULT_MIN_SUCCESS_RATE))

    if _should_generate(args.select is not None, TASKS_PATH):
        if generate_tasks() != 0:
            print("Task generation failed.")
            sys.exit(1)
        summary = filter_generated_tasks()
        print(_describe_filtering(summary))
        if summary["kept"] == 0:
            print("No usable task was generated.")
            sys.exit(1)

    for length, idx, task in iter_tasks(TASKS_PATH, status="all"):
        if not _task_selected(task, select):
            continue

        try:
            config = build_config_from_task(task)
        except TaskTranslationError as error:
            # can only happen for a reused YAML: fresh ones are filtered right after generation
            print(f"Task [{length}][{idx}] cannot be translated to a myGym config: {error}")
            mark_task(TASKS_PATH, length, idx, False)
            continue
        label = f"Task [{length}][{idx}] {config['task_type']}"

        with _temp_config_file(config) as config_path:
            if task.get("feasible") is True:
                feasible, status = True, "already marked feasible"
            else:
                feasible, n, err = check_feasibility(config_path, remaining, trials, min_success_rate)
                mark_task(TASKS_PATH, length, idx, feasible, success_rate=None if n is None else n / trials)
                status = (f"feasibility check passed ({n}/{trials} oraculum episodes)" if feasible
                          else f"feasibility check failed: {err}")

            _maybe_save_config(config, length, idx, args.save_configs, feasible)

            if not feasible:
                print(f"{label} {status}.")
                continue

            if args.dry_run:
                print(f"{label} {status}, dry run: skipping training.")
                continue

            print(f"{label} {status}, starting training.")
            run_train(config_path, remaining)

    sys.exit(0)


if __name__ == "__main__":
    main()