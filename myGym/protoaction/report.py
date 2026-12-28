"""
Reading the results of the ProtoAction experiment: the progress table, the final evaluation with
the exchange test, statistics, figures and tables. Used through experiment.py:

    python -m myGym.protoaction.experiment status --out <folder>
    python -m myGym.protoaction.experiment final  --out <folder>
    python -m myGym.protoaction.experiment report --out <folder>

Step axes. For classical PPO and MultiPPO from scratch a task's curve is plotted against the steps
of its own training. For MultiPPO ProtoAction the first task of the curriculum (AGM) is plotted
against all steps of the curriculum so far, so the stages before it are paid for; each later task
(AGR, AGMR) against the steps of its own stage, where it starts from networks trained earlier.
The battery puts every method on one axis of all steps spent, with the tasks learned in the
order AGM, AGR, AGMR.
"""
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np

from myGym.protoaction.common import PROJECT_ROOT, TASKS, SetupError, chain_arguments, load_setup, primitive_names
from myGym.protoaction.run import METHODS, is_locked, run_folder

METHOD_ORDER = ("ppo", "scratch", "protoaction")
METHOD_NAMES = {"ppo": "PPO classical", "scratch": "MultiPPO from scratch", "protoaction": "MultiPPO ProtoAction"}
NETWORKS_STORED = {"ppo": len(TASKS), "scratch": sum(len(task) for task in TASKS), "protoaction": len(set("".join(TASKS)))}
REWARDS_BY_HAND = {"ppo": len(TASKS), "scratch": 0, "protoaction": 0}
ONE_THREAD = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
LEARNED = 80.0   # success in % at which a task counts as learned
# Curriculum runs of an experiment folder, by the folder of their runs. The first is the one of
# run.py. The second goes on from it with Rotate trained through pose steps (rotate_pose.py); where
# it exists it is the ProtoAction method of the report, and the first is shown as the runs before.
CURRICULUM_RUNS = ("protoaction", "protoaction_pose")
BEFORE = "protoaction_before"
BEFORE_NAME = "MultiPPO ProtoAction, the runs before (Rotate commands joint targets)"

# The exchange test: networks of two MultiPPO-from-scratch runs of one seed, put together without training.
EXCHANGES = [
    {"task": "AGM", "label": "A, G from the AGR run; M from the AGM run", "from": {"approach": "AGR", "grasp": "AGR", "move": "AGM"}},
    {"task": "AGR", "label": "A, G from the AGM run; R from the AGR run", "from": {"approach": "AGM", "grasp": "AGM", "rotate": "AGR"}},
    {"task": "AGMR", "label": "A, G, M from the AGM run; R from the AGR run",
     "from": {"approach": "AGM", "grasp": "AGM", "move": "AGM", "rotate": "AGR"}},
]


def read_json(path):
    with open(path, "r") as f:
        return json.load(f)


def millions(steps):
    """Steps for a table: in millions, or as they are when there are few."""
    return f"{steps:,.0f}" if steps < 100000 else f"{steps / 1e6:.2f} M"


# ----------------------------------------------------------------------------- runs of an experiment

def all_jobs(setup, seeds=None, only=None):
    """Every training run of the experiment as (method, task, seed); the long curriculum runs first."""
    seeds = seeds or setup["seeds"]
    jobs = [("protoaction", None, seed) for seed in seeds]
    jobs += [(method, task, seed) for task in TASKS for seed in seeds for method in ("ppo", "scratch")]
    if only:
        wanted = []
        for item in only:
            method, _, task = item.partition(":")
            if method not in METHODS or (task and task not in TASKS) or (task and method == "protoaction"):
                raise SetupError(f"--only {item}: use <method> or <method>:<task> with methods {sorted(METHODS)} and tasks {TASKS}.")
            wanted.append((method, task or None))
        jobs = [job for job in jobs if any(job[0] == method and (task is None or job[1] == task) for method, task in wanted)]
    return jobs


def job_name(job):
    method, task, seed = job
    return f"{method}{'/' + task if task else ''}/seed_{seed}"


def job_state(out, job):
    try:
        return read_json(os.path.join(run_folder(out, *job), "state.json"))
    except (OSError, json.JSONDecodeError):
        return None


def mean_sd(values, digits=0):
    if not len(values):
        return "–"
    if len(values) == 1:
        return f"{values[0]:.{digits}f}"
    return f"{np.mean(values):.{digits}f} ± {np.std(values, ddof=1):.{digits}f}"


class Results:
    """What the runs of an experiment folder have recorded so far."""

    def __init__(self, out, seeds=None, curriculum=None):
        self.out = os.path.abspath(out)
        # which curriculum runs stand for the ProtoAction method: the latest kind the folder has
        self.curriculum = curriculum or next(name for name in reversed(CURRICULUM_RUNS)
                                             if name == CURRICULUM_RUNS[0] or os.path.isdir(os.path.join(self.out, "runs", name)))
        self.setup = load_setup(os.path.join(self.out, "setup.json"))
        self.steps = self.setup["steps"]
        self.seeds = list(seeds or self.setup["seeds"])
        self.stages = read_json(os.path.join(self.out, "curriculum.json"))["stages"]
        self.first_task = next(chain for chain in self.stages if chain in TASKS)
        self._records, self._states = {}, {}

    def run(self, job):
        """The job as its folder is named: the curriculum runs are those chosen for this report."""
        return (self.curriculum,) + tuple(job[1:]) if job[0] == "protoaction" else job

    def state(self, job):
        if job not in self._states:
            self._states[job] = job_state(self.out, self.run(job))
        return self._states[job]

    def records(self, job):
        """Evaluation records of a run that ran all their scenes, in the order they were made."""
        if job not in self._records:
            records = []
            try:
                with open(os.path.join(run_folder(self.out, *self.run(job)), "evaluations.jsonl"), "r") as f:
                    records = [record for record in map(json.loads, f) if record.get("complete", True)]
            except OSError:
                pass
            self._records[job] = records
        return self._records[job]

    def task_points(self, method, task, seed):
        """{steps: evaluation record} of one task for one method and seed, on the step axis described above."""
        every, budget = self.steps["every"], self.steps["budget"]
        points = {}
        if method != "protoaction":
            for record in self.records((method, task, seed)):
                if record["kind"] == "evaluation" and record["chain"] == task:
                    points.setdefault(record["total_steps"], record)
            return points
        job = ("protoaction", None, seed)
        if task == self.first_task:
            for record in self.records(job):
                if record["chain"] == task and record["total_steps"] % every == 0 and record["total_steps"] <= budget:
                    points.setdefault(record["total_steps"], record)
            return points
        end = None
        for record in self.records(job):
            if record["chain"] != task or record["stage"] != task:
                continue
            if record["kind"] == "stage_start":
                points.setdefault(0, record)
            elif record["kind"] == "evaluation" and record["stage_steps"] % every == 0:
                points.setdefault(record["stage_steps"], record)
            elif record["kind"] == "stage_end":
                end = record
        if end is not None:
            points.setdefault(end["stage_steps"], end)
            # After its stage the task is not trained on: it keeps the result it left the stage with.
            for steps in range((end["stage_steps"] // every + 1) * every, budget + 1, every):
                points.setdefault(steps, dict(end, carried=True))
        return points

    def battery_points(self, method, seed):
        """{all steps spent: {task: success}} for one method and seed; only steps where every task was evaluated."""
        every, budget = self.steps["every"], self.steps["budget"]
        points = {}
        if method == "protoaction":
            for record in self.records(("protoaction", None, seed)):
                if record["chain"] in TASKS and record["total_steps"] % every == 0:
                    points.setdefault(record["total_steps"], {}).setdefault(record["chain"], record["success_rate"])
            return {steps: values for steps, values in points.items() if len(values) == len(TASKS)}
        curves = {task: self.task_points(method, task, seed) for task in TASKS}
        for steps in range(0, len(TASKS) * budget + 1, every):
            values = {}
            for index, task in enumerate(TASKS):
                # the tasks are learned one after another; a task not started yet stands at its untrained result
                record = curves[task].get(min(max(steps - index * budget, 0), budget))
                if record is not None:
                    values[task] = record["success_rate"]
            if len(values) == len(TASKS):
                points[steps] = values
        return points

    def task_curve(self, method, task):
        """Sorted [(steps, [success of every seed that has the point])] of one task and method, at the evaluation steps."""
        collected = {}
        for seed in self.seeds:
            for steps, record in self.task_points(method, task, seed).items():
                if steps % self.steps["every"] == 0:
                    collected.setdefault(steps, []).append(record["success_rate"])
        return sorted(collected.items())

    def battery_curve(self, method, tasks=None):
        """Sorted [(all steps spent, [mean success over the tasks of every seed that has the point])]; the tasks named, or all."""
        collected = {}
        for seed in self.seeds:
            for steps, values in self.battery_points(method, seed).items():
                collected.setdefault(steps, []).append(float(np.mean([values[task] for task in tasks or TASKS])))
        return sorted(collected.items())

    def start_note(self):
        """(tasks whose first point is marked in Figure 1, the note beside it): what the curriculum's networks do before the task is trained."""
        return [TASKS[-1]], "before any\ntraining"

    def task_axis(self):
        """(label, length in steps) of the step axis of a task's own panel."""
        return "Environment steps (millions)", self.steps["budget"]

    def run_axis(self):
        """(label, length in steps) of the axis with all steps of a run."""
        return "All environment steps spent (millions)", len(TASKS) * self.steps["budget"]

    def axes_note(self, tasks, letters):
        """What the step axes of the ProtoAction method are, for the foot of the figure with the learning curves."""
        axis_of = {}
        for index, task in enumerate(tasks):
            axis_of.setdefault("whole curriculum" if task == self.first_task else "steps of the task's own stage", []).append(letters[index])
        axis_of["every step"] = [letters[len(tasks)]]
        return "ProtoAction steps: " + ", ".join(f"({', '.join(panels)}) {axis}" for axis, panels in axis_of.items()) + "."

    def steps_until_learned(self, method, seed):
        """All steps spent until every task stands at LEARNED or more; None when that did not happen (yet)."""
        for steps, values in sorted(self.battery_points(method, seed).items()):
            if min(values.values()) >= LEARNED:
                return steps
        return None


# ----------------------------------------------------------------------------- status

def progress_rate(out, job, state):
    """Training steps per second of a run since it started (evaluation time included); None when unknown."""
    try:
        with open(os.path.join(run_folder(out, *job), "progress.log"), "r") as f:
            started = time.mktime(time.strptime(f.readline()[:19], "%Y-%m-%d %H:%M:%S"))
        updated = time.mktime(time.strptime(state["updated"], "%Y-%m-%d %H:%M:%S"))
    except (OSError, ValueError, KeyError):
        return None
    return state["total_steps"] / (updated - started) if updated > started and state["total_steps"] else None


def stage_cell(entry):
    """A finished stage in the curriculum tables: steps used, * when left by success, success of its chain at the end."""
    text = f"{millions(entry['steps'])}{'*' if entry['left_by'] == 'success' else ''}"
    if entry.get("success_rate") is not None:
        text += f", {entry['success_rate']:.0f} %"
    return text


def curve_table(title, note, curves, every):
    """Markdown table of success against steps: one column per method of the curves, mean ± SD over seeds and their number."""
    steps_seen = sorted({steps for curve in curves.values() for steps, _ in curve if steps % every == 0})
    if not steps_seen:
        return []
    methods = [method for method in METHOD_ORDER if method in curves]
    lines = [f"**{title}**" + (f" ({note})" if note else ""), "",
             "| Steps | " + " | ".join(METHOD_NAMES[method] for method in methods) + " |", "|---|" + "---|" * len(methods)]
    for steps in steps_seen:
        cells = []
        for method in methods:
            values = dict(curves[method]).get(steps, [])
            cells.append(f"{mean_sd(values)} ({len(values)})" if values else "")
        lines.append(f"| {millions(steps)} | " + " | ".join(cells) + " |")
    return lines + [""]


def status(args):
    out = os.path.abspath(args.out)
    seeds = [int(seed) for seed in args.seeds.split(",")] if args.seeds else None
    results = Results(out, seeds)
    steps = results.steps
    jobs = all_jobs(results.setup, seeds, args.only)
    lines = [f"Experiment {out}", f"{time.strftime('%Y-%m-%d %H:%M')}; budget {steps['budget']:,d} steps per task, "
             f"{steps['total']:,d} per seed; seeds {', '.join(map(str, results.seeds))}", ""]

    # 1. how far the runs are
    lines += ["| Method | Task | Runs done | Running | Not started | Steps done (mean of started) |", "|---|---|---|---|---|---|"]
    groups = {}
    for job in jobs:
        groups.setdefault((job[0], job[1]), []).append(job)
    done_steps = all_steps = remaining = throughput = 0
    stopped = []
    for (method, task), members in groups.items():
        states = [results.state(job) for job in members]
        done = sum(1 for state in states if state and state["status"] == "done")
        started = [state for state in states if state]
        budget = steps["total"] if method == "protoaction" else steps["budget"]
        done_steps += sum(state["total_steps"] for state in started)
        all_steps += budget * len(members)
        running = 0
        for job, state in zip(members, states):
            if state and state["status"] == "done":
                continue
            remaining += budget - (state["total_steps"] if state else 0)
            if state and is_locked(run_folder(out, *job)):
                running += 1
                throughput += progress_rate(out, job, state) or 0
            elif state:
                stopped.append(job_name(job))
        mean_steps = np.mean([state["total_steps"] for state in started]) if started else 0
        lines.append(f"| {METHOD_NAMES[method]} | {task or 'curriculum'} | {done}/{len(members)} | {running} | "
                     f"{len(members) - len(started)} | {millions(mean_steps)} of {millions(budget)} |")
    lines += ["", f"Training steps done: {millions(done_steps)} of {millions(all_steps)} ({100 * done_steps / max(all_steps, 1):.0f} %)."]
    if remaining and throughput:
        hours = remaining / throughput / 3600
        lines[-1] += (f" At the present {throughput:,.0f} steps/s the rest takes about {hours:.1f} h "
                      f"(until {time.strftime('%a %H:%M', time.localtime(time.time() + hours * 3600))}).")
    if stopped:
        lines.append(f"Started but not running now: {', '.join(stopped)}.")
    lines.append("")

    # 2. the evaluations so far, method against method
    lines += [f"Success rate in % on {results.setup['evaluation']['episodes']} stored scenes: mean ± SD over the seeds "
              "evaluated so far (their number in brackets).", ""]
    notes = {task: "ProtoAction: steps of the whole curriculum, stages before it included" if task == results.first_task
             else f"ProtoAction: steps of the {task} stage, which starts from networks trained earlier" for task in TASKS}
    for task in TASKS:
        lines += curve_table(task, notes[task], {method: results.task_curve(method, task) for method in METHOD_ORDER}, steps["every"])
    lines += curve_table("Battery: mean success over the three tasks against all steps spent",
                         "tasks learned in the order " + ", ".join(TASKS),
                         {method: results.battery_curve(method) for method in METHOD_ORDER}, steps["every"])

    # 3. the curriculum: where each seed is
    curriculum_jobs = [job for job in jobs if job[0] == "protoaction" and results.state(job)]
    if curriculum_jobs:
        lines += ["**Curriculum stages of MultiPPO ProtoAction**: steps used per stage and the success of the stage's chain at "
                  "its end (* = left because the stage was learned, brackets = the stage that is running)", "",
                  "| Seed | " + " | ".join(results.stages) + " | Total |", "|---|" + "---|" * (len(results.stages) + 1)]
        for job in curriculum_jobs:
            state = results.state(job)
            cells = []
            for chain in results.stages:
                entry = next((stage for stage in state["stages"] if stage["chain"] == chain), None)
                if entry is None:
                    cells.append("")
                elif "steps" in entry:
                    cells.append(stage_cell(entry))
                else:
                    cells.append(f"({millions(state['stage_steps'])})")
            lines.append(f"| {job[2]} | " + " | ".join(cells) + f" | {millions(state['total_steps'])} |")
        lines.append("")
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(out, "status.md"), "w") as f:
        f.write(text + "\n")
    return 0


# ----------------------------------------------------------------------------- final evaluation and exchange test

def final_file(out, seed):
    return os.path.join(out, "final", f"seed_{seed}.json")


def final_worker(out, seed):
    """Evaluate the final networks of every finished run of one seed on the stored scenes, and the exchanged ones."""
    from myGym.protoaction.common import make_env, quiet, set_chain
    from myGym.protoaction.evaluate import ACTIONS, PPO_NETWORK, action_mode, evaluate
    from myGym.protoaction.models import load_network, new_model, policies_of
    from myGym.protoaction.scenes import load_scene_list

    setup = load_setup(os.path.join(out, "setup.json"))
    actions = action_mode(setup)
    other = next(mode for mode in ACTIONS if mode != actions)
    count = setup["evaluation"]["final_episodes"]
    scenes = {task: load_scene_list(os.path.join(out, "scenes"), task, count) for task in TASKS}
    all_primitives = "".join(dict.fromkeys("".join(TASKS)))
    env = make_env(chain_arguments(setup, all_primitives, "multippo"))
    scratch_folder = os.path.join(out, "final", f"tmp_seed_{seed}")
    library = policies_of(new_model("multippo", env, all_primitives, 0, scratch_folder, setup["rollout_steps"]), all_primitives)
    single = policies_of(new_model("ppo", env, all_primitives, 0, scratch_folder, setup["rollout_steps"]), all_primitives)[PPO_NETWORK]
    shutil.rmtree(scratch_folder, ignore_errors=True)

    def finished(job):
        state = job_state(out, job)
        return state if state and state["status"] == "done" else None

    results, missing = [], []

    def measure(method, task, networks, variant, label):
        set_chain(env, setup, task)
        if method == "ppo":
            policies = {PPO_NETWORK: load_network(single, networks[PPO_NETWORK])}
        else:
            policies = {name: load_network(library[name], networks[name]) for name in primitive_names(task)}
        summary, episodes = evaluate(policies, task, env, scenes[task], actions=actions)
        record = dict(summary, method=method, task=task, seed=seed, variant=variant, label=label,
                      networks={name: os.path.relpath(path, out) for name, path in networks.items()}, episode_records=episodes)
        note = ""
        if variant == "native":
            # the networks a run ends with are also evaluated the other way of picking actions
            also, _ = evaluate(policies, task, env, scenes[task], actions=other)
            record["other_actions"] = {key: also[key] for key in ("actions", "success_rate", "successes", "episodes", "primitives_finished_pct",
                                                                   "mean_position_error", "mean_rotation_error_deg")}
            note = f"; {also['success_rate']:.0f} % with {other} actions"
        results.append(record)
        print(f"seed {seed}: {method:11s} {task:4s} {label}: {summary['success_rate']:.0f} % of {summary['episodes']} with {actions} actions{note}", flush=True)

    scratch = {}
    for task in TASKS:
        for method in ("ppo", "scratch"):
            state = finished((method, task, seed))
            if state is None:
                missing.append(job_name((method, task, seed)))
                continue
            if method == "scratch":
                scratch[task] = state["networks"]
            measure(method, task, state["networks"], "native", "its own networks")
    state = finished(("protoaction", None, seed))
    if state is None:
        missing.append(job_name(("protoaction", None, seed)))
    else:
        for task in TASKS:
            measure("protoaction", task, {name: state["networks"][name] for name in primitive_names(task)}, "native",
                    "the networks at the end of the curriculum")
    for exchange in EXCHANGES:
        if any(source not in scratch for source in exchange["from"].values()):
            continue
        measure("scratch", exchange["task"], {name: scratch[source][name] for name, source in exchange["from"].items()},
                "exchanged", exchange["label"])
    with quiet():
        env.close()
    os.makedirs(os.path.dirname(final_file(out, seed)), exist_ok=True)
    with open(final_file(out, seed), "w") as f:
        json.dump({"seed": seed, "scenes": count, "missing_runs": missing, "results": results}, f)
    return 0


def final(args):
    out = os.path.abspath(args.out)
    setup = load_setup(os.path.join(out, "setup.json"))
    seeds = [int(seed) for seed in args.seeds.split(",")] if args.seeds else setup["seeds"]
    waiting = [seed for seed in seeds if args.redo or not os.path.isfile(final_file(out, seed))]
    print(f"Final evaluation on {setup['evaluation']['final_episodes']} stored scenes per task: {len(waiting)} of {len(seeds)} seeds to do, "
          f"up to {args.jobs} at a time")
    os.makedirs(os.path.join(out, "final"), exist_ok=True)
    running, failed = {}, []
    environment = dict(os.environ, **ONE_THREAD)
    while waiting or running:
        while waiting and len(running) < args.jobs:
            seed = waiting.pop(0)
            log = open(os.path.join(out, "final", f"seed_{seed}.log"), "w")
            running[seed] = (subprocess.Popen([sys.executable, "-m", "myGym.protoaction.report", out, str(seed)], cwd=PROJECT_ROOT,
                                              env=environment, stdout=log, stderr=subprocess.STDOUT), log)
        time.sleep(2)
        for seed, (process, log) in list(running.items()):
            if process.poll() is None:
                continue
            log.close()
            del running[seed]
            if process.returncode != 0 or not os.path.isfile(final_file(out, seed)):
                failed.append(seed)
                print(f"seed {seed}: FAILED, see {os.path.join(out, 'final', f'seed_{seed}.log')}")
            else:
                record = read_json(final_file(out, seed))
                note = f"; runs not finished: {', '.join(record['missing_runs'])}" if record["missing_runs"] else ""
                print(f"seed {seed}: {len(record['results'])} evaluations{note}")
    return 1 if failed else 0


def read_finals(results, goal="setup"):
    """
    {(method, task, variant, label): {seed: record}} of the final evaluations done so far.

    The file of a seed has the runs of run.py. Curriculum runs of another kind bring their own final
    evaluation (final.json in the run, with every goal test they measured); when the report is about
    them, the curriculum runs of the file are kept under the method BEFORE.
    """
    collected = {}
    own = results.curriculum == CURRICULUM_RUNS[0]
    for seed in results.seeds:
        try:
            record = read_json(final_file(results.out, seed))
        except (OSError, json.JSONDecodeError):
            record = {"results": []}
        for entry in record["results"]:
            method = BEFORE if entry["method"] == "protoaction" and not own else entry["method"]
            collected.setdefault((method, entry["task"], entry["variant"], entry["label"]), {})[seed] = entry
        if own:
            continue
        try:
            record = read_json(os.path.join(run_folder(results.out, results.curriculum, None, seed), "final.json"))
        except (OSError, json.JSONDecodeError):
            continue
        native = action_mode_of(results.setup)
        for entry in record["results"]:
            if entry["goal"] != goal or entry["actions"] != native:
                continue
            other = next((each for each in record["results"]
                          if each["goal"] == goal and each["task"] == entry["task"] and each["actions"] != native), None)
            entry = dict(entry, method="protoaction", seed=seed, variant="native", label="the networks at the end of the curriculum")
            if other:
                entry["other_actions"] = {key: other[key] for key in ("actions", "success_rate", "successes", "episodes", "primitives_finished_pct",
                                                                    "mean_position_error", "mean_rotation_error_deg")}
            collected.setdefault(("protoaction", entry["task"], "native", entry["label"]), {})[seed] = entry
    return collected


def action_mode_of(setup):
    from myGym.protoaction.evaluate import action_mode
    return action_mode(setup)


# ----------------------------------------------------------------------------- statistics

def holm(p_values):
    """Holm–Bonferroni: adjusted p-values in the order given."""
    order = np.argsort(p_values)
    adjusted, largest = [0.0] * len(p_values), 0.0
    for rank, index in enumerate(order):
        largest = max(largest, min(1.0, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = largest
    return adjusted


def compare(first, second):
    """Two-sided Mann–Whitney U test of two groups of seeds. Returns (U, p) or None with fewer than two seeds each."""
    from scipy.stats import mannwhitneyu
    if len(first) < 2 or len(second) < 2:
        return None
    if len(set(first) | set(second)) == 1:
        return 0.5 * len(first) * len(second), 1.0      # all values equal: no difference to test
    test = mannwhitneyu(first, second, alternative="two-sided", method="auto")
    return float(test.statistic), float(test.pvalue)


# ----------------------------------------------------------------------------- figures

GREY, ORANGE, BLUE = "#737373", "#f47230", "#257de0"
INK, INK_SECONDARY, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
LINE = {"ppo": dict(color=GREY, linestyle=(0, (5, 3)), linewidth=2.0),
        "scratch": dict(color=ORANGE, linestyle="solid", linewidth=1.3),
        "protoaction": dict(color=BLUE, linestyle="solid", linewidth=3.2)}
LINE_ORDER = {"protoaction": 3.0, "ppo": 3.2, "scratch": 3.4}    # the thick line lowest, so that thinner ones on it stay visible
PRIMITIVE_COLOURS = {"approach": "#257de0", "grasp": "#f47230", "move": "#00b894", "rotate": "#f2a600"}
WHOLE_TASK = "whole task (the one network of classical PPO)"


def style_axes(ax, title, xlabel="Environment steps (millions)", ylabel=None):
    ax.set_title(title, fontsize=11, color=INK, loc="left", pad=8)
    ax.set_xlabel(xlabel, fontsize=9.5, color=INK_SECONDARY)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9.5, color=INK_SECONDARY)
    ax.set_ylim(-2, 102)          # a little room, so that lines at 0 % and 100 % are drawn in full
    ax.set_yticks(range(0, 101, 20))
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=INK_SECONDARY, labelsize=9, length=0)
    from matplotlib.ticker import MaxNLocator
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7, steps=[1, 2, 2.5, 5, 10]))


def draw_curve(ax, method, curve, start_marker=False):
    """
    One method in a panel: the mean of the seeds as a line and ± 1 SD as a band. Only steps that
    every seed of the curve has reached are drawn, so the line is a mean of the same seeds all along.
    """
    most = max((len(values) for _, values in curve), default=0)
    curve = [(steps, values) for steps, values in curve if len(values) == most]
    if not curve:
        return
    steps = np.array([point[0] for point in curve]) / 1e6
    mean = np.array([np.mean(values) for _, values in curve])
    spread = np.array([np.std(values, ddof=1) if len(values) > 1 else 0.0 for _, values in curve])
    style = LINE[method]
    ax.fill_between(steps, np.clip(mean - spread, 0, 100), np.clip(mean + spread, 0, 100), color=style["color"], alpha=0.16, linewidth=0)
    ax.plot(steps, mean, label=METHOD_NAMES[method], solid_capstyle="round", zorder=LINE_ORDER[method], **style)
    if start_marker:
        ax.plot(steps[:1], mean[:1], marker="o", markersize=9, markerfacecolor=style["color"], markeredgecolor="white",
                markeredgewidth=2, linestyle="none", zorder=4, clip_on=False)


def shown(tasks, methods):
    """The tasks and methods a figure shows, in the order of the experiment; all of them when none are named."""
    return ([task for task in TASKS if task in (tasks or TASKS)], [method for method in METHOD_ORDER if method in (methods or METHOD_ORDER)])


def figure_learning_curves(results, path, tasks=None, methods=None):
    """
    Figure 1: success on each task and over the battery, the methods as lines, mean ± SD over seeds.
    With tasks or methods named, only those are drawn, and the last panel has the mean of the tasks drawn.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tasks, methods = shown(tasks, methods)
    seeds = len(results.seeds)
    letters = "abcdefgh"
    marked, start_text = results.start_note()
    fig, axes = plt.subplots(1, len(tasks) + 1, figsize=(4.25 * (len(tasks) + 1), 4.4), sharey=True)
    for index, (ax, task) in enumerate(zip(axes, tasks)):
        for method in methods:
            draw_curve(ax, method, results.task_curve(method, task), start_marker=method == "protoaction" and task in marked)
        style_axes(ax, f"({letters[index]}) {task}", xlabel=results.task_axis()[0], ylabel="Success rate (%)" if index == 0 else None)
    last = axes[len(tasks)]
    for method in methods:
        draw_curve(last, method, results.battery_curve(method, tasks), start_marker=method == "protoaction" and set(tasks) <= set(marked))
    style_axes(last, f"({letters[len(tasks)]}) " + ("Battery: mean of the three tasks" if tasks == list(TASKS) else f"Mean of {' and '.join(tasks)}"),
               xlabel=results.run_axis()[0])
    budget = results.steps["budget"] / 1e6
    # the whole budget on every axis, also while the runs are under way
    for ax, length in zip(axes, [results.task_axis()[1] / 1e6] * len(tasks) + [results.run_axis()[1] / 1e6]):
        ax.set_xlim(-0.03 * length, 1.03 * length)
    if set(methods) - {"protoaction"}:
        for boundary in (budget, 2 * budget):
            last.axvline(boundary, color=AXIS, linewidth=0.8, linestyle=(0, (2, 3)), zorder=1)
        for index, task in enumerate(TASKS):
            # which task classical PPO and MultiPPO from scratch are training in this third of the axis
            last.text((index + 0.5) * budget, 99, f"{task}", ha="center", va="top", fontsize=8.5, color=INK_SECONDARY)
    noted = next((task for task in tasks if task in marked), None)          # the note stands in one panel, the marker in each
    before = dict(results.task_curve("protoaction", noted)).get(0) if noted else None
    if before and "protoaction" in methods:
        high = float(np.mean(before)) > 50       # a line that starts high goes on beside its first point: the note goes below it
        axes[tasks.index(noted)].annotate(
            f"{start_text} on {noted}" if high else start_text, xy=(0, float(np.mean(before))),
            xytext=(14, -46) if high else (12, 8), textcoords="offset points", fontsize=8.5, color=INK_SECONDARY, va="top" if high else "bottom",
            arrowprops=dict(arrowstyle="-", color=AXIS, linewidth=0.8, shrinkA=0, shrinkB=7) if high else None)
    if len(methods) > 1:
        from matplotlib.lines import Line2D
        handles = [Line2D([], [], label=METHOD_NAMES[method], solid_capstyle="round", **LINE[method]) for method in methods]
        fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False, fontsize=10, bbox_to_anchor=(0.5, 1.0), handlelength=3.2)
    else:
        fig.text(0.5, 0.985, METHOD_NAMES[methods[0]], ha="center", va="top", fontsize=10.5, color=INK)      # one line: its name, no legend
    fig.text(0.5, 0.005, f"Mean of {seeds} seed{'s' if seeds != 1 else ''} ± 1 SD; {results.setup['evaluation']['episodes']} stored evaluation scenes per point. "
             + (results.axes_note(tasks, letters) if "protoaction" in methods else ""), ha="center", fontsize=8.5, color=INK_SECONDARY)
    fig.tight_layout(rect=(0, 0.035, 1, 0.93))
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)
    return path


def figure_steps_per_protoaction(results, path, tasks=None, methods=None):
    """
    Steps spent in each ProtoAction during an evaluation episode, over training: the stacked bars of
    myGym's visualize_results.py ("Subgoal steps over episode"), one panel per task and method
    (those named, or all).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tasks, methods = shown(tasks, methods)
    limit = results.setup["simulator"]["max_episode_steps"]
    every = results.steps["every"]
    from matplotlib.patches import Patch
    used = [name for name in PRIMITIVE_COLOURS if any(name in primitive_names(task) for task in tasks)]
    handles = [Patch(facecolor=PRIMITIVE_COLOURS[name], edgecolor="white", label=name) for name in used] if set(methods) - {"ppo"} else []
    if "ppo" in methods:
        handles.append(Patch(facecolor=GREY, edgecolor="white", label=WHOLE_TASK))
    handles.append(Patch(facecolor="white", edgecolor=AXIS, label="unused steps"))
    width_of_figure = max(16 / 3 * len(methods), 9.0)
    legend_rows = 1 if width_of_figure >= 15 or len(handles) <= 5 else 2
    height_of_figure = 3.5 * len(tasks) + 0.3 * (legend_rows - 1)
    fig, axes = plt.subplots(len(tasks), len(methods), figsize=(width_of_figure, height_of_figure), sharey=True, squeeze=False)
    for row, task in enumerate(tasks):
        names = primitive_names(task)
        for column, method in enumerate(methods):
            ax = axes[row][column]
            collected = {}
            for seed in results.seeds:
                for steps, record in results.task_points(method, task, seed).items():
                    if steps % every == 0:
                        collected.setdefault(steps, []).append(record["mean_steps_in_primitive"])
            most = max((len(values) for values in collected.values()), default=0)
            xs = sorted(steps for steps, values in collected.items() if len(values) == most)     # the same seeds in every bar
            bottom = np.zeros(len(xs))
            width = 0.8 * every / 1e6
            if method == "ppo":
                # classical PPO has one network for the whole task: its steps are not split by ProtoAction
                height = np.array([100.0 * np.mean([sum(values) for values in collected[steps]]) / limit for steps in xs])
                ax.bar(np.array(xs) / 1e6, height, bottom=bottom, width=width, color=GREY, edgecolor="white", linewidth=1.2,
                       label=WHOLE_TASK)
                bottom += height
            for index, name in enumerate(names if method != "ppo" else []):
                height = np.array([100.0 * np.mean([values[index] for values in collected[steps]]) / limit for steps in xs])
                ax.bar(np.array(xs) / 1e6, height, bottom=bottom, width=width, color=PRIMITIVE_COLOURS[name],
                       edgecolor="white", linewidth=1.2, label=name)
                bottom += height
            ax.bar(np.array(xs) / 1e6, 100 - bottom, bottom=bottom, width=width, color="white", edgecolor=AXIS, linewidth=0.8,
                   label="unused steps")
            style_axes(ax, f"{task} · {METHOD_NAMES[method]}", ylabel="Share of the episode limit (%)" if column == 0 else None,
                       xlabel=results.task_axis()[0] if row == len(tasks) - 1 else "")
            if not xs:
                ax.text(0.5, 0.5, "no evaluation yet", transform=ax.transAxes, ha="center", va="center", fontsize=9, color=INK_SECONDARY)
                ax.set_xticks([])
    fig.legend(handles=handles, loc="upper center", ncol=-(-len(handles) // legend_rows), frameon=False, fontsize=10, bbox_to_anchor=(0.5, 1.0))
    wide = width_of_figure >= 15
    fig.text(0.5, 0.004, f"Mean steps an evaluation episode spends in each ProtoAction, as a share of the limit of {limit} steps"
             + (" " if wide else "\n") + f"(mean over seeds and {results.setup['evaluation']['episodes']} stored scenes; the steps every seed has). "
             "A short bar means the task is solved quickly.", ha="center", fontsize=8.5, color=INK_SECONDARY)
    below, above = (0.22 if wide else 0.42) / height_of_figure, (0.37 + 0.3 * (legend_rows - 1)) / height_of_figure
    fig.tight_layout(rect=(0, below, 1, 1 - above))
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    return path


# ----------------------------------------------------------------------------- myGym's own format

def export_for_visualize_results(results, folder, tasks=None, methods=None):
    """
    Write the evaluations in the format of myGym's own trainings (train.json and evaluation_results.json
    per run), so that visualize_results.py can draw them: <folder>/<method>/<task>/seed_<n>/.
    Returns the folders written, one per method and task (those named, or all).
    """
    tasks, methods = shown(tasks, methods)
    every, written = results.steps["every"], []
    for method in methods:
        algo, reward_mode = METHODS[method]
        for task in tasks:
            group = os.path.join(folder, method, task)
            for seed in results.seeds:
                points = {steps: record for steps, record in results.task_points(method, task, seed).items() if steps % every == 0}
                if len(points) < 2:
                    continue
                target = os.path.join(group, f"seed_{seed}")
                os.makedirs(target, exist_ok=True)
                evaluations = {}
                for steps in sorted(points):
                    record = points[steps]
                    evaluations[f"evaluation_after_{steps}_steps"] = {
                        "episode": f"{steps}", "n_eval_episodes": f"{record['episodes']}",
                        "success_episodes_num": f"{record['successes']}", "success_rate": f"{record['success_rate']}",
                        "mean_distance_error": f"{record['mean_position_error']:.4f}", "mean_steps_num": f"{record['mean_steps']}",
                        "mean_reward": f"{record['mean_reward']:.4f}", "std_reward": f"{record['std_reward']:.4f}",
                        "number of tasks": "1", "number of networks": f"{len(task)}",
                        "mean subgoals finished": f"{record['primitives_finished_pct']}",
                        "mean subgoal reward": "[" + " ".join("0." for _ in task) + "]",
                        "mean subgoal steps": "[" + " ".join(f"{value:.2f}" for value in record["mean_steps_in_primitive"]) + "]"}
                with open(os.path.join(target, "evaluation_results.json"), "w") as f:
                    json.dump(evaluations, f, indent=4)
                arguments = chain_arguments(results.setup, task, algo, reward_mode=reward_mode, seed=seed)
                arguments["logdir"] = target
                with open(os.path.join(target, "train.json"), "w") as f:
                    json.dump(arguments, f, indent=4)
            if os.path.isdir(group):
                written.append((method, task, group))
    return written


def draw_with_visualize_results(results, written, folder):
    """Run myGym's visualize_results.py on the exported runs. Returns the pictures it made."""
    pictures = []
    script = os.path.join(PROJECT_ROOT, "visualize_results.py")
    for method, task, group in written:
        algo = METHODS[method][0]
        work = os.path.join(folder, method)
        os.makedirs(os.path.join(work, "trained_models"), exist_ok=True)     # the script saves to ./trained_models
        before = set(os.listdir(os.path.join(work, "trained_models")))
        done = subprocess.run([sys.executable, script, "--pth", group, "--robot", results.setup["simulator"]["robot"], "--algo", algo],
                              cwd=work, env=dict(os.environ, MPLBACKEND="Agg"), capture_output=True, text=True)
        new = sorted(set(os.listdir(os.path.join(work, "trained_models"))) - before)
        if done.returncode != 0 or not new:
            print(f"visualize_results.py made no picture for {method} {task}: {(done.stderr or done.stdout)[-300:]}")
            continue
        for name in new:
            target = os.path.join(folder, f"{method}_{name}")
            os.replace(os.path.join(work, "trained_models", name), target)
            pictures.append(target)
        shutil.rmtree(work)
    return pictures


def overview_of_pictures(pictures, folder, tasks=None, methods=None):
    """
    The pictures of visualize_results.py side by side: one image per kind ("goals", "train"), tasks
    in rows and methods in columns (those named, or all). Returns the images written.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.image as mpimg
    import matplotlib.pyplot as plt

    tasks, methods = shown(tasks, methods)
    written = []
    for kind, cell in (("goals", (6.5, 5.0)), ("train", (7.0, 6.0))):
        size = (cell[0] * len(methods), cell[1] * len(tasks))
        found = {}
        for method in methods:
            for task in tasks:
                path = next((picture for picture in pictures
                             if os.path.basename(picture).startswith(f"{method}_") and f"_{task}_" in os.path.basename(picture)
                             and picture.endswith(f"_{kind}.png")), None)
                if path:
                    found[(task, method)] = path
        if not found:
            continue
        grid = [[(task, method) for method in methods] for task in tasks]
        if len(methods) == 1:
            grid, size = [[(task, methods[0]) for task in tasks]], (cell[0] * len(tasks), cell[1])      # one method: its tasks side by side
        fig, axes = plt.subplots(len(grid), len(grid[0]), figsize=size, squeeze=False)
        for row, cells in enumerate(grid):
            for column, (task, method) in enumerate(cells):
                ax = axes[row][column]
                ax.set_axis_off()
                if (task, method) in found:
                    ax.imshow(mpimg.imread(found[(task, method)]))
                    # visualize_results.py names the steps of a network after the subgoals of the task;
                    # classical PPO has one network for the whole task, so all its steps carry the first name
                    note = " (one network, drawn as the first subgoal)" if method == "ppo" and kind == "goals" else ""
                    ax.set_title(f"{task} · {METHOD_NAMES[method]}{note}", fontsize=13, color=INK, loc="left")
        fig.tight_layout()
        path = os.path.join(folder, f"visualize_results_{kind}_overview.png")
        fig.savefig(path, dpi=110, facecolor="white", bbox_inches="tight", pad_inches=0.15)     # the titles above the pictures stay whole
        plt.close(fig)
        written.append(path)
    return written


# ----------------------------------------------------------------------------- report

def report(args):
    out = os.path.abspath(args.out)
    seeds = [int(seed) for seed in args.seeds.split(",")] if args.seeds else None
    results = Results(out, seeds)
    steps, setup = results.steps, results.setup
    folder = os.path.join(out, "report")
    os.makedirs(folder, exist_ok=True)
    finals = read_finals(results)
    lines = [f"# ProtoAction experiment: {setup.get('name', os.path.basename(out))}", "",
             f"Folder: `{out}`  ", f"Written {time.strftime('%Y-%m-%d %H:%M')}. Budget {steps['budget']:,d} steps per task, "
             f"{steps['total']:,d} per seed; seeds {', '.join(map(str, results.seeds))}; goal test: within "
             f"{setup['goal_test']['position'] * 100:.0f} cm of the target and, in chains with Rotate, within "
             f"{setup['goal_test']['orientation_deg']:.0f}° of its orientation.", ""]
    distance = setup.get("gripper_at_distance")
    lines += ["A chain goes on from Approach when the gripper is within "
              + (f"{distance * 100:.0f} cm of the object (`gripper_at_distance` of the setup)" if distance
                 else "2 cm of the centre of the object (the simulator's own distance for `GripperAt`)")
              + f". Settings of the hand-crafted reward of classical PPO: `{json.dumps(setup.get('handcrafted') or {})}`. "
              + ("Evaluation episodes act with actions sampled from the policy, as in training and in myGym's own evaluation "
                 "(the sampling is seeded by the scene)." if setup["evaluation"].get("actions", "mean") == "sampled"
                 else "Evaluation episodes act with the mean action of the policy."), ""]
    pose_steps = results.curriculum != CURRICULUM_RUNS[0]
    if pose_steps:
        from myGym.protoaction import rotate_report
        lines += rotate_report.note(results)
    unfinished = [job_name(job) for job in all_jobs(setup, results.seeds) if (results.state(job) or {}).get("status") != "done"]
    if unfinished:
        lines += [f"**Not final: {len(unfinished)} of {len(all_jobs(setup, results.seeds))} runs are not finished** "
                  f"({', '.join(unfinished[:8])}{', …' if len(unfinished) > 8 else ''}). Numbers below use what is there.", ""]

    # --- Table 1
    def final_values(method, task):
        """Success of each seed at the end: on the final scenes when evaluated there, else at the last checkpoint."""
        records = finals.get((method, task, "native", next((key[3] for key in finals if key[:3] == (method, task, "native")), None)), {})
        if records:
            return {seed: record["success_rate"] for seed, record in records.items()}, True
        values = {}
        for seed in results.seeds:
            state = results.state(("protoaction", None, seed) if method == "protoaction" else (method, task, seed))
            if not state or state["status"] != "done":
                continue
            if method == "protoaction":
                points = results.battery_points(method, seed)
                if steps["total"] in points:
                    values[seed] = points[steps["total"]][task]
            else:
                points = results.task_points(method, task, seed)
                if steps["budget"] in points:
                    values[seed] = points[steps["budget"]]["success_rate"]
        return values, False

    table, on_final_scenes = {}, True
    for method in METHOD_ORDER:
        for task in TASKS:
            table[(method, task)], on_final = final_values(method, task)
            on_final_scenes = on_final_scenes and on_final
        shared = set.intersection(*(set(table[(method, task)]) for task in TASKS))
        table[(method, "Mean")] = {seed: float(np.mean([table[(method, task)][seed] for task in TASKS])) for seed in shared}
    tests, adjusted = {}, {}
    for task in TASKS:
        tests[task] = compare(list(table[("protoaction", task)].values()), list(table[("ppo", task)].values()))
    tested = [task for task in TASKS if tests[task]]
    for task, p in zip(tested, holm([tests[task][1] for task in tested])):
        adjusted[task] = p
    columns = list(TASKS) + ["Mean"]
    best = {column: max((np.mean(list(table[(method, column)].values())) for method in METHOD_ORDER if table[(method, column)]), default=None)
            for column in columns}
    lines += ["## Table 1. Success at equal budget", "",
              "| Method | " + " | ".join(columns) + " | Steps until all three tasks reach 80 % | Networks stored | Rewards written by hand |",
              "|---|" + "---|" * (len(columns) + 3)]
    for method in METHOD_ORDER:
        cells = []
        for column in columns:
            values = list(table[(method, column)].values())
            cell = mean_sd(values, 1)
            if values and best[column] and abs(np.mean(values) - best[column]) < 1e-9:
                cell = f"**{cell}**"
            if method == "protoaction" and adjusted.get(column, 1.0) < 0.05:
                cell += " *"
            cells.append(cell + (f" (n={len(values)})" if values and len(values) != len(results.seeds) else ""))
        reached = [results.steps_until_learned(method, seed) for seed in results.seeds]
        got = [value for value in reached if value is not None]
        until = (millions(np.mean(got)) + (f" ± {millions(np.std(got, ddof=1))}" if len(got) > 1 else "")
                 + f" ({len(got)} of {len(results.seeds)} seeds)") if got else f"not reached (0 of {len(results.seeds)} seeds)"
        lines.append(f"| {METHOD_NAMES[method]} | " + " | ".join(cells) + f" | {until} | {NETWORKS_STORED[method]} | {REWARDS_BY_HAND[method]} |")
    earlier = {task: {seed: record["success_rate"] for key, records in finals.items() if key[:3] == (BEFORE, task, "native")
                      for seed, record in records.items()} for task in TASKS}
    if all(earlier.values()):
        before_runs = Results(out, seeds, curriculum=CURRICULUM_RUNS[0])
        shared = set.intersection(*(set(earlier[task]) for task in TASKS))
        got = [value for value in (before_runs.steps_until_learned("protoaction", seed) for seed in results.seeds) if value is not None]
        lines.append(f"| *{BEFORE_NAME}* | " + " | ".join(mean_sd(list(earlier[task].values()), 1) for task in TASKS)
                     + f" | {mean_sd([float(np.mean([earlier[task][seed] for task in TASKS])) for seed in shared], 1)} | "
                     + (f"{millions(np.mean(got))} ({len(got)} of {len(results.seeds)} seeds)" if got else f"not reached (0 of {len(results.seeds)} seeds)")
                     + f" | {NETWORKS_STORED['protoaction']} | {REWARDS_BY_HAND['protoaction']} |")
    scenes_note = (f"{setup['evaluation']['final_episodes']} stored scenes, final networks" if on_final_scenes
                   else f"the last checkpoint evaluation on {setup['evaluation']['episodes']} stored scenes where the final evaluation is not done yet")
    lines += ["", f"Success rate in %, mean ± SD over seeds ({scenes_note}), after {millions(steps['total'])} environment steps per seed. "
              "Best value per column in bold; * marks a significant difference of the ProtoAction method from classical PPO "
              "(Mann–Whitney U, two-sided, Holm–Bonferroni over the three tasks, p < 0.05). Steps until all three tasks reach 80 % are "
              f"read from the checkpoint evaluations ({setup['evaluation']['episodes']} scenes) on the axis of all steps spent.", ""]
    lines += ["| Task | ProtoAction vs PPO: U | p | p after Holm–Bonferroni |", "|---|---|---|---|"]
    for task in TASKS:
        lines.append(f"| {task} | " + (f"{tests[task][0]:.1f} | {tests[task][1]:.4f} | {adjusted[task]:.4f} |" if tests[task] else "too few seeds | | |"))
    others = {}
    for method in METHOD_ORDER:
        for task in TASKS:
            records = finals.get((method, task, "native", next((key[3] for key in finals if key[:3] == (method, task, "native")), None)), {})
            others[(method, task)] = {seed: record["other_actions"] for seed, record in records.items() if "other_actions" in record}
    if any(others.values()):
        mode = next(entry["actions"] for values in others.values() for entry in values.values())
        lines += ["", f"The same final networks and scenes with **{mode} actions** instead (success in %, mean ± SD over seeds; not used "
                  "in the test above):", "", "| Method | " + " | ".join(TASKS) + " | Mean |", "|---|" + "---|" * (len(TASKS) + 1)]
        for method in METHOD_ORDER:
            shared = set.intersection(*(set(others[(method, task)]) for task in TASKS))
            means = [float(np.mean([others[(method, task)][seed]["success_rate"] for task in TASKS])) for seed in shared]
            lines.append(f"| {METHOD_NAMES[method]} | "
                         + " | ".join(mean_sd([entry["success_rate"] for entry in others[(method, task)].values()], 1) for task in TASKS)
                         + f" | {mean_sd(means, 1)} |")
    secondary = []
    for first, second in (("scratch", "ppo"), ("protoaction", "scratch")):
        for task in TASKS:
            test = compare(list(table[(first, task)].values()), list(table[(second, task)].values()))
            if test:
                secondary.append(f"{METHOD_NAMES[first]} vs {METHOD_NAMES[second]} on {task}: U = {test[0]:.1f}, p = {test[1]:.4f}")
    if secondary:
        lines += ["", "Further comparisons, not corrected and not part of the planned test: " + "; ".join(secondary) + "."]
    lines.append("")

    # --- Table 2
    rows = [("AGM", "A, G, M from the AGM run", "yes", ("scratch", "AGM", "native")),
            ("AGM", EXCHANGES[0]["label"], "no", ("scratch", "AGM", "exchanged")),
            ("AGR", "A, G, R from the AGR run", "yes", ("scratch", "AGR", "native")),
            ("AGR", EXCHANGES[1]["label"], "no", ("scratch", "AGR", "exchanged")),
            ("AGMR", EXCHANGES[2]["label"], "no", ("scratch", "AGMR", "exchanged")),
            ("AGMR", "A, G, M, R from the AGMR run (for comparison)", "yes", ("scratch", "AGMR", "native"))]
    lines += ["", "Every seed (success in %, the same evaluation as in Table 1):", "",
              "| Seed | " + " | ".join(f"{METHOD_NAMES[method]}: {task}" for method in METHOD_ORDER for task in TASKS) + " |",
              "|---|" + "---|" * (len(METHOD_ORDER) * len(TASKS))]
    for seed in results.seeds:
        lines.append(f"| {seed} | " + " | ".join(f"{table[(method, task)][seed]:.0f}" if seed in table[(method, task)] else ""
                                                 for method in METHOD_ORDER for task in TASKS) + " |")
    lines.append("")
    lines += ["## Table 2. Exchanging ProtoAction networks", "", "| Chain evaluated | Networks used | Trained together? | Success (%) |", "|---|---|---|---|"]
    for task, label, together, key in rows:
        values = [record["success_rate"] for final_key, records in finals.items() if final_key[:3] == key for record in records.values()]
        lines.append(f"| {task} | {label} | {together} | {mean_sd(values, 1) + (f' (n={len(values)})' if values else '')} |")
    lines += ["| AGMR | classical PPO | not possible: a task network has no parts to exchange | n/a |", "",
              "ProtoAction networks trained in separate tasks (MultiPPO from scratch, same seed) are exchanged without further training. "
              f"Success in %, mean ± SD over seeds, {setup['evaluation']['final_episodes']} stored scenes."
              + ("" if finals else " **The final evaluation has not been run yet** (`experiment final`)."), ""]

    # --- the composition before any training, and the curriculum
    before = []
    for seed in results.seeds:
        point = results.task_points("protoaction", TASKS[-1], seed).get(0)
        if point is not None and results.stages[-1] == TASKS[-1]:
            before.append(point["success_rate"])
    if before:
        lines += [f"**{TASKS[-1]} assembled from the curriculum's networks, before any training on it:** {mean_sd(before, 1)} % "
                  f"(n={len(before)}, {setup['evaluation']['episodes']} stored scenes).", ""]
    curriculum_states = [(seed, results.state(("protoaction", None, seed))) for seed in results.seeds]
    if any(state for _, state in curriculum_states):
        lines += ["## Curriculum", "", f"Stages found automatically: {' → '.join(results.stages)}. Steps used per stage and the "
                  "success of the stage's chain at its end (* = left because the stage reached 80 % on two checks in a row; "
                  "unused steps move on).", "",
                  "| Seed | " + " | ".join(results.stages) + " |", "|---|" + "---|" * len(results.stages)]
        for seed, state in curriculum_states:
            if not state:
                continue
            cells = []
            for chain in results.stages:
                entry = next((stage for stage in state["stages"] if stage["chain"] == chain), None)
                cells.append("" if entry is None else stage_cell(entry) if "steps" in entry else "(running)")
            lines.append(f"| {seed} | " + " | ".join(cells) + " |")
        lines.append("")

    if pose_steps:
        lines += rotate_report.both_goals(results)

    # --- figures
    figure1 = figure_learning_curves(results, os.path.join(folder, "figure1_learning_curves.png"))
    figure2 = figure_steps_per_protoaction(results, os.path.join(folder, "figure2_steps_per_protoaction.png"))
    lines += ["## Figures", "", f"![Figure 1](figure1_learning_curves.png)", "",
              "Figure 1. Learning curves of classical PPO, MultiPPO trained from scratch, and MultiPPO with ProtoAction curriculum and "
              "pretrained submodules, on the same robot, objects and tasks. (a–c) Success on each task. (d) Mean success over the three "
              "tasks against all environment steps spent.", "", f"![Figure 2](figure2_steps_per_protoaction.png)", "",
              "Figure 2. Steps an evaluation episode spends in each ProtoAction over training (the stacked bars of `visualize_results.py`).", ""]
    if pose_steps:
        rotate_report.figure_before_and_now(results, os.path.join(folder, "figure3_rotate_before_and_now.png"))
        lines += ["![Figure 3](figure3_rotate_before_and_now.png)", "",
                  "Figure 3. The tasks with Rotate over all steps of the curriculum run: the runs before (Rotate commands joint targets) and "
                  "the runs of this report (Rotate commands pose steps), the latter also read with the looser goal test.", ""]
    pictures = []
    if not args.no_mygym_plots:
        written = export_for_visualize_results(results, os.path.join(folder, "mygym_format"))
        pictures = draw_with_visualize_results(results, written, os.path.join(folder, "visualize_results"))
        if pictures:
            overviews = overview_of_pictures(pictures, folder)
            lines += ["Pictures drawn by myGym's own `visualize_results.py` from the same evaluations (one pair per method and task, "
                      "`*_train.png` with success, reward, steps, distance error and finished subgoals, `*_goals.png` with the steps per "
                      "subgoal): " + ", ".join(f"`{os.path.relpath(picture, folder)}`" for picture in pictures) + ". "
                      "Classical PPO has one network for the whole task; the script shows all its steps under the first subgoal name.", ""]
            for overview in overviews:
                lines += [f"![{os.path.basename(overview)}]({os.path.basename(overview)})", ""]

    # --- the curves as tables
    lines += ["## Learning curves as numbers", "", f"Success in % on {setup['evaluation']['episodes']} stored scenes, mean ± SD over seeds (their number).", ""]
    for task in TASKS:
        lines += curve_table(task, None, {method: results.task_curve(method, task) for method in METHOD_ORDER}, steps["every"])
    lines += curve_table("Battery", None, {method: results.battery_curve(method) for method in METHOD_ORDER}, steps["every"])
    with open(os.path.join(folder, "report.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines[:lines.index("## Figures")]))
    print(f"Report: {os.path.join(folder, 'report.md')}")
    print(f"Figures: {figure1}, {figure2}" + (f" and {len(pictures)} pictures in {os.path.join(folder, 'visualize_results')}" if pictures else ""))
    return 0


if __name__ == "__main__":
    # worker of the final evaluation: python -m myGym.protoaction.report <experiment folder> <seed>
    os.chdir(PROJECT_ROOT)
    sys.exit(final_worker(os.path.abspath(sys.argv[1]), int(sys.argv[2])))
