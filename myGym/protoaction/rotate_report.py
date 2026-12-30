"""
The curriculum runs with Rotate trained through pose steps (rotate_pose.py --curriculum) next to
the curriculum runs they go on from, and both goal tests.

    python -m myGym.protoaction.rotate_report loose  --out <experiment folder> [--jobs 5]
    python -m myGym.protoaction.rotate_report graphs --out <experiment folder> [--tasks AGR,AGMR] [--methods protoaction]

    loose    evaluate the final networks of the runs of run.py once more, with the looser goal test
             the runs of rotate_pose.py also evaluate with. Nothing of the experiment is changed:
             the results go to <experiment folder>/loose_goal/final/, made by the experiment's own
             final evaluation in a folder that has the same runs and scenes and the other goal test.
    graphs   the graphs of the experiment's report (learning curves, steps per ProtoAction, the
             pictures of visualize_results.py) for some of its tasks and methods only, with their
             numbers, in <experiment folder>/report/<name>/. Without options: the runs with pose
             steps alone, on the tasks that have the ProtoAction they train. With --new-training
             the step axis is the steps since that ProtoAction started to learn with pose steps
             (see NewTraining), up to the budget per task.

The report of the experiment (report.py) calls note(), both_goals() and figure_before_and_now()
when the folder has such runs: they are then its ProtoAction method, and the runs they go on from
are shown as "the runs before".
"""
import argparse
import json
import os
import sys
import time

import numpy as np

from myGym.protoaction.common import PROJECT_ROOT, TASKS, primitive_names
from myGym.protoaction.report import (AXIS, BEFORE, BEFORE_NAME, BLUE, CURRICULUM_RUNS, GREY, INK, INK_SECONDARY, METHOD_NAMES, METHOD_ORDER,
                                      Results, curve_table, draw_with_visualize_results, export_for_visualize_results, figure_learning_curves,
                                      figure_steps_per_protoaction, final, mean_sd, millions, overview_of_pictures, read_finals, read_json,
                                      shown, style_axes)
from myGym.protoaction.rotate_pose import LOOSE_FILES, LOOSE_GOAL, goal_name
from myGym.protoaction.run import run_folder

LOOSE_FOLDER = "loose_goal"
LATER_FILE = "evaluations_later.jsonl"      # evaluations of networks a run stored, made after the run, in the form of its own records


def loose_folder(out):
    return os.path.join(out, LOOSE_FOLDER)


def loose(args):
    """The experiment's final evaluation with the looser goal test, in a folder of its own."""
    out = os.path.abspath(args.out)
    folder = loose_folder(out)
    os.makedirs(folder, exist_ok=True)
    setup = read_json(os.path.join(out, "setup.json"))
    setup["goal_test"] = dict(args.goal)
    setup["name"] = f"{setup.get('name', '')} (goal test {goal_name(args.goal)})"
    path = os.path.join(folder, "setup.json")
    if os.path.isfile(path) and read_json(path)["goal_test"] != setup["goal_test"]:
        print(f"{folder} holds results for another goal test: {read_json(path)['goal_test']}")
        return 2
    with open(path, "w") as f:
        json.dump(setup, f, indent=2)
    for name in ("runs", "scenes", "curriculum.json"):
        if not os.path.lexists(os.path.join(folder, name)):
            os.symlink(os.path.join("..", name), os.path.join(folder, name))
    return final(argparse.Namespace(out=folder, seeds=args.seeds, jobs=args.jobs, redo=args.redo))


def runs_before(results):
    """The curriculum runs the ones of this report go on from."""
    return Results(results.out, results.seeds, curriculum=CURRICULUM_RUNS[0])


def settings_of(results):
    """Settings of the runs with pose steps (those of the first seed that has started), or None."""
    for seed in results.seeds:
        state = results.state(("protoaction", None, seed))
        if state and "settings" in state:
            return state
    return None


def note(results):
    """Lines for the head of the report: what the ProtoAction runs of this report are."""
    state = settings_of(results)
    if state is None:
        return []
    settings, stages = state["settings"], results.stages
    trained = settings["trained"].capitalize()
    first = stages.index(settings["from_stage"])
    starts = sorted({(results.state(("protoaction", None, seed)) or {}).get("continues", {}).get("at_steps") for seed in results.seeds} - {None})
    return [f"**The ProtoAction runs of this report** are the curriculum runs in `runs/{CURRICULUM_RUNS[0]}` up to the end of their "
            f"{stages[first - 1]} stage (after {millions(starts[0])} to {millions(starts[-1])} steps, by seed), and from there on the runs in "
            f"`runs/{results.curriculum}`: the stages {' and '.join(stages[first:])} once more, by the same rules and with the same budget, "
            f"with {trained} commanding steps of the gripper's pose (at most {100 * settings['shift']:g} cm and "
            f"{settings['turn']:g} rad a step" + (", the way to the goal added to its observation" if settings["errors_in_observation"] else "")
            + f") and trained by PPO alone; the other networks stay as they were at the end of the {stages[first - 1]} stage, in both stages. "
            f"The curriculum runs as they were before, with {trained} commanding joint targets and all networks trained in the "
            f"last stage, are shown as *the runs before*. See `protoaction/README.md`.", ""]


def final_table(results, goal):
    """{(method, task): {seed: success}} of the final evaluation with a goal test ("setup" or "loose"); the runs before as BEFORE."""
    table = {}
    if goal == "setup":
        finals = read_finals(results)
    else:
        finals = {}
        if os.path.isfile(os.path.join(loose_folder(results.out), "setup.json")):       # made by the command "loose"
            finals = {(BEFORE if key[0] == "protoaction" else key[0],) + key[1:]: records
                      for key, records in read_finals(Results(loose_folder(results.out), results.seeds, curriculum=CURRICULUM_RUNS[0])).items()}
        finals.update({key: records for key, records in read_finals(results, goal="loose").items() if key[0] == "protoaction"})
    for (method, task, variant, _), records in finals.items():
        if variant == "native":
            table[(method, task)] = {seed: record["success_rate"] for seed, record in records.items()}
    return table


def both_goals(results):
    """Lines of the table with the final success at the goal test of the setup and at the looser one."""
    state = settings_of(results)
    if state is None:
        return []
    goals = {"setup": results.setup["goal_test"], "loose": state["settings"]["loose_goal"]}
    tables = {goal: final_table(results, goal) for goal in goals}
    names = dict(METHOD_NAMES, **{BEFORE: BEFORE_NAME})
    lines = ["## Table 3. Both goal tests", "",
             "| Method | " + " | ".join(f"{task}: {goal_name(goals[goal])}" for task in TASKS for goal in goals) + " |",
             "|---|" + "---|" * (2 * len(TASKS))]
    for method in list(METHOD_ORDER) + [BEFORE]:
        cells = []
        for task in TASKS:
            for goal in goals:
                values = list(tables[goal].get((method, task), {}).values())
                cells.append((mean_sd(values, 1) + (f" (n={len(values)})" if len(values) != len(results.seeds) else "")) if values else "not evaluated")
        lines.append(f"| {names[method]} | " + " | ".join(cells) + " |")
    return lines + ["", f"Success in %, mean ± SD over seeds, final networks on {results.setup['evaluation']['final_episodes']} stored scenes with "
                    f"{results.setup['evaluation'].get('actions', 'mean')} actions. The goal test of the experiment is {goal_name(goals['setup'])}; "
                    f"the looser one ({goal_name(goals['loose'])}) is a second reading of the same networks, nothing was trained with it. "
                    "A task without Rotate has no orientation to meet: for it only the distance differs.", ""]


def run_curve(results, task, loose=False):
    """Sorted [(all steps of the run, [success of every seed that has the point])] of a task, at the evaluation steps of the whole run."""
    every, collected = results.steps["every"], {}
    for seed in results.seeds:
        if not loose:
            for steps, values in results.battery_points("protoaction", seed).items():
                collected.setdefault(steps, []).append(values[task])
            continue
        seen = set()
        try:
            with open(os.path.join(run_folder(results.out, results.curriculum, None, seed), LOOSE_FILES[0]), "r") as f:
                records = [json.loads(line) for line in f]
        except OSError:
            continue
        for record in records:
            if record["chain"] == task and record["total_steps"] % every == 0 and record["total_steps"] not in seen:
                seen.add(record["total_steps"])
                collected.setdefault(record["total_steps"], []).append(record["success_rate"])
    return sorted(collected.items())


def figure_before_and_now(results, path):
    """
    Figure 3: the tasks with Rotate over all steps of the curriculum run, the runs before and the
    runs with pose steps, the latter also read with the looser goal test.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    state = settings_of(results)
    before = runs_before(results)
    tasks = [task for task in TASKS if state["settings"]["trained"][0].upper() in task]
    goals = {"setup": results.setup["goal_test"], "loose": state["settings"]["loose_goal"]}
    styles = {"now": dict(color=BLUE, linestyle="solid", linewidth=3.0), "loose": dict(color=BLUE, linestyle=(0, (4, 2.5)), linewidth=1.6),
              "before": dict(color=GREY, linestyle="solid", linewidth=1.8)}
    labels = {"now": f"with pose steps, goal test {goal_name(goals['setup'])}", "loose": f"with pose steps, read at {goal_name(goals['loose'])}",
              "before": f"the runs before, goal test {goal_name(goals['setup'])}"}
    short = {"now": "pose steps", "loose": f"at {goal_name(goals['loose'])}", "before": "before"}
    starts = sorted({(results.state(("protoaction", None, seed)) or {}).get("continues", {}).get("at_steps") for seed in results.seeds} - {None})
    total = results.steps["total"] / 1e6
    fig, axes = plt.subplots(1, len(tasks), figsize=(6.8 * len(tasks), 4.6), sharey=True, squeeze=False)
    for index, (ax, task) in enumerate(zip(axes[0], tasks)):
        curves = {"before": run_curve(before, task), "now": run_curve(results, task), "loose": run_curve(results, task, loose=True)}
        ends = {}
        for name in ("before", "loose", "now"):
            most = max((len(values) for _, values in curves[name]), default=0)
            curve = [(steps, values) for steps, values in curves[name] if len(values) == most]      # the same seeds all along
            if not curve:
                continue
            x = np.array([steps for steps, _ in curve]) / 1e6
            mean = np.array([np.mean(values) for _, values in curve])
            if name != "loose":
                spread = np.array([np.std(values, ddof=1) if len(values) > 1 else 0.0 for _, values in curve])
                ax.fill_between(x, np.clip(mean - spread, 0, 100), np.clip(mean + spread, 0, 100), color=styles[name]["color"], alpha=0.14, linewidth=0)
            ax.plot(x, mean, solid_capstyle="round", zorder={"before": 3.4, "loose": 3.2, "now": 3.0}[name],
                    marker="o" if len(x) == 1 else None, markersize=4, **styles[name])
            ends[name] = (x[-1], mean[-1])
        # names at the ends of the lines, moved apart where they would touch
        placed = []
        for name, (x, y) in sorted(ends.items(), key=lambda item: -item[1][1]):
            y_text = y
            while any(abs(y_text - other) < 6.5 for other in placed):
                y_text -= 1.0
            placed.append(y_text)
            ax.annotate(f"{short[name]}: {y:.0f} %", xy=(x, y), xytext=(total * 1.035, y_text), fontsize=8.5, color=INK, va="center",
                        annotation_clip=False, arrowprops=dict(arrowstyle="-", color=AXIS, linewidth=0.6, shrinkA=0, shrinkB=2))
        if starts:
            ax.axvspan(starts[0] / 1e6, starts[-1] / 1e6, color=AXIS, alpha=0.25, linewidth=0, zorder=1)
            ax.text(starts[0] / 1e6, 1.012, f"grey band: the {state['settings']['from_stage']} stage starts (by seed)", ha="left", va="bottom",
                    fontsize=8, color=INK_SECONDARY, transform=ax.get_xaxis_transform())
        style_axes(ax, f"({'ab'[index]}) {task}", xlabel="All environment steps of the curriculum run (millions)",
                   ylabel="Success rate (%)" if index == 0 else None)
        ax.set_xlim(-0.02 * total, 1.02 * total)
    handles = [Line2D([], [], label=labels[name], solid_capstyle="round", **styles[name]) for name in ("now", "loose", "before")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 1.0), handlelength=3.2)
    seeds = len(results.seeds)
    fig.text(0.5, 0.005, f"Mean of {seeds} seed{'s' if seeds != 1 else ''} ± 1 SD (band; none for the looser reading), {results.setup['evaluation']['episodes']} "
             "stored evaluation scenes per point. Up to the grey band the two kinds of runs are the same runs.",
             ha="center", fontsize=8.5, color=INK_SECONDARY)
    # room beside every panel for the names at the line ends
    fig.subplots_adjust(left=0.75 / fig.get_figwidth(), right=1 - 1.75 / fig.get_figwidth(), top=0.845, bottom=0.165, wspace=0.42)
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)
    return path


class NewTraining(Results):
    """
    The runs with pose steps on one step axis: the steps since the new training started, which is the
    start of the first stage each seed's run took over (AGR). From there on one network is trained,
    and every task is evaluated with the networks as they are, in whichever stage the run is.

    The evaluations of a run lie at the fixed steps of the run and of its stages. Counted from the
    start of the new training these are not the same steps for every seed (the stages before ended at
    different steps). The axis has a point every "evaluation.every" steps; where a seed has no
    evaluation at a point, its value is interpolated linearly between the evaluations around it.

    Evaluations made after a run from the networks it stored (LATER_FILE in the folder of the run,
    records like the run's own) count as its evaluations; where the run evaluated a step itself,
    its own evaluation is used.
    """

    FIELDS = ("success_rate", "successes", "episodes", "mean_steps", "mean_reward", "std_reward", "mean_position_error",
              "mean_rotation_error_deg", "primitives_finished_pct", "mean_steps_in_primitive")

    def __init__(self, out, seeds=None, first=None):
        super().__init__(out, seeds)
        self.first = int(first or self.steps["budget"])       # the steps of the new training that are shown
        self._measured = {}

    def measured(self, seed):
        """{task: sorted [(steps since the start of the new training, record)]} of a seed: evaluations of all tasks, run to their end."""
        if seed not in self._measured:
            state = self.state(("protoaction", None, seed)) or {}
            start, first_stage = state.get("continues", {}).get("at_steps"), self.stages.index(state.get("continues", {}).get("from_stage", self.stages[-1]))
            steps_of, later = {}, []
            try:
                with open(os.path.join(run_folder(self.out, self.curriculum, None, seed), LATER_FILE), "r") as f:
                    later = [record for record in map(json.loads, f) if record.get("complete", True)]
            except OSError:
                pass
            for record in list(self.records(("protoaction", None, seed))) + later if start is not None else []:
                if record["stage_index"] >= first_stage and record["kind"] != "stage_check" and record["chain"] in TASKS:
                    steps_of.setdefault(record["total_steps"], {}).setdefault(record["chain"], record)
            self._measured[seed] = {task: sorted((steps - start, records[task]) for steps, records in steps_of.items() if len(records) == len(TASKS))
                                    for task in TASKS}
        return self._measured[seed]

    @classmethod
    def between(cls, before, after, share):
        """A record between two evaluations: every number of FIELDS a share of the way from the one to the other."""
        def mix(a, b):
            if a is None or b is None:
                return a if b is None else b
            if isinstance(a, list):
                return [mix(x, y) for x, y in zip(a, b)]
            return a + share * (b - a)
        record = dict(before, interpolated=True)
        for key in cls.FIELDS:
            if key in before and key in after:
                record[key] = mix(before[key], after[key])
        for key in ("successes", "episodes"):
            if key in record:
                record[key] = int(round(record[key]))
        return record

    def task_points(self, method, task, seed):
        if method != "protoaction":
            return super().task_points(method, task, seed)
        measured, points = self.measured(seed)[task], {}
        for steps in range(0, self.first + 1, self.steps["every"]):
            before = max((point for point in measured if point[0] <= steps), key=lambda point: point[0], default=None)
            after = min((point for point in measured if point[0] >= steps), key=lambda point: point[0], default=None)
            if before is None or after is None:
                continue                                    # the run has not got there
            points[steps] = before[1] if before[0] == after[0] else self.between(before[1], after[1], (steps - before[0]) / (after[0] - before[0]))
        return points

    def battery_points(self, method, seed):
        if method != "protoaction":
            return super().battery_points(method, seed)
        curves = {task: self.task_points(method, task, seed) for task in TASKS}
        return {steps: {task: curves[task][steps]["success_rate"] for task in TASKS} for steps in curves[TASKS[0]] if all(steps in curves[task] for task in TASKS)}

    def start_note(self):
        states = [self.state(("protoaction", None, seed)) or {} for seed in self.seeds]
        trained = next((state["settings"]["trained"] for state in states if "settings" in state), None)
        if trained is None:
            return super().start_note()
        return [task for task in TASKS if trained in primitive_names(task)], f"before {trained.capitalize()}\nis trained"

    def task_axis(self):
        return "Environment steps of the new training (millions)", self.first

    def run_axis(self):
        return self.task_axis()

    def axes_note(self, tasks, letters):
        return "Steps counted from where Rotate starts to learn with pose steps (the start of each seed's AGR stage)."

    def interpolated(self, tasks, mark="interpolated"):
        """Seeds that have a point of the axis between two of their evaluations (or, with mark="later", evaluated after the run)."""
        return [seed for seed in self.seeds if any(record.get(mark) for task in tasks
                                                   for record in self.task_points("protoaction", task, seed).values())]

    def finals(self, tasks):
        """{task: {seed: {action mode: record}}} of the evaluation on the final scenes of the networks stored after the steps shown."""
        collected = {task: {} for task in tasks}
        for seed in self.seeds:
            try:
                record = read_json(os.path.join(run_folder(self.out, self.curriculum, None, seed), f"final_new_training_{self.first}.json"))
            except (OSError, json.JSONDecodeError):
                continue
            for entry in record["results"]:
                if entry["task"] in collected and entry["goal"] == "setup":
                    collected[entry["task"]].setdefault(seed, {})[entry["actions"]] = entry
        return collected


def graphs(args):
    """The graphs of the experiment's report for some of its tasks and methods, with their numbers, in a folder of their own."""
    out = os.path.abspath(args.out)
    seeds = [int(seed) for seed in args.seeds.split(",")] if args.seeds else None
    new_training = args.new_training is not None
    results = NewTraining(out, seeds, first=args.new_training or None) if new_training else Results(out, seeds)
    state = settings_of(results)
    trained = state["settings"]["trained"][0].upper() if state else ""
    tasks, methods = shown(args.tasks.split(",") if args.tasks else [task for task in TASKS if trained and trained in task],
                           args.methods.split(",") if args.methods else ["protoaction"])
    if not tasks or not methods:
        print(f"Nothing to draw: tasks {args.tasks}, methods {args.methods}. Tasks: {', '.join(TASKS)}; methods: {', '.join(METHOD_ORDER)}.")
        return 2
    if new_training and (methods != ["protoaction"] or not state):
        print("--new-training draws the runs with pose steps alone (the other methods have no such step axis).")
        return 2
    name = args.name or "_".join([task.lower() for task in tasks] + ([] if methods == ["protoaction"] else ["with"] + methods[:-1]
                                                                    if methods[-1] == "protoaction" else methods)
                                 + (["first", millions(results.first).replace(" ", "").replace(".00", "")] if new_training else []))
    folder = os.path.join(out, "report", name)
    os.makedirs(folder, exist_ok=True)
    setup, steps, seeds = results.setup, results.steps, results.seeds
    named = " and ".join(tasks)
    lines = [f"# {named}: {', '.join(METHOD_NAMES[method] for method in methods)}"
             + (f", the first {millions(results.first)} steps of the new training" if new_training else ""), "",
             f"Experiment `{out}`, written {time.strftime('%Y-%m-%d %H:%M')}. Seeds {', '.join(map(str, seeds))}. Goal test: within "
             f"{setup['goal_test']['position'] * 100:.0f} cm of the target and within {setup['goal_test']['orientation_deg']:.0f}° of its orientation.", ""]
    if new_training:
        settings = state["settings"]
        first_stage = results.stages.index(settings["from_stage"])
        others = sorted({name for task in TASKS for name in primitive_names(task)} - {settings["trained"]})
        lines += [f"**The runs** (`runs/{results.curriculum}`): {settings['trained'].capitalize()} commands steps of the gripper's pose (at most "
                  f"{100 * settings['shift']:g} cm and {settings['turn']:g} rad a step)"
                  + (" and has the way to the goal in its observation" if settings["errors_in_observation"] else "")
                  + f". It is trained by PPO alone, behind the networks of {', '.join(name.capitalize() for name in others)} that the curriculum run of "
                  f"the same seed (`runs/{CURRICULUM_RUNS[0]}`) had at the end of its {results.stages[first_stage - 1]} stage; these are not trained. "
                  f"The stages are those of the curriculum, {' then '.join(results.stages[first_stage:])}, with its rule for leaving a stage. "
                  "See `protoaction/README.md`.", ""]
    elif "protoaction" in methods:
        lines += note(results)
    states = {seed: results.state(("protoaction", None, seed)) or {} for seed in seeds}
    unfinished = [seed for seed in seeds if states[seed].get("status") != "done"]
    if new_training:
        lines += [f"**The step axis** of the graphs and tables below is the steps of the new training: counted from the start of each seed's "
                  f"{state['settings']['from_stage']} stage, where {state['settings']['trained'].capitalize()} starts to learn with pose steps, up to "
                  f"{results.first:,d} steps. The runs were stopped on the way to the end of their curriculum (where they stood: "
                  + ", ".join(f"seed {seed} at {states[seed].get('total_steps', 0) - states[seed].get('continues', {}).get('at_steps', 0):,d}" for seed in seeds)
                  + " steps of the new training). In these steps a run is first in its stage "
                  + f"{state['settings']['from_stage']} and then, once it has left it, in the next one; the stage left after: "
                  + ", ".join(f"seed {seed} {next((format(stage['steps'], ',d') for stage in states[seed].get('stages', []) if stage['chain'] == state['settings']['from_stage'] and 'steps' in stage), 'not within these steps')}"
                              for seed in seeds) + ". Every task is evaluated with the networks as they are, in whichever stage the run is.", ""]
        later = results.interpolated(tasks, mark="later")
        if later:
            lines += [f"The evaluations of seed{'s' if len(later) > 1 else ''} {', '.join(map(str, later))} at points of this axis were made after "
                      f"the runs, from the networks the runs stored at those steps (`{LATER_FILE}` in the folder of the run): their own evaluations "
                      f"lie between the points (the stages before ended off the axis' grid of {steps['every']:,d} steps) or the run was stopped "
                      "before it evaluated the step.", ""]
        between = results.interpolated(tasks)
        if between:
            lines += [f"The evaluations of seed{'s' if len(between) > 1 else ''} {', '.join(map(str, between))} lie between the points of this axis "
                      f"(their stages before ended off its grid of {steps['every']:,d} steps): their values at the points are interpolated linearly "
                      "between the two evaluations around each point.", ""]
    elif unfinished and "protoaction" in methods:
        lines += [f"**Not final: the curriculum runs of seed{'s' if len(unfinished) > 1 else ''} {', '.join(map(str, unfinished))} "
                  "are not finished.** Numbers and graphs use what is there.", ""]

    # --- the final networks (where they were evaluated), at the goal test of the setup and, if asked for, the looser one
    goals = {"setup": setup["goal_test"]}
    if state and args.both_goals:
        goals["loose"] = state["settings"]["loose_goal"]
    tables = {goal: final_table(results, goal) for goal in goals}
    columns = [(task, goal) for task in tasks for goal in goals]
    if not new_training and any(tables[goal].get((method, task)) for method in methods for task, goal in columns):
        lines += ["## Final networks", "", "| Method | " + " | ".join(f"{task}: {goal_name(goals[goal])}" for task, goal in columns) + " |",
                  "|---|" + "---|" * len(columns)]
        for method in methods:
            cells = []
            for task, goal in columns:
                values = list(tables[goal].get((method, task), {}).values())
                cells.append((mean_sd(values, 1) + (f" (n={len(values)})" if len(values) != len(seeds) else "")) if values else "not evaluated")
            lines.append(f"| {METHOD_NAMES[method]} | " + " | ".join(cells) + " |")
        lines += ["", f"Success in %, mean ± SD over seeds, on {setup['evaluation']['final_episodes']} stored scenes with "
                  f"{setup['evaluation'].get('actions', 'mean')} actions. The goal test of the experiment is {goal_name(goals['setup'])}"
                  + (f"; {goal_name(goals['loose'])} is a second reading of the same networks." if "loose" in goals else "."), ""]
        if "protoaction" in methods:
            lines += [f"{METHOD_NAMES['protoaction']}, every seed:", "", "| Seed | " + " | ".join(f"{task}: {goal_name(goals[goal])}" for task, goal in columns) + " |",
                      "|---|" + "---|" * len(columns)]
            for seed in seeds:
                lines.append(f"| {seed} | " + " | ".join(f"{tables[goal][('protoaction', task)][seed]:.0f}" if seed in tables[goal].get(("protoaction", task), {})
                                                         else "" for task, goal in columns) + " |")
            lines.append("")

    # --- the ProtoAction method at the last step every seed has, seed by seed
    if "protoaction" in methods:
        points = {task: {seed: results.task_points("protoaction", task, seed) for seed in seeds} for task in tasks}
        common = [step for step in sorted(set.intersection(*(set(points[task][seed]) for task in tasks for seed in seeds)) or [])
                  if step % steps["every"] == 0]
        if common and new_training:
            last = common[-1]
            lines += [f"## After {millions(last)} steps of the new training", "",
                      "| Seed | " + " | ".join(f"{task}: success (%) | {task}: position error (cm) | {task}: rotation error (°) | {task}: steps per episode"
                                              for task in tasks) + " |", "|---|" + "---|" * (4 * len(tasks))]
            rows = {task: [points[task][seed][last] for seed in seeds] for task in tasks}
            for index, seed in enumerate(seeds):
                lines.append(f"| {seed} | " + " | ".join(f"{rows[task][index]['success_rate']:.0f} | {100 * rows[task][index]['mean_position_error']:.1f} | "
                                                         f"{rows[task][index]['mean_rotation_error_deg']:.1f} | {rows[task][index]['mean_steps']:.0f}"
                                                         for task in tasks) + " |")
            lines.append("| **Mean ± SD** | " + " | ".join(
                f"**{mean_sd([row['success_rate'] for row in rows[task]], 1)}** | {mean_sd([100 * row['mean_position_error'] for row in rows[task]], 1)} | "
                f"{mean_sd([row['mean_rotation_error_deg'] for row in rows[task]], 1)} | {mean_sd([row['mean_steps'] for row in rows[task]])}"
                for task in tasks) + " |")
            first = {task: [points[task][seed][0]["success_rate"] for seed in seeds] for task in tasks}
            lines += ["", f"Evaluation on {setup['evaluation']['episodes']} stored scenes with {setup['evaluation'].get('actions', 'mean')} actions "
                      f"(episode limit {setup['simulator']['max_episode_steps']} steps). Before the new training (0 steps): "
                      + ", ".join(f"{task} {mean_sd(first[task], 1)} %" for task in tasks) + ".", ""]

    # --- the networks stored after the steps shown, on the final scenes
    finals = results.finals(tasks) if new_training else {}
    if any(finals.values()):
        native = setup["evaluation"].get("actions", "mean")
        other = "mean" if native == "sampled" else "sampled"
        lines += [f"## The networks after {millions(results.first)} steps of the new training, on the {setup['evaluation']['final_episodes']} final scenes", "",
                  "| Seed | " + " | ".join(f"{task}: success (%) | {task}: with {other} actions (%) | {task}: position error (cm) | {task}: rotation error (°)"
                                          for task in tasks) + " |", "|---|" + "---|" * (4 * len(tasks))]
        got = [seed for seed in seeds if all(native in finals[task].get(seed, {}) for task in tasks)]
        for seed in got:
            lines.append(f"| {seed} | " + " | ".join(
                f"{finals[task][seed][native]['success_rate']:.0f} | {finals[task][seed][other]['success_rate']:.0f} | "
                f"{100 * finals[task][seed][native]['mean_position_error']:.1f} | {finals[task][seed][native]['mean_rotation_error_deg']:.1f}"
                for task in tasks) + " |")
        if got:
            lines.append("| **Mean ± SD** | " + " | ".join(
                f"**{mean_sd([finals[task][seed][native]['success_rate'] for seed in got], 1)}** | "
                f"{mean_sd([finals[task][seed][other]['success_rate'] for seed in got], 1)} | "
                f"{mean_sd([100 * finals[task][seed][native]['mean_position_error'] for seed in got], 1)} | "
                f"{mean_sd([finals[task][seed][native]['mean_rotation_error_deg'] for seed in got], 1)}" for task in tasks) + " |")
        lines += ["", f"Evaluation with {native} actions, as in the final evaluation of the experiment"
                  + (f" ({len(got)} of {len(seeds)} seeds are evaluated)." if len(got) != len(seeds) else "."), ""]

    # --- the graphs
    figure_learning_curves(results, os.path.join(folder, "figure1_learning_curves.png"), tasks, methods)
    figure_steps_per_protoaction(results, os.path.join(folder, "figure2_steps_per_protoaction.png"), tasks, methods)
    lines += ["## Graphs", "", "![Figure 1](figure1_learning_curves.png)", "",
              f"Figure 1. Learning curves of {', '.join(METHOD_NAMES[method] for method in methods)} on {named}: success on each task, and the mean "
              f"of the tasks" + ("." if new_training else " against all environment steps spent."), "",
              "![Figure 2](figure2_steps_per_protoaction.png)", "",
              "Figure 2. Steps an evaluation episode spends in each ProtoAction over training (the stacked bars of `visualize_results.py`).", ""]
    pictures = []
    if not args.no_mygym_plots:
        written = export_for_visualize_results(results, os.path.join(folder, "mygym_format"), tasks, methods)
        pictures = draw_with_visualize_results(results, written, os.path.join(folder, "visualize_results"))
        if pictures:
            lines += ["Pictures drawn by myGym's own `visualize_results.py` from the same evaluations (`*_train.png` with success, reward, steps, "
                      "distance error and finished subgoals, `*_goals.png` with the steps per subgoal): "
                      + ", ".join(f"`{os.path.relpath(picture, folder)}`" for picture in pictures) + ".", ""]
            for overview in overview_of_pictures(pictures, folder, tasks, methods):
                lines += [f"![{os.path.basename(overview)}]({os.path.basename(overview)})", ""]

    # --- the curves as numbers
    lines += ["## Learning curves as numbers", "", f"Success in % on {setup['evaluation']['episodes']} stored scenes, mean ± SD over seeds (their number).", ""]
    for task in tasks:
        lines += curve_table(task, None, {method: results.task_curve(method, task) for method in methods}, steps["every"])
    lines += curve_table(f"Mean of {named}", results.run_axis()[0].replace(" (millions)", "").lower(),
                         {method: results.battery_curve(method, tasks) for method in methods}, steps["every"])
    with open(os.path.join(folder, "graphs.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines[:lines.index("## Graphs")]))
    print(f"Graphs and numbers: {folder}" + (f" ({len(pictures)} pictures of visualize_results.py in visualize_results/)" if pictures else ""))
    return 0


def parse_goal(text):
    position, orientation = (float(value) for value in text.split(","))
    return {"position": position, "orientation_deg": orientation}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("loose", help="final evaluation of the runs of run.py with the looser goal test")
    command.add_argument("--out", required=True, help="experiment folder")
    command.add_argument("--goal", type=parse_goal, default=dict(LOOSE_GOAL), metavar="METRES,DEGREES", help="the looser goal test (default: 0.10,30)")
    command.add_argument("--seeds", help="seeds to use instead of those of the setup")
    command.add_argument("--jobs", type=int, default=os.cpu_count() or 1, help="seeds evaluated at a time")
    command.add_argument("--redo", action="store_true", help="evaluate again what is already evaluated")
    command.set_defaults(function=loose)
    command = commands.add_parser("graphs", help="the graphs of the report for some tasks and methods only")
    command.add_argument("--out", required=True, help="experiment folder")
    command.add_argument("--tasks", help="tasks to draw, e.g. AGR,AGMR (default: the tasks with the ProtoAction trained through pose steps)")
    command.add_argument("--methods", help=f"methods to draw, of {','.join(METHOD_ORDER)} (default: protoaction)")
    command.add_argument("--name", help="name of the folder in <experiment folder>/report (default: made from the tasks and methods)")
    command.add_argument("--seeds", help="seeds to use instead of those of the setup")
    command.add_argument("--no-mygym-plots", action="store_true", help="do not run visualize_results.py")
    command.add_argument("--new-training", type=int, nargs="?", const=0, default=None, metavar="STEPS",
                         help="draw the runs with pose steps against the steps since their new training started, up to STEPS "
                              "(default: the budget per task of the setup)")
    command.add_argument("--both-goals", action="store_true", help="the final networks also at the looser goal test")
    command.set_defaults(function=graphs)
    args = parser.parse_args(argv)
    os.chdir(PROJECT_ROOT)
    return args.function(args)


if __name__ == "__main__":
    sys.exit(main())
