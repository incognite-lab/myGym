"""
Report of the ProtoAction experiment on the GPU (myGym/gpu/experiment.py): figures and tables in the
layout of the report of the PyBullet experiment (myGym/protoaction/report.py).

    python -m myGym.gpu.experiment_report --out <experiment folder> [--pybullet-report <report.md of the PyBullet experiment>]

Written to <experiment folder>/report: report.md, figure1_learning_curves_<family>.png,
figure2_steps_per_protoaction_<family>.png and results.json (every number of the tables).

Figure 1, per family of algorithms (PPO, ACKTR): success on the stored scenes against environment steps,
mean of the seeds with a band of one standard deviation. Panels (a)-(c): one task each; the methods that
train one task at a time are drawn over the steps of that task, the ProtoAction method over the steps
since it began to work towards the task: all its steps for AGM, the steps since the start of the stage
of the task for AGR and AGMR. Panel (d): the mean of the three tasks over every step spent, with the
single-task methods training the tasks one after the other.
"""
import argparse
import json
import os
import time

import numpy as np

from myGym.gpu.experiment import METHODS, TASKS, evaluation_grid, jobs_of, load_experiment, run_folder

FAMILIES = {"ppo": ("ppo", "ppo_pose", "multippo", "protoaction_multippo"),
            "acktr": ("acktr", "acktr_pose", "multiacktr", "protoaction_multiacktr")}
FAMILY_NAMES = {"ppo": "PPO", "acktr": "ACKTR"}
#: categorical slots of the palette in fixed order, by the role of a method; line style as second encoding
ROLE_STYLE = {
    "curriculum": dict(color="#257de0", linewidth=3.0, linestyle="-", zorder=5),
    "scratch": dict(color="#f47230", linewidth=1.6, linestyle="-", zorder=4),
    "single_joints": dict(color="#00b894", linewidth=2.0, linestyle=(0, (5, 2)), zorder=3),
    "single_pose": dict(color="#f2a600", linewidth=2.0, linestyle=(0, (1.2, 1.6)), zorder=2),
}
NETWORK_COLORS = {"approach": "#257de0", "grasp": "#f47230", "move": "#00b894", "rotate": "#f2a600", "whole task": "#737373"}
TEXT, QUIET, GRID = "#191919", "#666666", "#e6e6e6"
THRESHOLD = 80.0


def role(method: str) -> str:
    info = METHODS[method]
    return info["kind"] if info["kind"] != "single" else f"single_{info['interface']}"


def read_lines(path: str) -> list:
    if not os.path.exists(path):
        return []
    with open(path) as file:
        return [json.loads(line) for line in file if line.strip()]


def load_runs(out: str, setup: dict) -> dict:
    """{(method, task or None, seed): {"state", "evaluations", "progress", "folder"}} of the runs that are done."""
    runs = {}
    for job in jobs_of(setup):
        folder = run_folder(out, *job)
        path = os.path.join(folder, "state.json")
        if not os.path.exists(path):
            continue
        with open(path) as file:
            state = json.load(file)
        if state.get("status") != "done":
            continue
        runs[job] = {"state": state, "folder": folder, "evaluations": read_lines(os.path.join(folder, "evaluations.jsonl")),
                     "progress": read_lines(os.path.join(folder, "progress.jsonl"))}
    return runs


def points(run: dict, chain: str, kinds=("evaluation", "stage_start", "stage_end")) -> list:
    """(total steps, record) of the complete evaluations of a chain with sampled actions, one per step count."""
    found = {}
    for record in run["evaluations"]:
        if record["chain"] == chain and record["actions"] == "sampled" and record.get("complete", True) and record["kind"] in kinds:
            found[record["total_steps"]] = record
    return sorted(found.items())


def spread(values) -> float:
    return float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def mean_sd(values, digits: int = 1) -> str:
    values = list(values)
    if not values:
        return "n/a"
    return f"{np.mean(values):.{digits}f} ± {spread(values):.{digits}f}"


def millions(steps: float) -> str:
    return f"{steps / 1e6:.1f} M"


class Results:
    def __init__(self, out: str):
        self.out = out
        self.setup = load_experiment(out)
        self.gpu, self.steps = self.setup["gpu"], self.setup["gpu"]["steps"]
        self.runs = load_runs(out, self.setup)
        self.tasks = list(self.gpu["tasks"])
        self.scenes = self.gpu.get("evaluation_worlds", self.gpu["worlds"])      # scenes of an evaluation during training
        present = {job[0] for job in self.runs}
        self.methods = [method for family in FAMILIES.values() for method in family if method in present and method in self.gpu["methods"]]

    def seeds(self, method: str, task=None) -> list:
        return sorted(job[2] for job in self.runs if job[0] == method and job[1] == task)

    def is_curriculum(self, method: str) -> bool:
        return METHODS[method]["kind"] == "curriculum"

    def complete_seeds(self, method: str) -> list:
        """Seeds for which the method has every task."""
        if self.is_curriculum(method):
            return self.seeds(method)
        return sorted(set.intersection(*[set(self.seeds(method, task)) for task in self.tasks]))

    def final(self, method: str, task: str, seed: int, actions: str = "sampled"):
        job = (method, None if self.is_curriculum(method) else task, seed)
        if job not in self.runs:
            return None
        return self.runs[job]["state"]["final"].get(task, {}).get(actions)

    def finals(self, method: str, task: str, actions: str = "sampled") -> list:
        seeds = self.seeds(method, None if self.is_curriculum(method) else task)
        return [self.final(method, task, seed, actions) for seed in seeds]

    def stage_start(self, method: str, seed: int, chain: str) -> int:
        for stage in self.runs[(method, None, seed)]["state"]["stages"]:
            if stage["chain"] == chain:
                return stage["start_steps"]
        raise KeyError(chain)

    def origin(self, method: str, seed: int, task: str) -> int:
        """The step count of a curriculum run at which it begins to work towards a task."""
        stages = [stage["chain"] for stage in self.runs[(method, None, seed)]["state"]["stages"]]
        return self.stage_start(method, seed, task) if task in stages and task != "AGM" else 0

    def curve(self, method: str, task: str, seed: int, grid: np.ndarray, own_steps: bool = True) -> np.ndarray:
        """Success on a task at the step counts of grid (interpolated between the evaluations of the run)."""
        if self.is_curriculum(method):
            found = points(self.runs[(method, None, seed)], task)
            origin = self.origin(method, seed, task) if own_steps else 0
            x = np.array([steps - origin for steps, _ in found], dtype=float)
            y = np.array([record["success_rate"] for _, record in found])
            keep = x >= 0
            return np.interp(grid, x[keep], y[keep])
        found = points(self.runs[(method, task, seed)], task)
        return np.interp(grid, [steps for steps, _ in found], [record["success_rate"] for _, record in found])

    def battery(self, method: str, seed: int, grid: np.ndarray) -> np.ndarray:
        """Mean success of the three tasks against all steps spent; single-task methods train the tasks one after the other."""
        budget = self.steps["budget"]
        if self.is_curriculum(method):
            return np.mean([self.curve(method, task, seed, grid, own_steps=False) for task in self.tasks], axis=0)
        parts = [self.curve(method, task, seed, np.clip(grid - index * budget, 0, budget)) for index, task in enumerate(self.tasks)]
        return np.mean(parts, axis=0)

    def leaving_step(self, method: str, task: str, seed: int) -> int:
        """Steps after which a single-task run would be left by the rule of the curriculum (its evaluations stand for the checks)."""
        level, needed, in_a_row = self.gpu["leave_at_success"], self.gpu["checks_in_a_row"], 0
        for steps, record in points(self.runs[(method, task, seed)], task):
            in_a_row = in_a_row + 1 if steps > 0 and record["success_rate"] >= level else 0
            if in_a_row >= needed:
                return steps
        return self.steps["budget"]

    def battery_moving_on(self, method: str, seed: int, grid: np.ndarray) -> np.ndarray:
        """
        Mean success of the three tasks against all steps spent when a single-task method trains the tasks one
        after the other and moves on by the rule of the curriculum (the networks of a task stay as they are then).
        """
        if self.is_curriculum(method):
            return self.battery(method, seed, grid)
        start, parts = 0, []
        for index, task in enumerate(self.tasks):
            used = self.steps["budget"] if index == len(self.tasks) - 1 else self.leaving_step(method, task, seed)
            parts.append(self.curve(method, task, seed, np.clip(grid - start, 0, used)))
            start += used
        return np.mean(parts, axis=0)

    def first_reach(self, method: str, task: str, seed: int, own_steps: bool = True):
        """Steps at the first evaluation at which the task succeeds in THRESHOLD % of the scenes, or None."""
        if self.is_curriculum(method):
            found = points(self.runs[(method, None, seed)], task)
            origin = self.origin(method, seed, task) if own_steps else 0
        else:
            found, origin = points(self.runs[(method, task, seed)], task), 0
        for steps, record in found:
            if steps >= origin and record["success_rate"] >= THRESHOLD:
                return steps - origin
        return None

    def all_reach(self, method: str, seed: int):
        """Steps spent until all three tasks are at THRESHOLD %: summed over the tasks, or of the one curriculum run."""
        if self.is_curriculum(method):
            run = self.runs[(method, None, seed)]
            per_step = {}
            for task in self.tasks:
                for steps, record in points(run, task):
                    per_step.setdefault(steps, {})[task] = record["success_rate"]
            for steps in sorted(per_step):
                if len(per_step[steps]) == len(self.tasks) and min(per_step[steps].values()) >= THRESHOLD:
                    return steps
            return None
        each = [self.first_reach(method, task, seed) for task in self.tasks]
        return None if any(value is None for value in each) else sum(each)


# ---- figures -----------------------------------------------------------------------------------------
def style_axis(ax, title: str, xlabel: str) -> None:
    from matplotlib.ticker import MaxNLocator
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
    ax.set_title(title, fontsize=11, color=TEXT, loc="left")
    ax.set_xlabel(xlabel, fontsize=9, color=QUIET)
    ax.set_ylim(-2, 102)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.tick_params(colors=QUIET, labelsize=9, length=0)


def figure_learning_curves(results: Results, family: str, path: str, until: int = None) -> bool:
    """
    :param until: panels (a)-(c) show the first `until` steps (default: the whole task budget)
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    methods = [method for method in FAMILIES[family] if method in results.methods]
    if not methods:
        return False
    budget, every = results.steps["budget"], results.steps["check"]
    shown = until or budget
    grid = np.arange(0, shown + 1, every, dtype=float)
    total_grid = np.arange(0, len(results.tasks) * budget + 1, every, dtype=float)
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.4), sharey=True, gridspec_kw={"width_ratios": [1, 1, 1, 1.25]})
    fig.patch.set_facecolor("white")
    handles = {}
    counts = []

    def draw(ax, x, curves, method):
        style = ROLE_STYLE[role(method)]
        mean, sd = np.mean(curves, axis=0), (np.std(curves, axis=0, ddof=1) if len(curves) > 1 else np.zeros(len(x)))
        ax.fill_between(x / 1e6, np.clip(mean - sd, 0, 100), np.clip(mean + sd, 0, 100), color=style["color"], alpha=0.14, linewidth=0, zorder=1)
        line, = ax.plot(x / 1e6, mean, solid_capstyle="round", dash_capstyle="round", label=METHODS[method]["label"], **style)
        handles[method] = line

    for ax, (letter, task) in zip(axes, zip("abc", results.tasks)):
        for method in methods:
            seeds = results.seeds(method, None if results.is_curriculum(method) else task)
            if seeds:
                draw(ax, grid, [results.curve(method, task, seed, grid) for seed in seeds], method)
                counts.append(len(seeds))
        style_axis(ax, f"({letter}) {task}", "Environment steps (millions)")
        ax.set_xlim(-0.02 * shown / 1e6, 1.02 * shown / 1e6)
    ax = axes[3]
    total = len(results.tasks) * budget / 1e6
    ax.set_xlim(-0.02 * total, 1.02 * total)
    for method in methods:
        seeds = results.complete_seeds(method)
        if seeds:
            draw(ax, total_grid, [results.battery(method, seed, total_grid) for seed in seeds], method)
    for index, task in enumerate(results.tasks):
        if index:
            ax.axvline(index * budget / 1e6, color="#bbbbbb", linewidth=1, linestyle=(0, (2, 3)))
        ax.text((index + 0.5) * budget / 1e6, 8, task, ha="center", va="top", fontsize=8.5, color=QUIET, clip_on=True)
    style_axis(ax, "(d) Battery: mean of the three tasks", "All environment steps spent (millions)")
    axes[0].set_ylabel("Successful episodes (%)", fontsize=9, color=QUIET)
    fig.legend([handles[m] for m in methods], [METHODS[m]["label"] for m in methods], loc="upper center", ncol=len(methods),
               frameon=False, fontsize=10, labelcolor=TEXT, handlelength=3.2, bbox_to_anchor=(0.5, 1.0))
    seeds_text = (f"{min(counts)}" if min(counts) == max(counts) else f"{min(counts)} to {max(counts)}") + (" seed" if max(counts) == 1 else " seeds")
    fig.text(0.5, 0.005, f"Mean of {seeds_text} ± 1 SD; {results.scenes:,d} stored evaluation scenes per point, sampled actions."
             + (f" (a)-(c): the first {millions(shown)} of the {millions(budget)} steps per task." if shown < budget else "")
             + "\nProtoAction steps: (a) all steps of the curriculum, (b, c) steps since the start of the task's own stage, (d) every step. "
             "In (d) the single-task methods train AGM, AGR, AGMR one after the other.",
             ha="center", va="bottom", fontsize=8.5, color=QUIET, linespacing=1.4)
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)
    return True


def figure_steps_per_protoaction(results: Results, family: str, path: str) -> bool:
    """Mean steps an evaluation episode spends in each ProtoAction, as a share of the episode limit, against the steps of training."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    methods = [method for method in FAMILIES[family] if method in results.methods]
    if not methods:
        return False
    limit, budget = results.setup["simulator"]["max_episode_steps"], results.steps["budget"]
    grid = np.arange(0, budget + 1, results.steps["check"], dtype=float)
    letters = {"A": "approach", "G": "grasp", "M": "move", "R": "rotate"}
    fig, axes = plt.subplots(len(results.tasks), len(methods), figsize=(max(4.6 * len(methods), 13.0), 3.3 * len(results.tasks)), sharey=True, squeeze=False)
    fig.patch.set_facecolor("white")
    for row, task in enumerate(results.tasks):
        for column, method in enumerate(methods):
            ax = axes[row][column]
            curriculum = results.is_curriculum(method)
            per_seed = []
            for seed in results.seeds(method, None if curriculum else task):
                run = results.runs[(method, None if curriculum else task, seed)]
                origin = results.origin(method, seed, task) if curriculum else 0
                found = [(steps - origin, record["mean_steps_in_primitive"]) for steps, record in points(run, task) if steps >= origin]
                if found:
                    x = np.array([steps for steps, _ in found], dtype=float)
                    y = np.array([values for _, values in found])
                    per_seed.append(np.stack([np.interp(grid, x, y[:, k]) for k in range(y.shape[1])]))
            if per_seed:
                shares = np.mean(per_seed, axis=0) / limit * 100.0                    # (ProtoActions, grid)
                if METHODS[method]["kind"] == "single":
                    layers, colors = [shares.sum(axis=0)], [NETWORK_COLORS["whole task"]]
                else:
                    layers, colors = list(shares), [NETWORK_COLORS[letters[letter]] for letter in task]
                ax.stackplot(grid / 1e6, *layers, colors=colors, edgecolor="white", linewidth=1.5)
            ax.set_title(f"{task} · {METHODS[method]['label']}", fontsize=10.5, color=TEXT, loc="left")
            ax.set_ylim(0, 100)
            ax.set_xlim(0, budget / 1e6)
            ax.grid(axis="y", color=GRID, linewidth=1)
            ax.set_axisbelow(True)
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            ax.spines["bottom"].set_color("#bbbbbb")
            ax.tick_params(colors=QUIET, labelsize=9, length=0)
            if column == 0:
                ax.set_ylabel("Share of the episode limit (%)", fontsize=9, color=QUIET)
            if row == len(results.tasks) - 1:
                ax.set_xlabel("Environment steps (millions)", fontsize=9, color=QUIET)
    names = ["approach", "grasp", "move", "rotate", "whole task"]
    handles = [Patch(facecolor=NETWORK_COLORS[name], edgecolor="white") for name in names]
    labels = names[:4] + ["whole task (the one network of a classical method)"]
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, fontsize=10, labelcolor=TEXT, bbox_to_anchor=(0.5, 1.0))
    fig.text(0.5, 0.004, f"Mean steps an evaluation episode spends in each ProtoAction, as a share of the limit of {limit} steps (mean over seeds and "
             f"{results.scenes:,d} stored scenes); the white rest of an episode is unused. A low stack means the task is solved quickly. "
             "ProtoAction method: steps as in Figure 1 (a)-(c).", ha="center", fontsize=8.5, color=QUIET)
    fig.tight_layout(rect=(0, 0.025, 1, 0.955))
    fig.savefig(path, dpi=130, facecolor="white")
    plt.close(fig)
    return True


def figure_battery_moving_on(results: Results, path: str) -> bool:
    """The battery (mean of the three tasks) against all steps spent when every method moves on to the next task by the same rule."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    families = [family for family in FAMILIES if any(method in results.methods for method in FAMILIES[family])]
    if not families:
        return False
    total, every = len(results.tasks) * results.steps["budget"], results.steps["check"]
    grid = np.arange(0, total + 1, every, dtype=float)
    fig, axes = plt.subplots(1, len(families), figsize=(7.2 * len(families), 4.4), sharey=True, squeeze=False)
    fig.patch.set_facecolor("white")
    counts = []
    for ax, family in zip(axes[0], families):
        handles, labels = [], []
        for method in [method for method in FAMILIES[family] if method in results.methods]:
            seeds = results.complete_seeds(method)
            if not seeds:
                continue
            counts.append(len(seeds))
            curves = np.array([results.battery_moving_on(method, seed, grid) for seed in seeds])
            style = ROLE_STYLE[role(method)]
            mean, sd = curves.mean(axis=0), (curves.std(axis=0, ddof=1) if len(curves) > 1 else np.zeros(len(grid)))
            ax.fill_between(grid / 1e6, np.clip(mean - sd, 0, 100), np.clip(mean + sd, 0, 100), color=style["color"], alpha=0.14, linewidth=0, zorder=1)
            line, = ax.plot(grid / 1e6, mean, solid_capstyle="round", dash_capstyle="round", **style)
            handles.append(line)
            labels.append(METHODS[method]["label"])
        style_axis(ax, f"{FAMILY_NAMES[family]} family", "All environment steps spent (millions)")
        ax.set_xlim(-0.02 * total / 1e6, 1.02 * total / 1e6)
        ax.legend(handles, labels, loc="lower right", frameon=False, fontsize=9, labelcolor=TEXT, handlelength=3.2)
    axes[0][0].set_ylabel("Successful episodes, mean of the three tasks (%)", fontsize=9, color=QUIET)
    seeds_text = (f"{min(counts)}" if min(counts) == max(counts) else f"{min(counts)} to {max(counts)}") + (" seed" if max(counts) == 1 else " seeds")
    fig.text(0.5, 0.005, f"Mean of {seeds_text} ± 1 SD. The single-task methods train AGM, AGR, AGMR one after the other and leave a task as the curriculum leaves a stage "
             f"({results.gpu['leave_at_success']:g} % at {results.gpu['checks_in_a_row']} evaluations in a row);\nthe rest of the {millions(total)} steps goes to the last task. "
             "Put together from the single-task runs, in which training went on.", ha="center", va="bottom", fontsize=8.5, color=QUIET, linespacing=1.4)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)
    return True


def figure_steps_to_threshold(results: Results, path: str) -> bool:
    """Steps until a task reaches THRESHOLD %: the median over seeds as a bar, every seed as a dot."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    families = [family for family in FAMILIES if any(method in results.methods for method in FAMILIES[family])]
    if not families:
        return False
    budget = results.steps["budget"] / 1e6
    fig, axes = plt.subplots(len(families), len(results.tasks), figsize=(5.2 * len(results.tasks), 0.6 + 2.2 * len(families)), squeeze=False, sharex=True)
    fig.patch.set_facecolor("white")
    for row, family in enumerate(families):
        methods = [method for method in FAMILIES[family] if method in results.methods]
        for column, task in enumerate(results.tasks):
            ax = axes[row][column]
            for position, method in enumerate(methods):
                y = len(methods) - 1 - position
                seeds = results.seeds(method, None if results.is_curriculum(method) else task)
                reached = [results.first_reach(method, task, seed) for seed in seeds]
                got = np.array([value for value in reached if value is not None], dtype=float) / 1e6
                color = ROLE_STYLE[role(method)]["color"]
                if len(got):
                    median = float(np.median(got))
                    ax.barh(y, median, height=0.5, color=color, edgecolor="white", linewidth=1.5, zorder=2)
                    offsets = (np.linspace(-0.14, 0.14, len(got)) if len(got) > 1 else np.zeros(1))
                    ax.scatter(got, y + offsets, s=22, color="#333333", edgecolor="white", linewidth=1.0, zorder=3, clip_on=False)
                    label = f"{median:.1f} M" + (f"  ({len(got)} of {len(reached)} seeds)" if len(got) < len(reached) else "")
                    ax.text(max(float(got.max()), median) + 0.015 * budget, y, label, va="center", ha="left", fontsize=8.5, color=TEXT)
                elif reached:
                    ax.text(0.015 * budget, y, f"not reached (0 of {len(reached)} seed{'s' if len(reached) > 1 else ''})", va="center", ha="left", fontsize=8.5, color=QUIET)
            ax.set_yticks(range(len(methods)))
            ax.set_yticklabels([METHODS[method]["label"] for method in reversed(methods)] if column == 0 else [""] * len(methods), fontsize=9, color=TEXT)
            ax.set_ylim(-0.6, len(methods) - 0.4)
            ax.set_xlim(0, budget)
            ax.set_title(f"{task} · {FAMILY_NAMES[family]}", fontsize=10.5, color=TEXT, loc="left")
            ax.grid(axis="x", color=GRID, linewidth=1)
            ax.set_axisbelow(True)
            for side in ("top", "right", "bottom"):
                ax.spines[side].set_visible(False)
            ax.spines["left"].set_color("#bbbbbb")
            ax.tick_params(colors=QUIET, labelsize=9, length=0)
            if row == len(families) - 1:
                ax.set_xlabel(f"Environment steps until {THRESHOLD:g} % success (millions)", fontsize=9, color=QUIET)
    fig.text(0.5, 0.004, f"Bar: median over the seeds that reached {THRESHOLD:g} % on the stored scenes; dots: the seeds. Single-task methods: steps of the training of the task.\n"
             "ProtoAction methods: AGM all steps of the curriculum, AGR and AGMR the steps since the start of the task's own stage (0: reached before any training on it).",
             ha="center", va="bottom", fontsize=8.5, color=QUIET, linespacing=1.4)
    fig.tight_layout(rect=(0, 0.09 if len(families) == 1 else 0.06, 1, 1))
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)
    return True


# ---- tables ------------------------------------------------------------------------------------------
def holm(p_values: list) -> list:
    """Holm-Bonferroni adjusted p-values, in the order given."""
    order = np.argsort(p_values)
    adjusted, running = [0.0] * len(p_values), 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(p_values) - rank) * p_values[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def bold_best(cells: list, values: list) -> list:
    known = [value for value in values if value is not None]
    if not known:
        return cells
    best = max(known)
    return [f"**{cell}**" if value is not None and abs(value - best) < 0.05 else cell for cell, value in zip(cells, values)]   # equal as printed


def table(header: list, rows: list) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def write_report(results: Results, pybullet_report: str = None) -> str:
    from scipy.stats import mannwhitneyu
    out, gpu, steps, tasks, methods = results.out, results.gpu, results.steps, results.tasks, results.methods
    folder = os.path.join(out, "report")
    os.makedirs(folder, exist_ok=True)
    numbers = {"methods": {}, "tests": [], "curriculum": {}}
    goal = results.setup["goal_test"]
    text = [f"# ProtoAction experiment on the GPU: {os.path.basename(out)}", "",
            f"Folder: `{out}`  ",
            f"Written {time.strftime('%Y-%m-%d %H:%M')}. Simulator: Bullet 4 on the GPU, {gpu['worlds']:,d} worlds per training, rollouts of {gpu['rollout']} steps. "
            f"Budget {steps['budget']:,d} steps per task, {steps['total']:,d} per seed; seeds {', '.join(str(s) for s in gpu['seeds'])}; goal test: within "
            f"{100 * goal['position']:g} cm of the target and, in chains with Rotate, within {goal['orientation_deg']:g}° of its orientation.", "",
            f"A chain goes on from Approach when the gripper is within {100 * results.setup.get('gripper_at_distance', 0.02):g} cm of the object. "
            f"Settings of the hand-written reward of the classical methods: `{json.dumps(results.setup.get('handcrafted'))}`. "
            f"Every evaluation during training plays one episode in each of {results.scenes:,d} stored scenes, the final evaluation in {gpu['worlds']:,d} "
            "(the same scenes for every method and seed), with sampled actions unless said otherwise. Evaluations run in worlds of their own, so the "
            f"episodes of training are not interrupted; {evaluation_grid(steps)} (single-task methods: the run is the stage). In the curriculum a task is "
            "evaluated at these points once each of its networks has had training, and at the start and end of every stage in any case. "
            "Values are success in %, mean ± SD (n − 1) over seeds.", ""]

    notes = os.path.join(out, "report_notes.md")
    if os.path.exists(notes):
        with open(notes) as file:
            text += [file.read().strip(), ""]

    # -- Table 1
    text += ["## Table 1. Success at equal budget", ""]
    rows, columns = [], {task: [] for task in tasks + ["mean"]}
    for method in methods:
        info = METHODS[method]
        per_task = {task: [v for v in results.finals(method, task) if v is not None] for task in tasks}
        complete = results.complete_seeds(method)
        means = [np.mean([results.final(method, task, seed) for task in tasks]) for seed in complete]
        reach = [results.all_reach(method, seed) for seed in complete]
        got = [value for value in reach if value is not None]
        until = (f"{millions(np.mean(got))}" + (f" ± {millions(spread(got))}" if len(got) > 1 else "") + f" ({len(got)} of {len(reach)} seed{'s' if len(reach) != 1 else ''})") if got \
            else f"not reached (0 of {len(reach)} seed{'s' if len(reach) != 1 else ''})"
        stored = len(tasks) if info["kind"] == "single" else (sum(len(task) for task in tasks) if info["kind"] == "scratch" else len(set("".join(tasks))))
        rows.append([info["label"]] + [mean_sd(per_task[task]) for task in tasks] + [mean_sd(means), until, stored, len(tasks) if info["kind"] == "single" else 0])
        for task in tasks:
            columns[task].append(np.mean(per_task[task]) if per_task[task] else None)
        columns["mean"].append(np.mean(means) if means else None)
        numbers["methods"][method] = {"label": info["label"], "final": per_task, "final_mean_actions": {task: results.finals(method, task, "mean") for task in tasks},
                                      "battery_mean": means, "steps_until_all_tasks": reach, "seeds": complete}
    for position, task in enumerate(tasks + ["mean"], start=1):
        for family in FAMILIES.values():                       # the best of each family of algorithms
            members = [index for index, method in enumerate(methods) if method in family]
            cells = bold_best([rows[index][position] for index in members], [columns[task][index] for index in members])
            for index, cell in zip(members, cells):
                rows[index][position] = cell
    text += [table(["Method"] + tasks + ["Mean", f"Steps until all three tasks reach {THRESHOLD:g} %", "Networks stored", "Rewards written by hand"], rows), "",
             f"Success rate in %, mean ± SD over seeds ({gpu['worlds']:,d} stored scenes, final networks, sampled actions), after {millions(steps['total'])} environment steps "
             f"per seed: the single-task methods spend {millions(steps['budget'])} on each task, the ProtoAction methods {millions(steps['total'])} on the whole curriculum. "
             "Best value per column and family of algorithms (PPO, ACKTR) in bold. Steps until all three tasks reach the threshold: summed over the three trainings for the single-task methods, "
             f"the step count of the one run for the ProtoAction methods; measured at the evaluation points.", ""]

    # -- tests
    test_rows = []
    for family, members in FAMILIES.items():
        proto = members[3]
        if proto not in methods:
            continue
        for other in members[:3]:
            if other not in methods:
                continue
            found = []
            for task in tasks:
                a = [v for v in results.finals(proto, task) if v is not None]
                b = [v for v in results.finals(other, task) if v is not None]
                if len(a) > 1 and len(b) > 1:
                    statistic, p = mannwhitneyu(a, b, alternative="two-sided")
                    found.append((task, float(statistic), float(p), float(np.mean(a) - np.mean(b))))
            for (task, statistic, p, difference), adjusted in zip(found, holm([f[2] for f in found])):
                test_rows.append([f"{METHODS[proto]['label']} vs {METHODS[other]['label']}", task, f"{difference:+.1f}", f"{statistic:.1f}", f"{p:.4f}", f"{adjusted:.4f}"])
                numbers["tests"].append({"measure": "final_success", "a": proto, "b": other, "task": task, "difference": difference, "U": statistic, "p": p, "p_holm": adjusted})
    if test_rows:
        text += [table(["Comparison", "Task", "Difference of means (points)", "U", "p", "p after Holm–Bonferroni"], test_rows), "",
                 "Mann–Whitney U, two-sided, on the per-seed success of the final networks; Holm–Bonferroni over the three tasks of each comparison.", ""]

    rows = []
    for method in methods:
        per_task = {task: [v for v in results.finals(method, task, "mean") if v is not None] for task in tasks}
        complete = results.complete_seeds(method)
        rows.append([METHODS[method]["label"]] + [mean_sd(per_task[task]) for task in tasks]
                    + [mean_sd([np.mean([results.final(method, task, seed, "mean") for task in tasks]) for seed in complete])])
    text += ["The same final networks and scenes with **mean actions** instead:", "", table(["Method"] + tasks + ["Mean"], rows), ""]

    # -- steps to the threshold
    rows = []
    for method in methods:
        cells = []
        for task in tasks:
            seeds = results.seeds(method, None if results.is_curriculum(method) else task)
            reached = [results.first_reach(method, task, seed) for seed in seeds]
            got = [value for value in reached if value is not None]
            cell = f"{millions(np.median(got))} ({len(got)}/{len(reached)})" if got else f"not reached (0/{len(reached)})"
            if results.is_curriculum(method) and task != "AGM":
                total = [results.first_reach(method, task, seed, own_steps=False) for seed in seeds]
                total = [value for value in total if value is not None]
                cell += f"; {millions(np.median(total))} with all steps before" if total else ""
            cells.append(cell)
            numbers["methods"][method].setdefault("steps_to_threshold", {})[task] = reached
        rows.append([METHODS[method]["label"]] + cells)
    text += [f"## Table 1b. Steps until a task reaches {THRESHOLD:g} %", "", table(["Method"] + tasks, rows), "",
             f"Median over the seeds that reached {THRESHOLD:g} % of the step count at the first evaluation with that success (seeds that reached it / all seeds). "
             "Single-task methods: steps of the training of that task. ProtoAction methods: AGM counts every step of the curriculum; AGR and AGMR count the steps "
             "since the start of the task's own stage (0.0 M: reached without any training on it), and after the semicolon every step of the run before.", ""]
    test_rows = []
    never = 10 * steps["total"]                                # a seed that never reached the threshold ranks after all that did
    for family, members in FAMILIES.items():
        proto = members[3]
        if proto not in methods:
            continue
        for other in members[:3]:
            if other not in methods:
                continue
            found = []
            for task in tasks:
                a = [never if v is None else v for v in numbers["methods"][proto]["steps_to_threshold"][task]]
                b = [never if v is None else v for v in numbers["methods"][other]["steps_to_threshold"][task]]
                if len(a) > 1 and len(b) > 1:
                    statistic, p = mannwhitneyu(a, b, alternative="two-sided")
                    found.append((task, float(statistic), float(p), float(np.median(a)), float(np.median(b))))
            for (task, statistic, p, median_a, median_b), adjusted in zip(found, holm([f[2] for f in found])):
                show = lambda value: "not reached" if value >= never else millions(value)
                test_rows.append([f"{METHODS[proto]['label']} vs {METHODS[other]['label']}", task, show(median_a), show(median_b), f"{statistic:.1f}", f"{p:.4f}", f"{adjusted:.4f}"])
                numbers["tests"].append({"measure": "steps_to_threshold", "a": proto, "b": other, "task": task, "median_a": median_a, "median_b": median_b,
                                         "U": statistic, "p": p, "p_holm": adjusted})
    if test_rows:
        text += [table(["Comparison", "Task", "Median, ProtoAction", "Median, other", "U", "p", "p after Holm–Bonferroni"], test_rows), "",
                 f"Mann–Whitney U, two-sided, on the per-seed steps until {THRESHOLD:g} % (medians over all seeds; a seed that never reached it ranks last); "
                 "the ProtoAction steps are those of the first number of the table above. Holm–Bonferroni over the three tasks of each comparison.", ""]

    # -- every seed
    text += ["Every seed (success in %, the evaluation of Table 1):", ""]
    for family, members in FAMILIES.items():
        shown = [method for method in members if method in methods]
        if not shown:
            continue
        header = ["Seed"] + [f"{METHODS[method]['label']}: {task}" for method in shown for task in tasks]
        rows = []
        for seed in gpu["seeds"]:
            cells = [results.final(method, task, seed) for method in shown for task in tasks]
            if any(cell is not None for cell in cells):
                rows.append([seed] + ["" if cell is None else f"{cell:.1f}" for cell in cells])
        text += [table(header, rows), ""]

    # -- exchange test
    path = os.path.join(out, "exchange.json")
    if os.path.exists(path):
        with open(path) as file:
            exchanged = json.load(file)
        short = {"approach": "A", "grasp": "G", "move": "M", "rotate": "R"}
        rows = []
        for method in [m for m in methods if any(entry["method"] == m for entry in exchanged)]:
            for task in tasks:
                together = [v for v in results.finals(method, task) if v is not None]
                rows.append([METHODS[method]["label"], task, f"all from the {task} run", "yes", f"{mean_sd(together)} (n={len(together)})"])
                seen = []
                for entry in exchanged:
                    key = json.dumps(entry["sources"], sort_keys=True)
                    if entry["method"] == method and entry["chain"] == task and key not in seen:
                        seen.append(key)
                        values = [e["success_rate"] for e in exchanged if e["method"] == method and e["chain"] == task and json.dumps(e["sources"], sort_keys=True) == key]
                        by_run = {}
                        for name, source in entry["sources"].items():
                            by_run.setdefault(source, []).append(short[name])
                        rows.append([METHODS[method]["label"], task, "; ".join(f"{', '.join(names)} from the {source} run" for source, names in by_run.items()),
                                     "no", f"{mean_sd(values)} (n={len(values)})"])
        numbers["exchange"] = exchanged
        text += ["## Table 2. Exchanging ProtoAction networks", "", table(["Method", "Chain evaluated", "Networks used", "Trained together?", "Success (%)"], rows), "",
                 "Networks trained in separate tasks (from scratch, same seed) are put together without further training. A single-network policy has no parts to exchange.", ""]

    # -- curriculum
    for method in methods:
        if not results.is_curriculum(method):
            continue
        seeds = results.seeds(method)
        stage_names = gpu["stages"]
        rows = []
        for seed in seeds:
            stages = {stage["chain"]: stage for stage in results.runs[(method, None, seed)]["state"]["stages"]}
            rows.append([seed] + [f"{millions(stages[c]['steps'])}{'*' if stages[c]['left_by'] == 'success' else ''}, {stages[c]['success_rate']:.0f} %" for c in stage_names])
        text += [f"## Curriculum: {METHODS[method]['label']}", "",
                 f"Stages {' → '.join(stage_names)}. Steps used per stage and the success of the stage's chain at its end (* = left because the chain reached "
                 f"{gpu['leave_at_success']:g} % at {gpu['checks_in_a_row']} checks in a row; unused steps move on). Frozen networks: "
                 + "; ".join(f"{chain}: {', '.join(names)}" for chain, names in gpu["frozen"].items()) + ".", "", table(["Seed"] + stage_names, rows), ""]
        # the tasks when each stage ends, and AGMR put together before any training on it
        rows = []
        record = {}
        for chain in stage_names:
            values = {task: [] for task in tasks}
            for seed in seeds:
                for stage in results.runs[(method, None, seed)]["state"]["stages"]:
                    if stage["chain"] == chain:
                        for task in tasks:
                            values[task].append(stage["tasks"][task])
            rows.append([f"end of {chain}"] + [mean_sd(values[task]) for task in tasks])
            record[chain] = values
        numbers["curriculum"][method] = record
        text += ["Success of the three tasks with the networks of the library when each stage ends (%, mean ± SD over seeds):", "", table(["When"] + tasks, rows), "",
                 "The AGMR column at the end of AGR is AGMR put together from the trained networks before any training on it.", ""]

    # -- PyBullet
    rows, any_pybullet = [], False
    for method in methods:
        found = {}
        for seed in gpu["seeds"]:
            for task in tasks:
                job = (method, None if results.is_curriculum(method) else task, seed)
                path = os.path.join(run_folder(out, *job), f"pybullet_{task}.json")
                if os.path.exists(path):
                    with open(path) as file:
                        for evaluation in json.load(file)["evaluations"]:
                            found.setdefault((evaluation["actions"], evaluation["ik"]), {}).setdefault(task, []).append(evaluation["success_rate"])
        for (actions, ik), per_task in sorted(found.items()):
            any_pybullet = True
            how = {"same": "least squares, as on the GPU", "pybullet": "PyBullet's solver", "none": "no pose steps"}[ik]
            rows.append([METHODS[method]["label"], actions, how] + [f"{mean_sd(per_task[task])} (n={len(per_task[task])})" if per_task.get(task) else "–" for task in tasks])
            numbers["methods"][method].setdefault("pybullet", {})[f"{actions}/{ik}"] = per_task
    if any_pybullet:
        text += ["## Table 3. The same networks in PyBullet", "", table(["Method", "Actions", "Inverse kinematics of pose steps"] + tasks, rows), "",
                 "The final networks, trained on the GPU only, on the stored scenes of the PyBullet experiment (success in %, mean ± SD over seeds). "
                 "Nothing is adapted to PyBullet. A dash: the row does not apply to the task (only chains with Rotate use pose steps in the multi-network methods).", ""]

    # -- videos of example episodes
    rows = []
    for method in methods:
        for task in tasks:
            shown, count, runs = {"solved": None, "not_solved": None}, {"solved": 0, "not_solved": 0}, 0
            for seed in gpu["seeds"]:
                videos = os.path.join(run_folder(out, method, None if results.is_curriculum(method) else task, seed), "videos")
                path = os.path.join(videos, f"examples_{task}.json")
                if not os.path.exists(path):
                    continue
                runs += 1
                with open(path) as file:
                    examples = json.load(file)
                for kind in shown:
                    example = examples.get(kind)
                    if example:
                        count[kind] += 1
                        if shown[kind] is None:
                            links = ", ".join(f"[{name}]({os.path.relpath(os.path.join(videos, file), folder)})" for name, file in example["files"].items())
                            shown[kind] = f"seed {seed}, scene {example['scene']}, {example['steps']} steps: {links}"
            if runs:
                rows.append([METHODS[method]["label"], task, shown["solved"] or "none", f"{count['solved']} of {runs}",
                             shown["not_solved"] or "none", f"{count['not_solved']} of {runs}"])
    if rows:
        text += ["## Videos of episodes", "",
                 table(["Method", "Task", "A solved episode", "Runs that have one", "An unsolved episode", "Runs that have one"], rows), "",
                 "Each run and task has one solved and one unsolved episode stored as GIF and MP4 in `runs/<method>/<task or curriculum>/seed_<n>/videos/` "
                 "(listed in `examples_<task>.json` there), when its evaluation has one: the first of each kind among the 100 stored scenes of the "
                 "PyBullet evaluation of Table 3 with sampled actions, played again in PyBullet with a camera. The GPU simulator draws no pictures. "
                 "The table links the videos of the first seed that has one; a method that solves (or fails) all 100 scenes in every run has none of the other kind.", ""]

    # -- speed
    rows = []
    for method in methods:
        jobs = [job for job in results.runs if job[0] == method]
        train = [results.runs[job]["state"]["training_seconds"] for job in jobs]
        evaluate = [results.runs[job]["state"]["evaluation_seconds"] for job in jobs]
        fps = [np.mean([record["fps"] for record in results.runs[job]["progress"]]) for job in jobs]
        rows.append([METHODS[method]["label"], len(jobs), f"{np.mean(fps):,.0f}", f"{np.mean(train) / 60:.1f}", f"{np.mean(evaluate) / 60:.1f}"])
    text += ["## Speed", "", table(["Method", "Runs", "Training steps per second (mean)", "Training time per run (min)", "Evaluation time per run (min)"], rows), "",
             "Measured while several trainings shared the GPU.", ""]

    # -- figures
    text += ["## Figures", ""]
    dense = steps.get("dense_until")
    for family in FAMILIES:
        name = f"figure1_learning_curves_{family}.png"
        if figure_learning_curves(results, family, os.path.join(folder, name), until=dense):
            text += [f"![Figure 1, {FAMILY_NAMES[family]}]({name})", "", f"Figure 1 ({FAMILY_NAMES[family]} family). Learning curves per task"
                     + (f" over the first {millions(dense)} steps, where the evaluations are dense," if dense else "") + " and for the battery.", ""]
        name = f"figure1_whole_budget_{family}.png"
        if dense and figure_learning_curves(results, family, os.path.join(folder, name)):
            text += [f"![Figure 1 over the whole budget, {FAMILY_NAMES[family]}]({name})", "", f"Figure 1 ({FAMILY_NAMES[family]} family) over the whole task budget.", ""]
    name = "figure4_battery_moving_on.png"
    if figure_battery_moving_on(results, os.path.join(folder, name)):
        text += [f"![Figure 4]({name})", "", "Figure 4. The battery when every method moves on to the next task by the rule of the curriculum. In panel (d) of Figure 1 "
                 "the single-task methods spend their whole budget on a task before the next one starts; here they leave a task as soon as the rule allows. "
                 "After the first 19.7 M steps of a task its evaluations are 7.9 M steps apart, so a task left that late is left up to 7.9 M steps later than with a check at every 1.97 M." 
                 if steps.get("dense_until") else "Figure 4. The battery when every method moves on to the next task by the rule of the curriculum.", ""]
    name = "figure3_steps_to_threshold.png"
    if figure_steps_to_threshold(results, os.path.join(folder, name)):
        text += [f"![Figure 3]({name})", "", f"Figure 3. Steps until a task reaches {THRESHOLD:g} % (the numbers of Table 1b).", ""]
    for family in FAMILIES:
        name = f"figure2_steps_per_protoaction_{family}.png"
        if figure_steps_per_protoaction(results, family, os.path.join(folder, name)):
            text += [f"![Figure 2, {FAMILY_NAMES[family]}]({name})", "", f"Figure 2 ({FAMILY_NAMES[family]} family). Where the steps of an evaluation episode go.", ""]

    if pybullet_report and os.path.exists(pybullet_report):
        with open(pybullet_report) as file:
            lines = file.read().split("\n")
        start = next((i for i, line in enumerate(lines) if line.startswith("## Table 1")), None)
        if start is not None:
            block = []
            for line in lines[start + 1:]:
                if line.startswith("|"):
                    block.append(line)
                elif block:
                    break
            text += ["## For comparison: the PyBullet experiment", "", f"Table 1 of `{pybullet_report}` (one world, {results.setup['source']['steps']['budget']:,d} steps per task, "
                     "100 stored scenes):", ""] + block + [""]
    path = os.path.join(folder, "report.md")
    with open(path, "w") as file:
        file.write("\n".join(text))
    with open(os.path.join(folder, "results.json"), "w") as file:
        json.dump(numbers, file, indent=1)
    return path


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--pybullet-report", default=None, help="report.md of the PyBullet experiment, whose Table 1 is quoted")
    args = parser.parse_args(argv)
    results = Results(os.path.abspath(args.out))
    print(f"{len(results.runs)} finished runs; methods: {', '.join(results.methods)}")
    print("Written:", write_report(results, args.pybullet_report))


if __name__ == "__main__":
    main()
