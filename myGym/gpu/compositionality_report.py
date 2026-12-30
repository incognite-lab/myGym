"""
Report of the compositionality experiment (myGym/gpu/compositionality.py): tables and figures.

    python -m myGym.gpu.compositionality_report --out <experiment folder>

Writes <folder>/report/report.md and the figures beside it. Text in <folder>/report_notes.md (findings,
written by hand after the runs) is put at the top of the report. With several seeds the numbers are
means ± standard deviations over the seeds that have the stage.
"""
import argparse
import json
import os
import time

import numpy as np

from myGym.gpu.compositionality import METHODS, load_experiment, read_records, run_folder
from myGym.gpu.envs.chain_reward import LETTERS

#: categorical slots of the palette in fixed order, by method; line style and marker as second encoding
STYLE = {
    "protoaction_multippo": dict(color="#257de0", linewidth=3.0, linestyle="-", marker="o", zorder=5),
    "multippo": dict(color="#f47230", linewidth=1.8, linestyle="-", marker="s", zorder=4),
    "ppo": dict(color="#00b894", linewidth=2.0, linestyle=(0, (5, 2)), marker="^", zorder=3),
}
TEXT, QUIET, GRID = "#191919", "#666666", "#e6e6e6"
ORDER = ("ppo", "multippo", "protoaction_multippo")


def millions(steps: float, digits: int = 1) -> str:
    return f"{steps / 1e6:.{digits}f} M"


def mean_sd(values, digits: int = 1) -> str:
    values = [value for value in values if value is not None]
    if not values:
        return "–"
    if len(values) == 1:
        return f"{values[0]:.{digits}f}"
    return f"{np.mean(values):.{digits}f} ± {np.std(values, ddof=1):.{digits}f}"


def table(header: list, rows: list) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


class Results:
    def __init__(self, out: str, seeds: list = None, folder: str = "report"):
        """:param seeds: only these seeds (default: all of the setup); :param folder: where the report goes, inside `out`"""
        self.out, self.folder = out, folder
        self.setup = load_experiment(out)
        gpu = self.gpu = self.setup["gpu"]
        if seeds:
            gpu["seeds"] = [seed for seed in gpu["seeds"] if seed in seeds]
        self.stages, self.steps, self.threshold = list(gpu["stages"]), gpu["steps"], gpu["threshold"]
        self.methods = [method for method in ORDER if method in gpu["methods"]]
        self.runs = {}
        for method in self.methods:
            for seed in gpu["seeds"]:
                folder = run_folder(out, method, seed)
                path = os.path.join(folder, "state.json")
                if not os.path.exists(path):
                    continue
                with open(path) as file:
                    state = json.load(file)
                records = read_records(os.path.join(folder, "evaluations.jsonl"))
                self.runs[(method, seed)] = {"state": state, "records": records, "folder": folder}

    def seeds(self, method: str, index: int = None) -> list:
        return [seed for (m, seed), run in self.runs.items() if m == method and (index is None or len(run["state"]["stages"]) > index)]

    def entry(self, method: str, seed: int, index: int) -> dict:
        return self.runs[(method, seed)]["state"]["stages"][index]

    def entries(self, method: str, index: int) -> list:
        return [self.entry(method, seed, index) for seed in self.seeds(method, index)]

    def checks(self, method: str, seed: int, index: int) -> list:
        return [r for r in self.runs[(method, seed)]["records"] if r.get("kind") == "check" and r.get("stage_index") == index]

    def reach(self, method: str, seed: int, index: int):
        """
        Steps of the stage after which the method was at the threshold: (steps, True) for the first of the
        evaluations in a row that the rule asks for; (steps, False) when only the last evaluation of the stage
        was at the threshold (the stage ended before a second one); (None, False) when it was not.
        """
        entry = self.entry(method, seed, index)
        if entry["steps_to_threshold"] is not None:
            return entry["steps_to_threshold"], True
        checks = self.checks(method, seed, index)
        if checks and checks[-1]["success_rate"] >= self.threshold:
            return checks[-1]["stage_steps"], False
        return None, False

    def last_stage(self) -> int:
        """Number of stages every method has finished in at least one seed."""
        return min((max((len(run["state"]["stages"]) for (m, _), run in self.runs.items() if m == method), default=0) for method in self.methods), default=0)


# ---- figures -----------------------------------------------------------------------------------------
def style_axis(ax, title: str, xlabel: str, percent: bool = True) -> None:
    ax.set_title(title, fontsize=10.5, color=TEXT, loc="left")
    ax.set_xlabel(xlabel, fontsize=9, color=QUIET)
    if percent:
        ax.set_ylim(-3, 103)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.tick_params(colors=QUIET, labelsize=9, length=0)


def legend(fig, results: Results, handles: dict, y: float = 1.0) -> None:
    methods = [method for method in results.methods if method in handles]
    fig.legend([handles[m] for m in methods], [METHODS[m]["label"] for m in methods], loc="upper center", ncol=len(methods),
               frameon=False, fontsize=10, labelcolor=TEXT, handlelength=3.4, bbox_to_anchor=(0.5, y))


def seed_count(results: Results) -> int:
    """Seeds in which every method has finished the last stage that is shown."""
    shown = results.last_stage()
    return min((len(results.seeds(method, shown - 1)) for method in results.methods), default=0) if shown else 0


def seeds_text(results: Results, spread: str = "") -> str:
    count = seed_count(results)
    return "One seed" if count <= 1 else f"Mean of {count} seeds{spread}"


def middle_of(values: list) -> float:
    """Median; a value that is missing (None) counts as larger than any other."""
    ordered = sorted(float("inf") if value is None else float(value) for value in values)
    half = len(ordered) // 2
    return ordered[half] if len(ordered) % 2 else (ordered[half - 1] + ordered[half]) / 2


def steps_of_seeds(results: Results, method: str, index: int) -> list:
    """Per seed: (steps to the threshold or None, confirmed by a second evaluation, steps of the whole stage)."""
    return [results.reach(method, seed, index) + (results.entry(method, seed, index)["steps"],) for seed in results.seeds(method, index)]


def longest_stage(results: Results, shown: int) -> int:
    """Index of the longest chain among the stages shown (the first of them, if several are as long)."""
    return max(range(shown), key=lambda index: (len(results.stages[index]), -index))


def added_stages(results: Results, shown: int) -> list:
    """Indices of the stages that were added to the experiment after its first stages were run and reported."""
    added = results.gpu.get("added_stages", [])
    return [index for index in range(shown) if results.stages[index] in added]


def holm(pvalues: list) -> list:
    """Holm's step-down correction."""
    order = np.argsort(pvalues)
    corrected, highest = [0.0] * len(pvalues), 0.0
    for rank, k in enumerate(order):
        highest = max(highest, min(1.0, (len(pvalues) - rank) * pvalues[k]))
        corrected[k] = highest
    return corrected


def figure_learning_curves(results: Results, path: str) -> bool:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    shown = results.last_stage()
    if not shown:
        return False
    columns = 3 if shown == 9 else (4 if shown > 3 else shown)
    rows = int(np.ceil(shown / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(4.4 * columns, 3.5 * rows + 0.9), sharey=True, squeeze=False)
    fig.patch.set_facecolor("white")
    handles = {}
    for index in range(rows * columns):
        ax = axes[index // columns][index % columns]
        if index >= shown:
            ax.axis("off")
            continue
        chain = results.stages[index]
        longest = 0
        for method in results.methods:
            curves = []
            for seed in results.seeds(method, index):
                checks = results.checks(method, seed, index)
                curves.append([record["success_rate"] for record in checks])
            if not curves:
                continue
            length = min(len(curve) for curve in curves)
            data = np.array([curve[:length] for curve in curves])
            x = np.arange(length) * results.steps["check"] / 1e6
            longest = max(longest, x[-1])
            style = {k: v for k, v in STYLE[method].items() if k != "marker"}
            mean = data.mean(axis=0)
            if len(curves) > 1:
                for curve in curves:
                    ax.plot(np.arange(len(curve)) * results.steps["check"] / 1e6, curve, color=style["color"], linewidth=0.8, alpha=0.4, zorder=1)
                    longest = max(longest, (len(curve) - 1) * results.steps["check"] / 1e6)
            handles[method], = ax.plot(x, mean, solid_capstyle="round", dash_capstyle="round", marker=STYLE[method]["marker"],
                                       markersize=4.5 if length <= 14 else 0, markeredgecolor="white", markeredgewidth=0.8, **style)
        ax.axhline(results.threshold, color="#999999", linewidth=1, linestyle=(0, (2, 3)), zorder=0)
        ended = {entry["ended_by"] for method in results.methods for entry in results.entries(method, index)}
        style_axis(ax, f"({index + 1}) {chain}" + (" – cap" if ended == {"cap"} else ""), "Steps of the stage (millions)")
        ax.set_xlim(-0.03 * max(longest, 1e-9), 1.03 * max(longest, 1e-9))
        if index % columns == 0:
            ax.set_ylabel("Successful episodes (%)", fontsize=9, color=QUIET)
    legend(fig, results, handles)
    scenes = results.gpu["evaluation_worlds"]
    several = seed_count(results) > 1
    fig.text(0.5, 0.004, f"{seeds_text(results, ' (thick line, as far as the shortest seed goes; thin lines: single seeds)')}; {scenes:,d} stored scenes per point, "
             f"sampled actions. Dotted line: {results.threshold:.0f} %.{chr(10) if several else ' '}"
             "A stage ends for all methods when the second one has two evaluations in a row at the line"
             f" (or at {millions(results.steps['cap'])} steps).\nMultiPPO ProtoAction starts every stage with its library and trains only the ProtoAction "
             "that is new; the other two methods start every stage with new networks.",
             ha="center", va="bottom", fontsize=8.5, color=QUIET, linespacing=1.4)
    extra = 0.025 if several else 0.0
    fig.tight_layout(rect=(0, (0.075 if rows > 1 else 0.13) + extra, 1, 0.95 if rows > 1 else 0.9))
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)
    return True


def figure_by_length(results: Results, path: str) -> bool:
    """Success at the end of a stage and steps to the threshold, against the stage."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    shown = results.last_stage()
    if not shown:
        return False
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 4.6))
    fig.patch.set_facecolor("white")
    x = np.arange(shown)
    handles = {}
    check = results.steps["check"]
    highest, totals = 0.0, {}
    for method in results.methods:
        style = dict(STYLE[method], markersize=7, markeredgecolor="white", markeredgewidth=1.2, solid_capstyle="round", dash_capstyle="round")
        ends = [[entry["end_success"]["sampled"] for entry in results.entries(method, index)] for index in range(shown)]
        success = [np.mean(values) for values in ends]
        handles[method], = axes[0].plot(x, success, **style)
        if seed_count(results) > 1:
            offset = 0.06 * (results.methods.index(method) - (len(results.methods) - 1) / 2)
            axes[0].errorbar(x + offset, success, yerr=[np.std(values, ddof=1) if len(values) > 1 else 0.0 for values in ends], fmt="none",
                             ecolor=style["color"], elinewidth=1.2, capsize=2.5, zorder=style["zorder"])
        # steps to the threshold; a stage the method did not reach counts with its whole length and gets a hollow marker
        # with several seeds: the median over the seeds, bars from the lowest to the highest seed
        per_seed, missed = [], []
        for index in range(shown):
            found = steps_of_seeds(results, method, index)
            per_seed.append([(length if value is None else value) / 1e6 for value, _, length in found])
            missed.append(any(value is None for value, _, _ in found))
        steps = [float(np.median(values)) for values in per_seed]
        highest = max(highest, max(max(values) for values in per_seed))
        axes[1].plot(x, steps, **style)
        if seed_count(results) > 1:
            offset = 0.06 * (results.methods.index(method) - (len(results.methods) - 1) / 2)
            axes[1].errorbar(x + offset, steps, yerr=[[m - min(v) for m, v in zip(steps, per_seed)], [max(v) - m for m, v in zip(steps, per_seed)]],
                             fmt="none", ecolor=style["color"], elinewidth=1.2, capsize=2.5, zorder=style["zorder"])
        hollow = [i for i in range(shown) if missed[i]]
        axes[1].plot(x[hollow], np.array(steps)[hollow], linestyle="none", marker=style["marker"], markersize=7, markerfacecolor="white",
                     markeredgecolor=style["color"], markeredgewidth=1.6, zorder=style["zorder"] + 1)
        count = min(len(values) for values in per_seed)
        summed = np.median(np.cumsum(np.array([values[:count] for values in per_seed]), axis=0), axis=1)
        axes[2].plot(x, summed, **style)
        axes[2].plot(x[hollow], summed[hollow], linestyle="none", marker=style["marker"], markersize=7, markerfacecolor="white",
                     markeredgecolor=style["color"], markeredgewidth=1.6, zorder=style["zorder"] + 1)
        totals[method] = float(summed[-1])
    # the sums at the right end, moved apart where they would overlap
    gap, placed = 0.055 * max(totals.values(), default=1.0), []
    for method, value in sorted(totals.items(), key=lambda item: item[1]):
        at = value if not placed or value - placed[-1] >= gap else placed[-1] + gap
        placed.append(at)
        axes[2].annotate(f"{value:.0f} M", (x[-1], at), xytext=(9, 0), textcoords="offset points", fontsize=9, color=TEXT, va="center")
    axes[0].axhline(results.threshold, color="#999999", linewidth=1, linestyle=(0, (2, 3)), zorder=0)
    added = added_stages(results, shown)
    if added:
        for ax in axes:
            ax.axvline(added[0] - 0.5, color="#bbbbbb", linewidth=1, linestyle=(0, (4, 3)), zorder=0)
    labels = [f"{chain}\n{len(chain)}" if len(chain) < 6 else f"{chain[:4]}\n{chain[4:]}" for chain in results.stages[:shown]]
    titles = ["(a) Success at the end of the stage", f"(b) Steps of the stage until {results.threshold:.0f} % success",
              f"(c) Steps until {results.threshold:.0f} %, summed over the stages so far"]
    for ax, title in zip(axes, titles):
        style_axis(ax, title, "Stage (chain trained)", percent=ax is axes[0])
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_xlim(-0.35, shown - 0.65 + (0.55 if ax is axes[2] else 0))
    axes[0].set_ylabel("Successful episodes (%)", fontsize=9, color=QUIET)
    axes[1].set_ylabel("Environment steps (millions)", fontsize=9, color=QUIET)
    axes[2].set_ylabel("Environment steps (millions)", fontsize=9, color=QUIET)
    axes[1].set_ylim(bottom=-0.03 * max(highest, 1e-9))
    axes[2].set_ylim(bottom=0)
    legend(fig, results, handles)
    several = seed_count(results) > 1
    lead = (f"{seed_count(results)} seeds. (a): mean, bars ± 1 SD; {results.gpu['worlds']:,d} scenes, sampled actions. (b), (c): median over the seeds, "
            f"bars in (b) from the lowest to the highest seed; the first of ") if several else \
           f"One seed. (a): {results.gpu['worlds']:,d} scenes, sampled actions. (b), (c): the first of "
    fig.text(0.5, 0.004, f"{lead}{results.gpu['in_a_row']} evaluations in a row at {results.threshold:.0f} % or more (evaluation every {millions(check, 2)} steps)."
             + ("\n" if several else " ") +
             f"Hollow marker: not reached before the stage ended{' in at least one seed' if several else ''}; the whole stage is counted."
             + (f" Right of the dashed line: {', '.join(results.stages[i] for i in added)}, a new chain from ProtoActions the library already has." if added else ""),
             ha="center", va="bottom", fontsize=8.5, color=QUIET, linespacing=1.4)
    fig.tight_layout(rect=(0, 0.09 if several else 0.05, 1, 0.93))
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)
    return True


def figure_steps_in_parts(results: Results, path: str) -> bool:
    """Where the steps of an episode of the longest finished stage go, part by part."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    shown = results.last_stage()
    if not shown:
        return False
    index = longest_stage(results, shown)
    chain = results.stages[index]
    fig, ax = plt.subplots(figsize=(1.6 + 1.25 * len(chain), 4.2))
    fig.patch.set_facecolor("white")
    width = 0.8 / len(results.methods)
    handles = {}
    for k, method in enumerate(results.methods):
        entries = results.entries(method, index)
        if not entries:
            continue
        steps = np.mean([entry["end_mean_steps_in_part"] for entry in entries], axis=0)
        positions = np.arange(len(chain)) - 0.4 + (k + 0.5) * width
        bars = ax.bar(positions, steps, width=width * 0.86, color=STYLE[method]["color"], edgecolor="white", linewidth=1)
        handles[method] = bars[0]
        for position, value in zip(positions, steps):
            ax.text(position, value, f"{value:.0f}", ha="center", va="bottom", fontsize=7.5, color=QUIET)
    style_axis(ax, f"Steps of an episode of {chain} in each part of the chain", "Part of the chain", percent=False)
    ax.set_xticks(np.arange(len(chain)))
    ax.set_xticklabels([f"{k + 1}. {LETTERS[letter]}" for k, letter in enumerate(chain)], fontsize=8.5)
    ax.set_ylabel("Mean steps per episode", fontsize=9, color=QUIET)
    methods = [m for m in results.methods if m in handles]
    ax.legend([handles[m] for m in methods], [METHODS[m]["label"] for m in methods], frameon=False, fontsize=9, labelcolor=TEXT, loc="upper left")
    limit = int(results.setup["composition"]["steps_per_protoaction"]) * len(chain)
    fig.text(0.5, 0.004, f"{seeds_text(results)}; networks of the end of the stage, {results.gpu['worlds']:,d} scenes, sampled actions, all episodes "
             f"(an unsolved one stays in a part until the limit of {limit:,d} steps).", ha="center", va="bottom", fontsize=8, color=QUIET)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)
    return True


# ---- text --------------------------------------------------------------------------------------------
def bold_least(cells: list, values: list) -> list:
    known = [value for value in values if value is not None]
    if not known:
        return cells
    best = min(known)
    return [f"**{cell}**" if value is not None and value == best else cell for cell, value in zip(cells, values)]


def write_report(results: Results) -> str:
    folder = os.path.join(results.out, results.folder)
    os.makedirs(folder, exist_ok=True)
    gpu, steps, stages = results.gpu, results.steps, results.stages
    shown = results.last_stage()
    labels = [METHODS[method]["label"] for method in results.methods]
    figures = {"fig_learning_curves.png": figure_learning_curves, "fig_by_chain_length.png": figure_by_length,
               "fig_steps_in_parts.png": figure_steps_in_parts}
    made = [name for name, draw in figures.items() if draw(results, os.path.join(folder, name))]
    lines = [f"# Compositionality experiment: {results.setup['name']}", "",
             f"Written {time.strftime('%Y-%m-%d %H:%M')} by `myGym/gpu/compositionality_report.py`. Plan: `~/code/train_compositionality.md`.", ""]
    notes = os.path.join(results.out, "report_notes.md" if results.folder == "report" else f"{results.folder}_notes.md")
    if os.path.exists(notes):
        with open(notes) as file:
            lines += [file.read().rstrip(), ""]
    seeds = [seed for seed in gpu["seeds"] if any((method, seed) in results.runs for method in results.methods)]
    lines += ["## Setup", "",
              f"- Stages: {' → '.join(stages)}; {shown} of {len(stages)} finished by every method.",
              f"- Methods: {', '.join(labels)}; seed{'s' if len(seeds) > 1 else ''} {', '.join(str(s) for s in seeds)}.",
              f"- {gpu['worlds']:,d} worlds per training, rollout {gpu['rollout']}; evaluation every {steps['check']:,d} steps on "
              f"{gpu['evaluation_worlds']:,d} stored scenes with sampled actions; at the end of a stage on {gpu['worlds']:,d} scenes.",
              f"- A stage ends for all methods when {gpu['methods_needed']} of them have {gpu['in_a_row']} evaluations in a row at "
              f"{gpu['threshold']:.0f} % or more, or at {steps['cap']:,d} steps.",
              f"- Episode limit: {results.setup['composition']['steps_per_protoaction']} steps per ProtoAction of the chain.",
              "- Success: every milestone of the chain passed in order (`setup.json`, \"milestones\"), apart from any reward.", ""]
    if "fig_by_chain_length.png" in made:
        lines += ["![Success and steps against the stage](fig_by_chain_length.png)", ""]

    # ---- steps to the threshold
    several = seed_count(results) > 1
    lines += [f"## Table 1. Steps of a stage until {gpu['threshold']:.0f} % success", "",
              f"First of {gpu['in_a_row']} evaluations in a row at {gpu['threshold']:.0f} % or more, in millions of environment steps of the stage. "
              + ("Median over the seeds [lowest – highest seed]; \"k of n\": seeds that reached it, when not all did. A seed that did not reach it counts as "
                 "longer than any that did, and with its whole stage (marked ≥) in the sum. †: in at least one seed at the threshold only at the last evaluation "
                 "of the stage, which ended before a second one. Bold: lowest median."
                 if several else
                 "†: at the threshold only at the last evaluation of the stage, which ended before a second one. "
                 "\"not reached\": below the threshold when the stage ended; the whole stage is counted in the sum. Bold: fewest steps of the stage."), ""]
    rows, sums, complete = [], {method: 0.0 for method in results.methods}, {method: True for method in results.methods}
    seed_sums = {method: {} for method in results.methods}          # seed: [sum, every stage reached]
    for index in range(shown):
        cells, values = [], []
        for method in results.methods:
            entries = results.entries(method, index)
            reached = [results.reach(method, seed, index) for seed in results.seeds(method, index)]
            reach = [value for value, _ in reached]
            for seed, value in zip(results.seeds(method, index), reach):
                record = seed_sums[method].setdefault(seed, [0.0, True])
                record[0] += results.entry(method, seed, index)["steps"] if value is None else value
                record[1] = record[1] and value is not None
            if several:
                got = [value for value in reach if value is not None]
                show = lambda value: "not reached" if value == float("inf") else f"{value / 1e6:.1f}"
                middle = middle_of(reach)
                if not got:
                    cells.append(f"not reached (0 of {len(reach)})")
                else:
                    low, high = min(got), (max(got) if len(got) == len(reach) else float("inf"))
                    cells.append(show(middle) + (f" [{show(low)} – {show(high)}]" if low != high else " [all seeds]")
                                 + (f"; {len(got)} of {len(reach)}" if len(got) < len(reach) else "")
                                 + ("" if all(confirmed for value, confirmed in reached if value is not None) else " †")
                                 + (" (library, no training)" if all(e.get("holds") for e in entries) else ""))
                values.append(None if middle == float("inf") else middle)
            elif entries and all(value is not None for value in reach):
                cells.append(mean_sd([value / 1e6 for value in reach], 1) + ("" if all(confirmed for _, confirmed in reached) else " †")
                             + (" (library, no training)" if all(e.get("holds") for e in entries) else ""))
                values.append(float(np.mean(reach)))
                sums[method] += float(np.mean(reach))
            else:
                cells.append("not reached")
                values.append(None)
                sums[method] += float(np.mean([entry["steps"] for entry in entries])) if entries else 0.0
                complete[method] = False
        first = results.entries(results.methods[0], index)
        kinds = [entry["ended_by"] for entry in first]
        ended = ", ".join(f"{kind} ({kinds.count(kind)})" if several and len(set(kinds)) > 1 else kind for kind in sorted(set(kinds)))
        length = [entry["steps"] / 1e6 for entry in first]
        rows.append([index + 1, stages[index], len(stages[index]),
                     f"{np.median(length):.1f} [{min(length):.1f} – {max(length):.1f}]" if several else mean_sd(length, 1), ended] + bold_least(cells, values))
    if several:
        total, values = [], []
        for method in results.methods:
            ordered = sorted(seed_sums[method].values())
            mark = lambda record: ("" if record[1] else "≥ ") + f"{record[0] / 1e6:.1f}"
            half = len(ordered) // 2
            middle = ordered[half] if len(ordered) % 2 else [(ordered[half - 1][0] + ordered[half][0]) / 2, ordered[half - 1][1] and ordered[half][1]]
            total.append(f"{mark(middle)} [{mark(ordered[0])} – {mark(ordered[-1])}]")
            values.append(middle[0])
        rows.append(["", "**All stages**", "", "", ""] + bold_least(total, values))
    else:
        total = [("" if complete[method] else "more than ") + f"{sums[method] / 1e6:.1f}" for method in results.methods]
        rows.append(["", "**All stages**", "", "", ""] + bold_least(total, [sums[m] if complete[m] else None for m in results.methods]))
    lines += [table(["#", "Chain", "ProtoActions", "Length of the stage (M)", "Ended by"] + labels, rows), ""]
    if "fig_learning_curves.png" in made:
        lines += ["![Learning curves of every stage](fig_learning_curves.png)", ""]

    # ---- success at the end
    lines += ["## Table 2. Success at the end of a stage", "",
              f"Networks as they are when the stage ends, {gpu['worlds']:,d} scenes, in %: sampled actions (mean actions). All methods have spent the same steps "
              "on the stage.", ""]
    rows = []
    for index in range(shown):
        cells, values = [], []
        for method in results.methods:
            entries = results.entries(method, index)
            sampled = [entry["end_success"]["sampled"] for entry in entries]
            cells.append(f"{mean_sd(sampled)} ({mean_sd([entry['end_success']['mean'] for entry in entries])})")
            values.append(float(np.mean(sampled)) if sampled else None)
        best = max(value for value in values if value is not None)
        cells = [f"**{cell}**" if value is not None and abs(value - best) < 0.05 else cell for cell, value in zip(cells, values)]
        rows.append([index + 1, stages[index]] + cells)
    lines += [table(["#", "Chain"] + labels, rows), ""]

    # ---- the library
    method = "protoaction_multippo"
    if method in results.methods:
        lines += ["## Table 3. The library of MultiPPO ProtoAction, stage by stage", "",
                  "Before training: the chain put together from the library as it is, with the new ProtoAction's network untrained "
                  f"({gpu['evaluation_worlds']:,d} scenes). Earlier chains: every chain of the earlier stages, evaluated again when the stage ends "
                  "(lowest value and its chain).", ""]
        rows = []
        for index in range(shown):
            entries = results.entries(method, index)
            if not entries:
                continue
            entry = entries[0]
            earlier = [min(e["earlier"].items(), key=lambda item: item[1]) for e in entries if e.get("earlier")]
            lowest = min(earlier, key=lambda item: item[1]) if earlier else None
            kinds = [", ".join(e["trained"]) or "none (library kept)" for e in entries]
            trained = "; ".join(kind + (f" ({kinds.count(kind)} of {len(kinds)} seeds)" if len(set(kinds)) > 1 else "") for kind in sorted(set(kinds), key=kinds.index))
            before = [e["start_success"] for e in entries]
            rows.append([index + 1, stages[index], ", ".join(entry["new"]) or "none", trained,
                         mean_sd(before) + (f"; lowest {min(before):.1f}" if len(before) > 1 and not entry["new"] else ""),
                         mean_sd([e["end_success"]["sampled"] for e in entries]),
                         "–" if lowest is None else f"{lowest[1]:.1f} ({lowest[0]})"])
        lines += [table(["#", "Chain", "New ProtoAction", "Trained in the stage", "Before training (%)", "End of the stage (%)", "Earlier chains, lowest (%)"], rows), ""]

    # ---- what a method needs
    lines += ["## Table 4. What each method trained", "",
              "Networks trained from a random start, and rewards written by hand, over the stages that are finished"
              + (" (steps: mean of one seed)." if seed_count(results) > 1 else "."), ""]
    rows = []
    longest = longest_stage(results, shown)
    for method in results.methods:
        seed = next(iter(results.seeds(method)), None)
        if seed is None:
            continue
        entries = results.runs[(method, seed)]["state"]["stages"][:shown]
        kind = METHODS[method]["kind"]
        networks = sum(len(entry["new"]) for entry in entries)
        rewards = len(entries) if kind == "single" else 0
        trained = np.mean([sum(e["trained_steps"] for e in results.runs[(method, s)]["state"]["stages"][:shown]) for s in results.seeds(method)])
        final = results.entries(method, longest)
        rows.append([METHODS[method]["label"], networks, len(entries[longest]["networks"]), rewards, f"{trained / 1e6:.1f}",
                     mean_sd([entry["end_success"]["sampled"] for entry in final])])
    lines += [table(["Method", "Networks trained from a random start", f"Networks that solve {stages[longest]}", "Hand-written rewards",
                     "Steps trained (M)", f"{stages[longest]} at the end of its stage (%)"], rows), ""]

    # ---- where episodes stop
    lines += ["## Table 5. Where unsolved episodes stop", "",
              f"End of each stage, {gpu['worlds']:,d} scenes, sampled actions: share of the episodes that did not get past a part of the chain "
              f"(parts with 0.5 % or more{'; mean over the seeds' if seed_count(results) > 1 else ''}).", ""]
    rows = []
    for index in range(shown):
        cells = []
        for method in results.methods:
            entries = results.entries(method, index)
            if not entries:
                cells.append("–")
                continue
            counts = np.array([entry["end_episodes_by_milestones"] for entry in entries], dtype=float)
            share = (100.0 * counts / counts.sum(axis=1, keepdims=True)).mean(axis=0)
            stuck = [f"{k + 1}. {LETTERS[stages[index][k]]} {share[k]:.1f} %" for k in range(len(stages[index])) if share[k] >= 0.5]
            cells.append("; ".join(stuck) or "none")
        rows.append([index + 1, stages[index]] + cells)
    lines += [table(["#", "Chain"] + labels, rows), ""]
    if "fig_steps_in_parts.png" in made:
        lines += ["![Steps of an episode in each part of the chain](fig_steps_in_parts.png)", ""]

    # ---- time
    lines += ["## Table 6. Time", "", "Wall-clock time of the trainings, all methods at once on one RTX 5060 Ti"
              + ("; mean of one seed." if seed_count(results) > 1 else "."), ""]
    rows = []
    for method in results.methods:
        states = [results.runs[(method, seed)]["state"] for seed in results.seeds(method)]
        if not states:
            continue
        training, steps_trained = np.mean([s["training_seconds"] for s in states]), np.mean([s["trained_steps"] for s in states])
        rows.append([METHODS[method]["label"], f"{steps_trained / 1e6:.1f}", f"{training / 60:.1f}", f"{np.mean([s['evaluation_seconds'] for s in states]) / 60:.1f}",
                     f"{steps_trained / max(training, 1e-9):,.0f}"])
    lines += [table(["Method", "Steps trained (M)", "Training (min)", "Evaluation (min)", "Steps per second"], rows), ""]

    again = sorted({state.get("again_from") for state in (run["state"] for run in results.runs.values()) if state.get("again_from")})
    if again:
        lines += [f"Stage {', '.join(str(n) for n in again)} and later were trained a second time in some runs (see the notes); the evaluation time includes "
                  "the first time.", ""]

    # ---- tests over the seeds
    library, tested = "protoaction_multippo", False
    others = [method for method in results.methods if method != library]
    if library in results.methods and seed_count(results) >= 4:
        from scipy.stats import mannwhitneyu
        tests = []
        for index in range(shown):
            for other in others:
                common = [seed for seed in results.seeds(library, index) if seed in results.seeds(other, index)]
                if len(common) < 4:
                    continue
                reach = {m: [results.reach(m, seed, index)[0] for seed in common] for m in (library, other)}
                # a stage that was not reached counts as longer than any that was
                steps = {m: [float("inf") if value is None else value for value in reach[m]] for m in (library, other)}
                ranks = {m: [1e15 if value == float("inf") else value for value in steps[m]] for m in (library, other)}
                end = {m: [results.entry(m, seed, index)["end_success"]["sampled"] for seed in common] for m in (library, other)}
                first = sum(1 for a, b in zip(steps[library], steps[other]) if a < b)
                tests.append({"index": index, "other": other, "seeds": len(common), "reach": reach, "end": end, "first": first,
                              "p_steps": float(mannwhitneyu(ranks[library], ranks[other], alternative="two-sided").pvalue)
                              if len(set(ranks[library] + ranks[other])) > 1 else 1.0,
                              "p_end": float(mannwhitneyu(end[library], end[other], alternative="two-sided").pvalue)
                              if len(set(end[library] + end[other])) > 1 else 1.0})
        if tests:
            # the stages that were added after the others were run and reported are tested as a family of their own
            added = added_stages(results, shown)
            families = [[t for t in tests if t["index"] not in added], [t for t in tests if t["index"] in added]]
            for family in families:
                corrected = holm([t["p_steps"] for t in family] + [t["p_end"] for t in family])
                for k, t in enumerate(family):
                    t["holm_steps"], t["holm_end"] = corrected[k], corrected[len(family) + k]

            def middle(values):
                reached = sorted(float("inf") if v is None else v for v in values)
                value = reached[len(reached) // 2] if len(reached) % 2 else (reached[len(reached) // 2 - 1] + reached[len(reached) // 2]) / 2
                return "not reached" if value == float("inf") else f"{value / 1e6:.1f}"

            def pvalue(p):
                return "< 0.001" if p < 0.001 else f"{p:.3f}"

            tested = True
            lines += ["## Table 7. MultiPPO ProtoAction against each other method, over the seeds", "",
                      f"Per stage: median steps until {gpu['threshold']:.0f} % (seeds that reached it of all seeds), and success at the end of the stage "
                      "(mean, sampled actions). Steps as in Table 1, † included. Mann-Whitney U, two-sided; a stage that was not reached counts as longer than any that was. "
                      + (f"p after Holm's correction over the {2 * len(families[0])} tests of the stages run first, and apart from them over the "
                         f"{2 * len(families[1])} tests of {', '.join(stages[i] for i in added)}, which was added after those were reported; bold: below 0.05. "
                         if added and families[0] else f"p after Holm's correction over the {2 * len(tests)} tests of this table; bold: below 0.05. ") +
                      "\"First\": seeds in which MultiPPO ProtoAction was at the threshold in fewer steps than the other method.", ""]
            rows = []
            for t in tests:
                index, other = t["index"], t["other"]
                count = lambda values: sum(1 for v in values if v is not None)
                bold = lambda p: f"**{pvalue(p)}**" if p < 0.05 else pvalue(p)
                rows.append([index + 1, stages[index], METHODS[other]["label"],
                             f"{middle(t['reach'][library])} ({count(t['reach'][library])}/{t['seeds']})",
                             f"{middle(t['reach'][other])} ({count(t['reach'][other])}/{t['seeds']})", f"{t['first']}/{t['seeds']}", bold(t["holm_steps"]),
                             f"{np.mean(t['end'][library]):.1f}", f"{np.mean(t['end'][other]):.1f}", bold(t["holm_end"])])
            lines += [table(["#", "Chain", "Other method", "ProtoAction: steps (M)", "Other: steps (M)", "First", "p (steps)",
                             "ProtoAction: end (%)", "Other: end (%)", "p (end)"], rows), ""]

    # ---- PyBullet
    first_seed = seeds[0]
    checked = {}
    for method in results.methods:
        for index in range(shown):
            for seed in results.seeds(method, index):
                path = os.path.join(run_folder(results.out, method, seed), f"pybullet_stage{index + 1}_{stages[index]}.json")
                if os.path.exists(path):
                    with open(path) as file:
                        checked.setdefault((method, index), []).append(json.load(file))
    if checked:
        episodes = next(iter(checked.values()))[0]["episodes"]
        counts = sorted({len(found) for found in checked.values()})
        several = counts[-1] > 1
        lines += [f"## Table {8 if tested else 7}. The same networks in PyBullet", "",
                  f"Networks of the end of each stage on the first {episodes} stored scenes of the stage in PyBullet, sampled actions, "
                  "with the milestones, targets and step limit of the experiment applied on top of PyBullet's robot, magnet and physics "
                  "(`myGym/gpu/compositionality_pybullet.py`). In %: PyBullet (the same networks in the GPU simulator at the end of the stage)"
                  + (f"; mean ± SD over the seeds that are evaluated ({counts[0] if counts[0] == counts[-1] else f'{counts[0]} to {counts[-1]}'} per cell)." if several else f"; seed {first_seed}."), ""]
        rows = []
        for index in range(shown):
            cells = []
            for method in results.methods:
                found = checked.get((method, index))
                if not found:
                    cells.append("–")
                elif several:
                    cells.append(f"{mean_sd([r['success_rate'] for r in found])} ({np.mean([r['gpu_success_rate'] for r in found]):.1f})")
                else:
                    cells.append(f"{found[0]['success_rate']:.0f} ({found[0]['gpu_success_rate']:.1f})")
            rows.append([index + 1, stages[index]] + cells)
        lines += [table(["#", "Chain"] + labels, rows), ""]

    # ---- videos
    rows = []
    for method in results.methods:
        path = os.path.join(run_folder(results.out, method, first_seed), "videos", "examples.json")
        if not os.path.exists(path):
            continue
        with open(path) as file:
            listing = json.load(file)
        for chain in stages[:shown]:
            examples = listing.get(chain)
            if not examples:
                continue
            name = lambda e: "none" if e is None else f"`{next(iter(e['files'].values()))}` ({e['steps']} steps, {e['object']})"
            rows.append([chain, METHODS[method]["label"], f"{examples['solved_episodes']} of {examples['episodes']}", name(examples["solved"]), name(examples["not_solved"])])
    if rows:
        order = {chain: k for k, chain in enumerate(stages)}
        rows.sort(key=lambda row: order[row[0]])
        lines += ["## Videos", "",
                  f"One solved and one unsolved episode (when there is one) per method and stage, seed {first_seed}: the first of each kind among the stored "
                  "scenes, played in the GPU simulator with the networks of the end of the stage and drawn by PyBullet's renderer "
                  f"(`myGym/gpu/compositionality_video.py`). Files in `runs/<method>/seed_{first_seed}/videos/`.", "",
                  table(["Chain", "Method", "Solved", "Solved episode", "Unsolved episode"], rows), ""]

    # ---- expectations
    expectations = results.setup.get("preregistration", {}).get("expectations", [])
    if expectations:
        lines += ["## Expectations written before the run", ""] + [f"{k}. {text}" for k, text in enumerate(expectations, start=1)] + [""]
    scripted = os.path.join(results.out, "scripted.json")
    if os.path.exists(scripted):
        with open(scripted) as file:
            data = json.load(file)
        lines += ["## Can the chains be solved as they are set up?", "",
                  "A hand-written controller with pose steps (straight to the object, the target or the start) on the stored scenes of every stage. "
                  "It does not reach objects in the far corner of the table at the first approach; the second number leaves those scenes out.", "",
                  table(["Chain", "Solved (%)", "Solved where the first approach passed (%)", "Mean steps"],
                        [[r["chain"], f"{r['success_rate']:.1f}", f"{r['success_rate_after_first_approach']:.1f}", f"{r['mean_steps']:.0f}"] for r in data["results"]]), ""]
    path = os.path.join(folder, "report.md")
    with open(path, "w") as file:
        file.write("\n".join(lines))
    return path


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="only these seeds")
    parser.add_argument("--folder", default="report", help="folder of the report inside --out; its notes are read from <folder>_notes.md "
                                                           "(report_notes.md for the default)")
    args = parser.parse_args(argv)
    results = Results(os.path.abspath(args.out), args.seeds, args.folder)
    print(f"Report: {write_report(results)}")


if __name__ == "__main__":
    main()
