"""
Report of experiment 3 (myGym/gpu/prag_family.py): tables and figures from the records of the runs.

    python -m myGym.gpu.prag_family_report --out <experiment folder> [--seeds 1 2 ...]

Writes <folder>/report/report.md, results.json and the figures. Only finished runs are read; seeds for
which a method is missing are left out for that method and the report says so. A file
<folder>/conclusions.md, when there is one, is put at the top of the report.
"""
import argparse
import json
import os
import statistics
from typing import Dict, List, Optional

from myGym.gpu.prag_family import METHODS, load_experiment, run_folder

COLORS = {"prag_library": "#257de0", "prag_scratch": "#f47230", "classical": "#00b894", "classical_curriculum": "#f2a600"}
INK, MUTED, GRID = "#1f2328", "#59636e", "#d9dee3"
M = 1e6


def load_runs(out: str, setup: dict, seeds: Optional[List[int]]) -> Dict[str, Dict[int, dict]]:
    runs = {}
    for method in setup["gpu"]["methods"]:
        runs[method] = {}
        for seed in seeds or setup["gpu"]["seeds"]:
            path = os.path.join(run_folder(out, method, seed), "state.json")
            if os.path.exists(path):
                with open(path) as file:
                    state = json.load(file)
                if state.get("status") == "done":
                    runs[method][seed] = state
    return runs


def mean_sd(values: List[float]) -> str:
    if not values:
        return "–"
    if len(values) == 1:
        return f"{values[0]:.1f}"
    return f"{statistics.mean(values):.1f} ± {statistics.stdev(values):.1f}"


def summarise(setup: dict, runs: dict) -> dict:
    """Per method: per seed the numbers of the whole family, and per task the numbers of every seed."""
    tasks, cap = setup["gpu"]["tasks"], setup["gpu"]["steps"]["cap"]
    result = {}
    for method, by_seed in runs.items():
        seeds = sorted(by_seed)
        family, per_task = {}, {chain: {"steps_to_threshold": [], "steps": [], "end_success": [], "end_success_mean_actions": [],
                                         "start_success": [], "trained": [], "final_success": []} for chain in tasks}
        for seed in seeds:
            state = by_seed[seed]
            entries = {entry["chain"]: entry for entry in state["tasks"]}
            solved = [chain for chain in tasks if entries[chain]["steps_to_threshold"] is not None]
            # the curve "tasks solved against steps spent": a task counts from the step at which its threshold was first met
            events = sorted(entries[chain]["start_total_steps"] + entries[chain]["steps_to_threshold"] for chain in solved)
            family[seed] = {
                "tasks_solved": len(solved), "solved": solved,
                "steps_spent": state["total_steps"],
                "steps_to_threshold_sum": sum(entries[c]["steps_to_threshold"] if c in solved else entries[c]["steps"] for c in tasks),
                "at_cap": [c for c in tasks if c not in solved],
                "events": events,
                "mean_end_success": statistics.mean(entries[c]["end_success"]["sampled"] for c in tasks),
                "training_seconds": state["training_seconds"], "evaluation_seconds": state["evaluation_seconds"],
                "trainings": sum(1 for c in tasks if entries[c]["trained"]),
                "mean_final_success": statistics.mean(state["final_success"].values()) if state.get("final_success") else None,
                "final_tasks_at_threshold": (sum(1 for rate in state["final_success"].values() if rate >= setup["gpu"]["threshold"])
                                             if state.get("final_success") else None),
            }
            for chain in tasks:
                entry, row = entries[chain], per_task[chain]
                row["steps_to_threshold"].append(entry["steps_to_threshold"])
                row["steps"].append(entry["steps"])
                row["end_success"].append(entry["end_success"]["sampled"])
                row["end_success_mean_actions"].append(entry["end_success"]["mean"])
                row["start_success"].append(entry["start_success"])
                row["trained"].append(entry["trained"])
                if state.get("final_success") and chain in state["final_success"]:
                    row["final_success"].append(state["final_success"][chain])
        result[method] = {"seeds": seeds, "family": family, "tasks": per_task}
    result["_cap"] = cap
    return result


# ---- figures -------------------------------------------------------------------------------------------
def style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def figure_tasks_solved(setup: dict, summary: dict, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    tasks = setup["gpu"]["tasks"]
    methods = [m for m in setup["gpu"]["methods"] if summary[m]["seeds"]]
    longest = max(max(f["steps_spent"] for f in summary[m]["family"].values()) for m in methods) / M
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1.0, 1.55]}, dpi=170)
    for ax, limit, title in ((left, min(longest, 90.0), "The first steps"), (right, longest, "The whole run")):
        grid = np.linspace(0.0, limit, 800)
        for method in methods:
            curves = []
            for seed, family in summary[method]["family"].items():
                events = np.array(family["events"], dtype=float) / M
                curve = np.searchsorted(events, grid, side="right").astype(float)
                curves.append(curve)                                        # a finished run keeps its tasks
                over = grid > family["steps_spent"] / M
                ax.step(grid, np.where(over, np.nan, curve), where="post", color=COLORS[method], linewidth=0.7, alpha=0.28)
            last = max(family["steps_spent"] for family in summary[method]["family"].values()) / M
            mean = np.where(grid <= last, np.mean(np.array(curves), axis=0), np.nan)
            ax.plot(grid, mean, color=COLORS[method], linewidth=2.0, label=METHODS[method]["short"])
        style(ax)
        ax.set_xlim(0, limit)
        ax.set_ylim(0, len(tasks) + 0.6)
        ax.set_yticks(range(0, len(tasks) + 1, 4))
        ax.set_xlabel("Training steps spent on the family (million)", color=MUTED, fontsize=9)
        ax.set_title(title, loc="left", fontsize=10, color=INK)
    left.set_ylabel(f"Tasks of the family at {setup['gpu']['threshold']:.0f} % success", color=MUTED, fontsize=9)
    handles, labels = right.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, loc="upper right", bbox_to_anchor=(0.99, 0.985), ncol=len(labels),
               labelcolor=INK, columnspacing=1.6, handlelength=1.6)
    fig.suptitle(f"Tasks learned of the {len(tasks)} generated, against the steps spent", x=0.012, ha="left", fontsize=12, color=INK)
    fig.text(0.012, 0.012, "Thick line: mean over the seeds, up to the end of the longest run; a run that is over keeps its tasks. Thin lines: single seeds, "
             "up to the end of each run.\nA task counts from the evaluation at which it first met the threshold.", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(path)
    plt.close(fig)


def figure_success_map(setup: dict, summary: dict, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap
    tasks = setup["gpu"]["tasks"]
    columns = []
    for method in setup["gpu"]["methods"]:
        if not summary[method]["seeds"]:
            continue
        rows = summary[method]["tasks"]
        kept = METHODS[method]["kind"] in ("library", "single_kept")
        if METHODS[method]["kind"] == "library":
            columns.append((METHODS[method]["short"] + "\nat the end of the run", [statistics.mean(rows[c]["final_success"]) for c in tasks]))
        else:
            columns.append((METHODS[method]["short"] + ("\nright after the task" if kept else "\nafter its training"),
                            [statistics.mean(rows[c]["end_success"]) for c in tasks]))
            if kept:
                columns.append((METHODS[method]["short"] + "\nat the end of the run", [statistics.mean(rows[c]["final_success"]) for c in tasks]))
    values = np.array([column for _, column in columns]).T
    cmap = LinearSegmentedColormap.from_list("blue", ["#f3f7fd", "#9cc3f2", "#257de0", "#0d3f7a"])
    fig, ax = plt.subplots(figsize=(1.9 + 1.75 * len(columns), 0.36 * len(tasks) + 1.9), dpi=170)
    ax.imshow(values, cmap=cmap, vmin=0, vmax=100, aspect="auto")
    for r in range(values.shape[0]):
        for c in range(values.shape[1]):
            ax.text(c, r, f"{values[r, c]:.0f}", ha="center", va="center", fontsize=9, color="white" if values[r, c] >= 55 else INK)
    ax.set_xticks(range(len(columns)))
    ax.set_xticklabels([name for name, _ in columns], fontsize=8.5, color=INK)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(tasks)))
    ax.set_yticklabels(tasks, fontsize=9, color=INK, family="monospace")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(columns)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(tasks)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    fig.suptitle("Success on every generated task (%, mean over the seeds)", x=0.012, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path)
    plt.close(fig)


def figure_untrained(setup: dict, summary: dict, path: str) -> Optional[str]:
    """The library on the tasks made of known ProtoActions, before any training on them."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    library = summary.get("prag_library")
    if not library or not library["seeds"]:
        return None
    tasks = [c for c in setup["gpu"]["tasks"] if not any(entry["new"] for entry in library["_entries"][c])]
    if not tasks:
        return None
    fig, ax = plt.subplots(figsize=(8.2, 0.42 * len(tasks) + 1.7), dpi=170)
    for row, chain in enumerate(tasks):
        rates = library["tasks"][chain]["start_success"]
        ax.barh(row, statistics.mean(rates), height=0.56, color=COLORS["prag_library"], zorder=2)
        ax.scatter(rates, [row] * len(rates), s=16, color="white", edgecolor=INK, linewidth=0.7, zorder=3)
        ax.text(101.5, row, f"{statistics.mean(rates):.1f}", va="center", fontsize=9, color=INK)
    threshold = setup["gpu"]["threshold"]
    ax.axvline(threshold, color=MUTED, linewidth=0.9, linestyle=(0, (4, 3)), zorder=1)
    ax.text(threshold - 1, -0.95, f"{threshold:.0f} %", ha="right", va="center", fontsize=8.5, color=MUTED)
    ax.set_yticks(range(len(tasks)))
    ax.set_yticklabels(tasks, fontsize=9, color=INK, family="monospace")
    ax.invert_yaxis()
    ax.set_xlim(0, 108)
    ax.set_xticks([0, 25, 50, 75, 100])
    style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_xlabel("Success before any training on the task (%)", color=MUTED, fontsize=9)
    fig.suptitle("The library on generated tasks it was never trained on", x=0.012, ha="left", fontsize=12, color=INK)
    fig.text(0.012, 0.012, "Bar: mean over the seeds. Dots: single seeds. 1,024 episodes per seed on the stored scenes of the task.", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(path)
    plt.close(fig)
    return path


# ---- text ----------------------------------------------------------------------------------------------
def steps_cell(values: List[Optional[int]], cap: int) -> str:
    """Steps to the threshold over the seeds: the mean in millions, with ">=" when a seed ended at the cap (counted with the cap)."""
    if not values:
        return "–"
    reached = [v for v in values if v is not None]
    if not reached:
        return f"never (0/{len(values)})"
    mean = statistics.mean(v if v is not None else cap for v in values) / M
    mark = "" if len(reached) == len(values) else "≥ "
    return f"{mark}{mean:.1f} M ({len(reached)}/{len(values)})"


def paired(a: Dict[int, float], b: Dict[int, float]) -> str:
    seeds = sorted(set(a) & set(b))
    if len(seeds) < 2:
        return ""
    wins = sum(1 for s in seeds if a[s] < b[s])
    text = f"lower in {wins} of {len(seeds)} seeds"
    try:
        from scipy.stats import wilcoxon
        if any(a[s] != b[s] for s in seeds):
            text += f", Wilcoxon signed-rank p = {wilcoxon([a[s] for s in seeds], [b[s] for s in seeds]).pvalue:.3f}"
    except Exception:
        pass
    return text


def write_report(out: str, setup: dict, runs: dict, summary: dict, figures: dict) -> str:
    gpu, generator = setup["gpu"], setup["generator"]
    tasks, cap, threshold = gpu["tasks"], gpu["steps"]["cap"], gpu["threshold"]
    methods = [m for m in gpu["methods"] if summary[m]["seeds"]]
    lines = [f"# Experiment 3: the task family of the PRAG generator ({setup['name']})", ""]
    conclusions = os.path.join(out, "conclusions.md")
    if os.path.exists(conclusions):
        with open(conclusions) as file:
            lines += [file.read().strip(), ""]
    lines += ["## What was run", "",
              f"- Generator setup `{generator['setup_file']}`: robot {generator['robot']}, objects {', '.join(generator['objects'])}, "
              f"ProtoActions {', '.join(generator['protoactions'])}, predicates {', '.join(generator['predicates'])}.",
              f"- Family: {len(tasks)} tasks, `{' '.join(sorted(tasks, key=lambda c: (len(c), c)))}`. Every task is one order of ProtoActions; "
              f"the three objects of the GPU scene "
              f"({', '.join(setup['scene']['objects'])}) are drawn at random in every episode.",
              f"- Methods: " + "; ".join(f"**{METHODS[m]['short']}** ({METHODS[m]['label']})" for m in gpu["methods"]) + ".",
              f"- Seeds in this report: " + "; ".join(f"{METHODS[m]['short']}: {summary[m]['seeds']}" for m in gpu["methods"]) + ".",
              f"- A task's training ends at {threshold:.0f} % success in two evaluations in a row ({gpu['evaluation_worlds']:,d} episodes each, "
              f"sampled actions, stored scenes) or at the cap of {cap / M:.1f} M steps. Evaluations after "
              f"{', '.join(f'{g / M:.1f}' for g in gpu['steps']['grid'])} M steps of a task. {gpu['worlds']:,d} worlds, rollouts of {gpu['rollout']} steps."]
    if gpu.get("evaluate_within") is not None:
        lines.append(f"- To save time an evaluation is run only when the episodes that ended during training were solved in at least "
                     f"{threshold - gpu['evaluate_within']:.0f} % of the cases; below that the share of training stands in its place and cannot end a task.")
    order = {"tree": "the family's tree: a task comes after the task it extends by one ProtoAction, the branch with the most tasks first",
             "length": "by length, then by letters"}.get(gpu.get("order", "length"))
    lines += [f"- Order of the tasks ({order}): `{' '.join(tasks)}`. It matters for the library and for the network that is kept; the two methods "
              "with new networks per task learn every task on its own.", ""]
    if setup.get("changes"):
        lines += ["### Changes and notes", ""] + [f"- {note}" for note in setup["changes"]] + [""]
    lines += ["## The generator", "",
              "| Length | Sequences sampled | Orders of ProtoActions | Go in circles | Kept | Tasks with other objects |", "|---:|---:|---:|---:|---|---:|"]
    for length, entry in generator["lengths"].items():
        lines.append(f"| {length} | {entry['sampled']} | {entry['orders_sampled']} | {entry['in_circles']} | "
                     f"{' '.join(entry['kept']) or 'none'} | {sum(entry['kept'].values())} |")
    total_orders = sum(entry["orders_sampled"] for entry in generator["lengths"].values())
    lines += ["", f"Of {total_orders} different orders of ProtoActions the generator sampled, {len(generator['chains'])} do not go in circles. "
              f"With the three kinds of objects of the generator they are {sum(sum(e['kept'].values()) for e in generator['lengths'].values())} tasks. "
              + (f"Not runnable on the GPU and left out: {', '.join(generator['not_runnable'])}." if generator["not_runnable"]
                 else "All of them run on the GPU."), ""]
    path = os.path.join(out, "oraculum.json")
    if os.path.exists(path):
        with open(path) as file:
            oraculum = json.load(file)["results"]
        lines += ["### Can every task be solved as it is set up?", "",
                  "A hand-written controller (pose steps straight to the object, the target or the start) on the stored scenes of every task, "
                  "1,024 episodes. It fails mostly at the first approach, where a straight line is not enough in some scenes.", "",
                  "| Task | Targets of its parts | Solved | Solved where the approach passed |", "|---|---|---:|---:|"]
        for entry in oraculum:
            lines.append(f"| `{entry['chain']}` | {', '.join(gpu['targets'][entry['chain']])} | {entry['success_rate']:.1f} % | "
                         f"{entry['success_rate_after_first_approach']:.1f} % |")
        lines.append("")
    # ---- the family as a whole
    lines += ["## The family as a whole", "",
              "| Method | Seeds | Trainings | Tasks at the threshold (of " + str(len(tasks)) + ") | Steps spent | Steps until the threshold, summed | "
              "Success after training, mean of the tasks | Training time |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for method in methods:
        family = summary[method]["family"]
        solved = [f["tasks_solved"] for f in family.values()]
        capped = any(f["at_cap"] for f in family.values())
        lines.append(
            f"| {METHODS[method]['short']} | {len(family)} | {statistics.mean(f['trainings'] for f in family.values()):.1f} | "
            f"{statistics.mean(solved):.1f} ({min(solved)}–{max(solved)}) | {mean_sd([f['steps_spent'] / M for f in family.values()])} M | "
            f"{'≥ ' if capped else ''}{mean_sd([f['steps_to_threshold_sum'] / M for f in family.values()])} M | "
            f"{mean_sd([f['mean_end_success'] for f in family.values()])} % | {mean_sd([f['training_seconds'] / 60 for f in family.values()])} min |")
    lines += ["", "\"Steps until the threshold, summed\": for every task the steps of its training until the first evaluation at the threshold; a task "
              "that ended at the cap counts with the cap (then \"≥\"). \"Trainings\": tasks in which a network was trained.", ""]
    if "prag_library" in methods:
        library = {seed: f["steps_spent"] for seed, f in summary["prag_library"]["family"].items()}
        for method in methods:
            if method == "prag_library":
                continue
            other = {seed: f["steps_spent"] for seed, f in summary[method]["family"].items()}
            seeds = sorted(set(library) & set(other))
            if seeds:
                ratio = statistics.mean(other[s] for s in seeds) / statistics.mean(library[s] for s in seeds)
                lines.append(f"- Steps spent, {METHODS[method]['short']} against the library: {ratio:.1f} times as many (the library: {paired(library, other)}).")
        lines.append("")
    if "tasks_solved" in figures:
        lines += [f"![Tasks solved against steps]({figures['tasks_solved']})", ""]
    # ---- task by task
    lines += ["## Task by task", "", "Steps until the threshold (mean over the seeds; in brackets the seeds that reached it) and success after the "
              "task's training (%, mean ± standard deviation over the seeds, 4,096 episodes per seed, sampled actions).", "",
              "| Task | " + " | ".join(f"{METHODS[m]['short']}: steps | success" for m in methods) + " |",
              "|---|" + "---:|---:|" * len(methods)]
    for chain in tasks:
        cells = []
        for method in methods:
            row = summary[method]["tasks"][chain]
            cells.append(f"{steps_cell(row['steps_to_threshold'], cap)} | {mean_sd(row['end_success'])}")
        lines.append(f"| `{chain}` | " + " | ".join(cells) + " |")
    lines.append("")
    if "success_map" in figures:
        lines += [f"![Success on every task]({figures['success_map']})", ""]
    # ---- the library
    if "prag_library" in methods:
        library = summary["prag_library"]
        lines += ["## The library", "", "| Task | Network trained (seeds) | Success before training | Steps trained | Success after | "
                  "Success of the library at the end of the run |", "|---|---|---:|---:|---:|---:|"]
        for chain in tasks:
            row = library["tasks"][chain]
            names = {}
            for trained in row["trained"]:
                key = ", ".join(trained) or "none"
                names[key] = names.get(key, 0) + 1
            lines.append(f"| `{chain}` | {'; '.join(f'{name} ({count})' for name, count in names.items())} | {mean_sd(row['start_success'])} | "
                         f"{mean_sd([s / M for s in row['steps']])} M | {mean_sd(row['end_success'])} | {mean_sd(row['final_success'])} |")
        family = library["family"]
        lines += ["", f"At the end of the run the library is at the threshold on "
                  f"{statistics.mean(f['final_tasks_at_threshold'] for f in family.values()):.1f} of {len(tasks)} tasks "
                  f"(mean over the seeds; mean success {mean_sd([f['mean_final_success'] for f in family.values()])} %).", ""]
        if "untrained" in figures:
            lines += [f"![The library on tasks it was never trained on]({figures['untrained']})", ""]
    if "classical_curriculum" in methods:
        kept = summary["classical_curriculum"]
        family = kept["family"]
        lines += ["## One network kept from task to task", "",
                  f"Right after the training of a task the kept network has {mean_sd([f['mean_end_success'] for f in family.values()])} % on it "
                  f"(mean of the tasks). At the end of the run, on all tasks again, it has "
                  f"{mean_sd([f['mean_final_success'] for f in family.values()])} % and is at the threshold on "
                  f"{statistics.mean(f['final_tasks_at_threshold'] for f in family.values()):.1f} of {len(tasks)} tasks.", ""]
    lines += ["## What is written by hand", "",
              "| | PRAG | Classical |", "|---|---|---|",
              f"| The tasks | {len(generator['setup_text'].strip().splitlines())} lines of setup (`{generator['setup_file']}`); the generator gives the "
              f"{len(tasks)} tasks | every task is named by hand |",
              "| The rewards | none: one protoreward per ProtoAction, the same for every task (`envs/protorewards.json`) | a potential per part of "
              "the task with six weights (`StagedHandcrafted`), put together for every task |",
              "| Where a part ends | the predicates of the generator, tested after every ProtoAction | the same tests, used as milestones of the "
              "reward and as the code of the part in the observation |",
              "", "The hand-written reward used here is a strong one: it is cut at the same tests as the generated tasks and pays for every part "
              "that is passed. A reward written without that structure would do worse, not better.", ""]
    lines += ["## Expectations written before the runs", ""] + [f"{k}. {text}" for k, text in enumerate(setup["preregistration"]["expectations"], 1)] + [""]
    lines += ["## Limits", "",
              f"- One robot, one simulator, {max(len(summary[m]['seeds']) for m in methods)} seeds. Nothing was run on a real robot or in PyBullet here.",
              f"- A task counts as not learned when it is below {threshold:.0f} % at the cap of {cap / M:.1f} M steps. More steps might have learned it; "
              "the earlier experiment saw MultiPPO from scratch reach 90 % on five ProtoActions after 16 to 53 M steps.",
              "- The generator's objects and the objects of the GPU scene are not the same three; a task here is an order of ProtoActions, not an "
              "order with named objects.",
              "- The single network that is kept is trained on one task after another. One network trained on all tasks at once was not run.",
              "- The settings of PPO are the same for all methods and were not tuned for any of them here.", ""]
    path = os.path.join(out, "report", "report.md")
    with open(path, "w") as file:
        file.write("\n".join(lines))
    return path


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    args = parser.parse_args(argv)
    out = os.path.abspath(args.out)
    setup = load_experiment(out)
    runs = load_runs(out, setup, args.seeds)
    if not any(runs.values()):
        raise SystemExit("no finished run")
    summary = summarise(setup, runs)
    os.makedirs(os.path.join(out, "report"), exist_ok=True)
    if runs.get("prag_library"):
        summary["prag_library"]["_entries"] = {chain: [next(e for e in state["tasks"] if e["chain"] == chain) for state in runs["prag_library"].values()]
                                               for chain in setup["gpu"]["tasks"]}
    figures = {}
    figure_tasks_solved(setup, summary, os.path.join(out, "report", "tasks_solved.png"))
    figures["tasks_solved"] = "tasks_solved.png"
    figure_success_map(setup, summary, os.path.join(out, "report", "success_map.png"))
    figures["success_map"] = "success_map.png"
    if figure_untrained(setup, summary, os.path.join(out, "report", "library_untrained.png")):
        figures["untrained"] = "library_untrained.png"
    if "prag_library" in summary:
        summary["prag_library"].pop("_entries", None)
    with open(os.path.join(out, "report", "results.json"), "w") as file:
        json.dump({"setup": setup["name"], "tasks": setup["gpu"]["tasks"], "cap": setup["gpu"]["steps"]["cap"],
                   "methods": {m: summary[m] for m in setup["gpu"]["methods"]}}, file, indent=1)
    print(write_report(out, setup, runs, summary, figures))


if __name__ == "__main__":
    main()
