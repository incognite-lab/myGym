"""
One training run of the ProtoAction experiment.

    python -m myGym.protoaction.run --out <experiment folder> --method ppo --task AGR --seed 1
    python -m myGym.protoaction.run --out <experiment folder> --method scratch --task AGR --seed 1
    python -m myGym.protoaction.run --out <experiment folder> --method protoaction --seed 1

    ppo          classical PPO: one network for the task, hand-crafted reward, from scratch
    scratch      MultiPPO from scratch: one network per ProtoAction, protorewards, the task alone
    protoaction  MultiPPO ProtoAction: the curriculum of <experiment folder>/curriculum.json; each stage
                 is assembled from the networks already trained and only the new one starts random

The experiment folder is made by `python -m myGym.protoaction.experiment prepare`. A run stores its
networks and evaluates them on the stored scenes at fixed step counts. Started again, it goes on
from its last stored step.

The simulator keeps some memory at every episode reset (20 to 260 KB, depending on the object),
which adds up once episodes get short. Training therefore runs in slices ("restart_every" steps of
the setup). Between two slices the episode in progress is given up and a new one is started, and a
process that has grown beyond --restart-above-mb stores its state there and stops with exit code
75, to be started again. As the new episode is started either way, a run gives the same result
however often it is started again.
"""
import argparse
import fcntl
import functools
import json
import os
import pickle
import random
import sys
import time
import traceback

import numpy as np

from myGym.protoaction.common import (PROJECT_ROOT, TASKS, SetupError, chain_arguments, load_setup, make_env, primitive_names,
                                      quiet, set_chain)
from myGym.protoaction.evaluate import action_mode, evaluate
from myGym.protoaction.models import (export_for_mygym, load_network, new_model, policies_of, save_networks,
                                      use_policies)
from myGym.protoaction.scenes import load_scene_list

METHODS = {"ppo": ("ppo", "handcrafted"), "scratch": ("multippo", "protorewards"), "protoaction": ("multippo", "protorewards")}
CHAIN_ORDER = ["library", "A", "AG", "AGM", "AGR", "AGMR"]
DEFAULT_SLICE = 16384   # steps of training between two places where a run can be started again
EXIT_RESTART = 75   # the run stored its state and stopped to free memory: start it again
EXIT_LOCKED = 76    # another process is training this run


class Restart(Exception):
    """Raised after the state is stored when the process has grown too large (see memory_mb)."""


def memory_mb():
    """Memory the process holds now, in MB. The simulator does not give back all it takes at each reset."""
    try:
        with open("/proc/self/statm", "r") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2 ** 20
    except (OSError, ValueError, IndexError):
        return 0.0


def lock_run(folder):
    """
    Take the lock of a run, so that two processes never train the same run. Returns the open lock
    file (keep it for the life of the process) or None when another process holds it.
    """
    os.makedirs(folder, exist_ok=True)
    lock = open(os.path.join(folder, "run.lock"), "a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        lock.close()
        return None
    return lock


def is_locked(folder):
    """True when a process is training the run of this folder."""
    if not os.path.isfile(os.path.join(folder, "run.lock")):
        return False
    lock = lock_run(folder)
    if lock is None:
        return True
    lock.close()
    return False


def plan(setup):
    """The step counts of the setup, in whole rollouts."""
    rollout = int(setup["rollout_steps"])
    check = (int(setup["curriculum"]["check_every"]) // rollout) * rollout
    if check <= 0:
        raise ValueError('"check_every" of the curriculum must be at least one rollout.')
    checks_per_evaluation = max(1, round(setup["evaluation"]["every"] / setup["curriculum"]["check_every"]))
    every = check * checks_per_evaluation
    budget = (int(setup["budget_per_task"]) // every) * every
    if budget <= 0:
        raise ValueError('"budget_per_task" must be at least one evaluation interval.')
    shares = {chain: (int(steps) // check) * check for chain, steps in setup["curriculum"]["shares"].items()}
    # training runs in slices of this many steps, counted from the last stage check or evaluation
    piece = min(check, max(rollout, (int(setup.get("restart_every", DEFAULT_SLICE)) // rollout) * rollout))
    return {"rollout": rollout, "check": check, "every": every, "budget": budget, "shares": shares,
            "total": len(TASKS) * budget, "slice": piece}


def rng_seed(seed, chain):
    """Seed of the random generators of one training: different for each seed of the experiment and each chain."""
    return int(seed) * 100 + (CHAIN_ORDER.index(chain) if chain in CHAIN_ORDER else len(CHAIN_ORDER) + sum(map(ord, chain)))


def run_folder(out, method, task, seed):
    if task is None:                # a curriculum run: one run for all tasks
        return os.path.join(out, "runs", method, f"seed_{seed}")
    return os.path.join(out, "runs", method, task, f"seed_{seed}")


class Records:
    """Files of a run: state.json (where it is), evaluations.jsonl, episodes.jsonl, progress.log, rng.pkl."""

    def __init__(self, folder):
        self.folder = folder
        os.makedirs(folder, exist_ok=True)

    def path(self, name):
        return os.path.join(self.folder, name)

    def log(self, message):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {message}"
        with open(self.path("progress.log"), "a") as f:
            f.write(line + "\n")
        print(line, flush=True)

    def read_state(self):
        try:
            with open(self.path("state.json"), "r") as f:
                return json.load(f)
        except OSError:
            return None

    def write_state(self, state):
        state["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        state["memory_mb"] = round(memory_mb())
        temporary = self.path("state.json.tmp")
        with open(temporary, "w") as f:
            json.dump(state, f, indent=1)
        os.replace(temporary, self.path("state.json"))

    def save_rng(self):
        import torch
        temporary = self.path("rng.pkl.tmp")
        with open(temporary, "wb") as f:
            pickle.dump({"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}, f)
        os.replace(temporary, self.path("rng.pkl"))

    def load_rng(self):
        import torch
        try:
            with open(self.path("rng.pkl"), "rb") as f:
                states = pickle.load(f)
        except OSError:
            return
        random.setstate(states["python"])
        np.random.set_state(states["numpy"])
        torch.set_rng_state(states["torch"])

    def add_evaluation(self, context, summary, episodes):
        with open(self.path("evaluations.jsonl"), "a") as f:
            f.write(json.dumps(dict(context, **summary)) + "\n")
        with open(self.path("episodes.jsonl"), "a") as f:
            f.write(json.dumps(dict(context, chain=summary["chain"], episodes=episodes)) + "\n")

    def drop_after(self, total_steps, from_stage=None, names=("evaluations.jsonl", "episodes.jsonl")):
        """
        Remove records written after the last stored state (left by a run that was interrupted):
        those of later steps and, when from_stage is given, those of that stage or a later one
        written at this very step (the start of a stage that was not stored yet).
        """
        def stored(line):
            record = json.loads(line)
            if record["total_steps"] != total_steps:
                return record["total_steps"] < total_steps
            return from_stage is None or record.get("stage_index", 0) < from_stage

        for name in names:
            try:
                with open(self.path(name), "r") as f:
                    lines = f.readlines()
            except OSError:
                continue
            kept = [line for line in lines if stored(line)]
            if len(kept) != len(lines):
                with open(self.path(name), "w") as f:
                    f.writelines(kept)


def restart_if_large(records, state, limit_mb):
    """Called right after the state is stored: stop the process when it holds more memory than the limit."""
    if limit_mb and state["status"] != "done" and memory_mb() > limit_mb:
        records.log(f"The process holds {memory_mb():.0f} MB, more than {limit_mb:.0f} MB: stopping to be started again from this step")
        raise Restart()


def learn(model, steps):
    """Train for `steps` more steps (whole rollouts)."""
    with quiet():
        model.learn(total_timesteps=steps, reset_num_timesteps=False, log_interval=None)


def pause(records, state, model, chain, folder, limit_mb):
    """
    Between two slices of training, with the steps so far counted in the state. A process that
    holds more memory than the limit stores its networks (in <folder>/restart) and its state and
    stops, to be started again from here. Otherwise the episode in progress is given up and a new
    one is started, which is also the first thing a run does when it is started again.
    """
    if limit_mb and memory_mb() > limit_mb:
        stored = save_networks(model, chain, os.path.join(folder, "restart"), state["total_steps"])
        state["networks"] = dict(state["networks"] or {}, **stored)
        records.save_rng()
        records.write_state(state)
        records.log(f"{state['total_steps']:>9,d} steps: the process holds {memory_mb():.0f} MB, more than {limit_mb:.0f} MB; "
                    f"stopping to be started again from this step")
        raise Restart()
    continue_training(model)


def continue_training(model):
    """After evaluation on the training environment: start training again from a fresh episode."""
    with quiet():
        model._last_obs = model.env.reset()
    model._last_episode_starts = np.ones((model.env.num_envs,), dtype=bool)


def describe(summary):
    text = f"{summary['chain']} {summary['success_rate']:.0f} % of {summary['episodes']}"
    if not summary.get("complete", True):
        text = f"{summary['chain']} at most {summary['success_rate_at_most']:.0f} % (stopped after {summary['episodes']} scenes)"
    return text + f", {summary['primitives_finished_pct']:.0f} % of primitives finished, {summary['mean_steps']:.0f} steps"


def closing(train):
    """
    Give a training function a list to put its environment in, and close what is in it when the
    function ends, however it ends: the next environment of the process takes the freed memory over.
    """
    @functools.wraps(train)
    def wrapped(*args, **kwargs):
        opened = []
        try:
            return train(*args, opened=opened, **kwargs)
        finally:
            for env in opened:
                with quiet():
                    env.close()
    return wrapped


@closing
def train_single(setup, out, method, task, seed, restart_above_mb=None, opened=None):
    """Classical PPO or MultiPPO from scratch on one task."""
    steps = plan(setup)
    algo, reward_mode = METHODS[method]
    records = Records(run_folder(out, method, task, seed))
    state = records.read_state() or {"status": "running", "method": method, "task": task, "seed": seed,
                                    "total_steps": 0, "budget": steps["budget"], "networks": None}
    if state["status"] == "done":
        records.log("Already done.")
        return
    state["pid"] = os.getpid()
    seed_value = rng_seed(seed, task)
    arguments = chain_arguments(setup, task, algo, reward_mode=reward_mode, seed=seed_value)
    env = make_env(arguments, monitor_dir=records.folder)
    opened.append(env)
    random.seed(seed_value)
    np.random.seed(seed_value)
    model = new_model(algo, env, task, seed_value, records.folder, steps["rollout"])
    policies = policies_of(model, task)
    scenes = load_scene_list(os.path.join(out, "scenes"), task, setup["evaluation"]["episodes"])
    started = time.time()

    def point():
        context = {"total_steps": state["total_steps"], "stage": task, "stage_index": 0,
                   "stage_steps": state["total_steps"], "kind": "evaluation", "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        summary, episodes = evaluate(policies, task, env.env, scenes, actions=action_mode(setup))
        records.add_evaluation(context, summary, episodes)
        state["networks"] = save_networks(model, task, records.folder, state["total_steps"])
        records.save_rng()
        records.write_state(state)
        records.log(f"{state['total_steps']:>9,d} steps: {describe(summary)}; {memory_mb():.0f} MB")
        if state["total_steps"] < steps["budget"]:
            restart_if_large(records, state, restart_above_mb)
        continue_training(model)

    if state["networks"] is None:
        records.log(f"Start: {method} on {task}, seed {seed}, {steps['budget']:,d} steps, evaluation every {steps['every']:,d}")
        point()
    else:
        records.drop_after(state["total_steps"])
        for name, policy in policies.items():
            load_network(policy, state["networks"][name])
        records.load_rng()
        model.num_timesteps = state["total_steps"]
        records.log(f"Going on from {state['total_steps']:,d} steps")
    while state["total_steps"] < steps["budget"]:
        target = (state["total_steps"] // steps["every"] + 1) * steps["every"]    # the next evaluation
        while state["total_steps"] < target:
            part = min(steps["slice"], target - state["total_steps"])
            learn(model, part)
            state["total_steps"] += part
            if state["total_steps"] < target:
                pause(records, state, model, task, records.folder, restart_above_mb)
        point()
    export_for_mygym(model, os.path.join(records.folder, "final"), arguments)
    state["status"] = "done"
    records.write_state(state)
    records.log(f"Done: {state['total_steps']:,d} steps in {(time.time() - started) / 3600:.2f} h")


@closing
def train_protoaction(setup, out, seed, restart_above_mb=None, opened=None):
    """MultiPPO ProtoAction: the curriculum, one budget for all stages."""
    steps = plan(setup)
    settings = setup["curriculum"]
    with open(os.path.join(out, "curriculum.json"), "r") as f:
        stages = json.load(f)["stages"]
    missing = [chain for chain in stages if chain not in steps["shares"]]
    if missing:
        raise SetupError(f"The curriculum of the setup gives no share of the budget to the stage(s) {', '.join(missing)}.")
    if sum(steps["shares"][chain] for chain in stages) != steps["total"]:
        raise SetupError(f"The shares of the stages {stages} add up to {sum(steps['shares'][c] for c in stages):,d} steps, "
                         f"the budget is {steps['total']:,d}.")
    library_chain = "".join(dict.fromkeys("".join(stages)))   # every primitive once, in order of appearance
    records = Records(run_folder(out, "protoaction", None, seed))
    state = records.read_state() or {"status": "running", "method": "protoaction", "task": None, "seed": seed,
                                    "total_steps": 0, "budget": steps["total"], "networks": None,
                                    "stage_index": 0, "stage_steps": 0, "stage_budget": None, "carried": 0,
                                    "in_a_row": 0, "stage_started": False, "stages": []}
    if state["status"] == "done":
        records.log("Already done.")
        return
    state["pid"] = os.getpid()
    fresh = state["networks"] is None
    scene_dir = os.path.join(out, "scenes")
    scenes = {chain: load_scene_list(scene_dir, chain, setup["evaluation"]["episodes"]) for chain in set(stages) | set(TASKS)}
    started = time.time()

    seed_value = rng_seed(seed, "library")
    arguments = chain_arguments(setup, library_chain, "multippo", seed=seed_value)
    env = make_env(arguments, monitor_dir=records.folder)
    opened.append(env)
    inner = env.env
    random.seed(seed_value)
    np.random.seed(seed_value)
    # The library: one network per ProtoAction. They start with random weights; a network keeps
    # these until the stage that adds its primitive, so "the current networks" always exist.
    first = new_model("multippo", env, library_chain, seed_value, os.path.join(records.folder, "initial"), steps["rollout"])
    library = policies_of(first, library_chain)
    if fresh:
        records.log(f"Start: protoaction, seed {seed}, stages {' -> '.join(stages)}, {steps['total']:,d} steps, "
                    f"stage check every {steps['check']:,d}, evaluation every {steps['every']:,d}")
        state["networks"] = save_networks(first, library_chain, os.path.join(records.folder, "initial"), 0)
        records.write_state(state)
    else:
        records.drop_after(state["total_steps"], from_stage=None if state["stage_started"] else state["stage_index"])
        for name, policy in library.items():
            load_network(policy, state["networks"][name])
        records.log(f"Going on from {state['total_steps']:,d} steps, stage {stages[state['stage_index']]}")

    def context(kind):
        return {"total_steps": state["total_steps"], "stage": stages[state["stage_index"]],
                "stage_index": state["stage_index"], "stage_steps": state["stage_steps"], "kind": kind,
                "time": time.strftime("%Y-%m-%d %H:%M:%S")}

    def evaluate_chain(chain, kind, stop_below=None):
        set_chain(inner, setup, chain)
        policies = {name: library[name] for name in primitive_names(chain)}
        summary, episodes = evaluate(policies, chain, inner, scenes[chain], stop_below=stop_below, actions=action_mode(setup))
        records.add_evaluation(context(kind), summary, episodes)
        return summary

    latest = {"total_steps": None, "episodes": None}   # the last evaluation of all tasks, kept to avoid repeating it

    def evaluate_tasks(kind):
        """Every task with the current networks, including tasks whose primitives are not trained yet."""
        if latest["total_steps"] == state["total_steps"]:
            # nothing was trained since: the same networks on the same scenes give the same result
            results = {}
            for task in TASKS:
                results[task], episodes = latest["episodes"][task]
                records.add_evaluation(context(kind), results[task], episodes)
        else:
            results, latest["episodes"] = {}, {}
            for task in TASKS:
                set_chain(inner, setup, task)
                policies = {name: library[name] for name in primitive_names(task)}
                results[task], episodes = evaluate(policies, task, inner, scenes[task], actions=action_mode(setup))
                latest["episodes"][task] = (results[task], episodes)
                records.add_evaluation(context(kind), results[task], episodes)
            latest["total_steps"] = state["total_steps"]
        records.log(f"{state['total_steps']:>9,d} steps ({context(kind)['stage']} {state['stage_steps']:,d}): "
                    + "; ".join(f"{task} {results[task]['success_rate']:.0f} %" for task in TASKS) + f"; {memory_mb():.0f} MB")
        return results

    for index in range(state["stage_index"], len(stages)):
        chain = stages[index]
        last = index == len(stages) - 1
        names = primitive_names(chain)
        stage_folder = os.path.join(records.folder, f"stage_{index + 1}_{chain}")
        if not state["stage_started"] or state["stage_index"] != index:
            share = steps["shares"][chain] + state["carried"]
            state.update(stage_index=index, stage_steps=0, in_a_row=0, stage_started=False,
                         stage_budget=steps["total"] - state["total_steps"] if last else share)
        set_chain(inner, setup, chain)
        seed_value = rng_seed(seed, chain)
        random.seed(seed_value)
        np.random.seed(seed_value)
        model = new_model("multippo", env, chain, seed_value, stage_folder, steps["rollout"])
        use_policies(model, chain, library)
        frozen = settings.get("frozen", {}).get(chain, [])
        model.frozen_models = frozenset(position for position, name in enumerate(names) if name in frozen)
        if not state["stage_started"]:
            trained_before = set("".join(stages[:index]))
            new = [name for letter, name in zip(chain, names) if letter not in trained_before]
            records.log(f"Stage {index + 1}/{len(stages)} {chain}: budget {state['stage_budget']:,d} steps; "
                        f"new: {', '.join(new) or 'none'}; frozen: {', '.join(frozen) or 'none'}")
            evaluate_tasks("stage_start")
            state["stage_started"] = True
            state["stages"].append({"chain": chain, "start_steps": state["total_steps"], "budget": state["stage_budget"]})
            records.save_rng()
            records.write_state(state)
            set_chain(inner, setup, chain)
        else:
            records.load_rng()
        model.num_timesteps = state["stage_steps"]
        continue_training(model)

        left = False
        while state["stage_steps"] < state["stage_budget"] and not left:
            target = (state["stage_steps"] // steps["check"] + 1) * steps["check"]    # the next stage check
            while state["stage_steps"] < target:
                part = min(steps["slice"], target - state["stage_steps"])
                learn(model, part)
                state["stage_steps"] += part
                state["total_steps"] += part
                if state["stage_steps"] < target:
                    pause(records, state, model, chain, stage_folder, restart_above_mb)
            # The networks are stored before the evaluations below switch the environment to other
            # chains: MultiPPO names the files of its networks after the chain the environment is in.
            state["networks"].update(save_networks(model, chain, stage_folder, state["total_steps"]))
            # every task is evaluated at fixed steps of the whole run and at fixed steps of the stage
            on_grid = state["total_steps"] % steps["every"] == 0 or state["stage_steps"] % steps["every"] == 0
            results = evaluate_tasks("evaluation") if on_grid else {}
            if not last:
                # is the stage learned? Its own chain is checked; the check stops early once the
                # needed success rate is out of reach
                if chain in results:
                    check = results[chain]
                else:
                    check = evaluate_chain(chain, "stage_check", stop_below=settings["leave_at_success"])
                    records.log(f"{state['total_steps']:>9,d} steps ({chain} {state['stage_steps']:,d}): check {describe(check)}")
                learned = check.get("complete", True) and check["success_rate"] >= settings["leave_at_success"]
                state["in_a_row"] = state["in_a_row"] + 1 if learned else 0
            left = not last and state["in_a_row"] >= settings["checks_in_a_row"]
            if left or state["stage_steps"] >= state["stage_budget"]:
                # how every task stands when the stage ends (measured once: the next stage starts from the same networks)
                ended = evaluate_tasks("stage_end")
                if chain not in ended:
                    # and the chain of the stage itself on all its scenes: the stage checks stop
                    # as soon as the needed success is out of reach
                    ended[chain] = evaluate_chain(chain, "stage_end")
                    records.log(f"{state['total_steps']:>9,d} steps ({chain} {state['stage_steps']:,d}): at the end of the stage {describe(ended[chain])}")
                state["stages"][-1].update(end_steps=state["total_steps"], steps=state["stage_steps"],
                                           left_by="success" if left else "budget", success_rate=ended[chain]["success_rate"])
                state["carried"] = state["stage_budget"] - state["stage_steps"]
                state["stage_started"] = False
                state["stage_index"] = index + 1
                records.log(f"Stage {chain} left after {state['stage_steps']:,d} steps "
                            f"({'success in ' + str(state['in_a_row']) + ' checks in a row' if left else 'budget used'}); "
                            f"{state['carried']:,d} steps move on")
            records.save_rng()
            records.write_state(state)
            if state["total_steps"] < steps["total"]:
                restart_if_large(records, state, restart_above_mb)
            set_chain(inner, setup, chain)
            continue_training(model)
        if last:
            set_chain(inner, setup, chain)
            export_for_mygym(model, os.path.join(records.folder, "final"),
                             chain_arguments(setup, chain, "multippo", seed=seed_value))
    state["status"] = "done"
    records.write_state(state)
    records.log(f"Done: {state['total_steps']:,d} steps in {(time.time() - started) / 3600:.2f} h")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="experiment folder made by 'experiment prepare'")
    parser.add_argument("--method", required=True, choices=sorted(METHODS))
    parser.add_argument("--task", choices=TASKS, help="task of the run (not for protoaction)")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--restart-above-mb", type=float, default=None,
                        help=f"store the state and stop with exit code {EXIT_RESTART} when the process holds more memory than this")
    args = parser.parse_args(argv)
    if (args.method == "protoaction") == bool(args.task):
        parser.error("give --task for ppo and scratch, and no --task for protoaction")
    os.chdir(PROJECT_ROOT)
    setup = load_setup(os.path.join(args.out, "setup.json"))
    folder = run_folder(args.out, args.method, args.task, args.seed)
    lock = lock_run(folder)
    if lock is None:
        print(f"Another process is training {folder}.")
        return EXIT_LOCKED
    try:
        if args.method == "protoaction":
            train_protoaction(setup, args.out, args.seed, args.restart_above_mb)
        else:
            train_single(setup, args.out, args.method, args.task, args.seed, args.restart_above_mb)
    except Restart:
        return EXIT_RESTART
    except Exception:
        Records(folder).log("FAILED:\n" + traceback.format_exc())
        return 1
    finally:
        lock.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
