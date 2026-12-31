"""
Experiment 3: the whole task family of the PRAG generator on the GPU, against tasks and rewards made by hand.

The generator (prag_train.py, myGym/rddl) is given a robot, objects and six ProtoActions. It samples
ProtoAction sequences of every length and throws out those that go in circles; what is left is the task
family, sixteen chains from A to AGRMDW. Every task of the family gets its targets, its tests after every
ProtoAction and its rewards from the chain alone (envs/composition_task.py, protorewards). Four ways to
learn the family are compared:

    prag_library          MultiPPO with a ProtoAction library. The tasks are taken in the order of the
                          family's tree (curriculum_order: a task comes after the task it extends, the branch
                          with the most tasks first). A task that brings a ProtoAction the library does not
                          have trains the network of that ProtoAction, the others are frozen. A task made of
                          known ProtoActions is first tested as it is; at the threshold nothing is trained,
                          below it the network of the part where the most unsolved episodes stop is trained
    prag_scratch          MultiPPO with the same generated rewards, every task with new networks
    classical             PPO, one network per task with a hand-written reward for the task, every task with
                          a new network
    classical_curriculum  PPO, one network with the hand-written rewards that goes on from task to task in
                          the same order (curriculum learning with one network)

A training of a task ends when the evaluation on the stored scenes of the task is at the threshold twice in
a row, or at the cap. Every method runs on its own; nothing is shared between the methods but the scenes.
An evaluation runs every episode to its end, and an unsolved episode ends at the step limit, so that it
costs more than the training between two of them. While the episodes that ended during training are
solved in less than threshold - "evaluate_within" per cent of the cases, that share is written down in its
place (marked "estimated"; it cannot end a task).

    python -m myGym.gpu.prag_family prepare  --out <folder> [--seeds 1 ...]
    python -m myGym.gpu.prag_family oraculum --out <folder>      # hand-written controller on every task
    python -m myGym.gpu.prag_family launch   --out <folder>      # seed by seed, the four methods side by side
    python -m myGym.gpu.prag_family run      --out <folder> --method prag_library --seed 1
    python -m myGym.gpu.prag_family_report   --out <folder>

`prepare` writes <folder>/setup.json with the family, the count of what the generator sampled, the settings
and the expectations written before any training. Every run keeps <folder>/runs/<method>/seed_<n>/ with
state.json (one entry per task), evaluations.jsonl (kind "check": during training; "task_end": the networks
the task ended with, on more scenes, sampled and mean actions; "final": the networks of the end of the run
on every task of the family), progress.jsonl, log.txt and the networks (task_<i>_<chain>/<name>.pt).
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
from typing import List, Optional

import torch

from myGym.gpu.compositionality import evaluate, reached
from myGym.gpu.experiment import LEARNERS, SINGLE, Library, Records, Tracker, collect, load_experiment
from myGym.gpu.storage import RolloutStorage

CODE = 8                                # numbers of the code of the active ProtoAction (the single-network methods)
METHODS = {
    "prag_library": dict(kind="library", label="PRAG, ProtoAction library", short="PRAG library"),
    "prag_scratch": dict(kind="scratch", label="PRAG rewards, new networks per task", short="PRAG, per task"),
    "classical": dict(kind="single", label="Classical PPO, hand-written reward, new network per task", short="Classical, per task"),
    "classical_curriculum": dict(kind="single_kept", label="Classical PPO, hand-written reward, one network kept",
                                 short="Classical, one network"),
}
#: written on 30 Dec 2026 before the first run (the pilot, tasks in the order of their length)
EXPECTATIONS_PILOT = [
    "Generator: the six ProtoActions give a closed family of loop-free chains (no chain above six ProtoActions), and the hand-written "
    "controller solves every one of them in most scenes.",
    "Library: six trainings, one per ProtoAction, in the six shortest tasks that bring a new one. Of the ten other tasks most are at 90 % "
    "without training; at least AGMD, AGMDW, AGMR and AGRD. Doubtful before the run: Drop and Withdraw, which are trained where the object "
    "was not carried (AGD, AW) and are used after a Move, and Move after a Rotate that ended in the air (AGRM, AGRMD, AGRMDW).",
]
#: written on 30 Dec 2026 after the pilot and before the runs with the order of the tree
EXPECTATIONS = [
    "Generator: the six ProtoActions give a closed family of loop-free chains (no chain above six ProtoActions), and the hand-written "
    "controller solves every one of them in most scenes.",
    "Library: six trainings, one per ProtoAction, along the longest task of the family (A, AG, AGM, AGMR, AGMRD, AGMRDW). Of the ten other "
    "tasks most are at 90 % without training; at least AGMD, AGMDW and AGR. Doubtful before the run: Move after a Rotate that ended in the "
    "air (AGRM, AGRMD, AGRMDW), and Drop and Withdraw where the object was not carried (AGD, AW).",
    "Steps for the whole family: the library needs at least five times fewer than every other method.",
    "Tasks solved within the cap: the library solves all sixteen. The two methods with a new network per task solve the tasks of up to "
    "three ProtoActions and fewer of the longer ones; classical PPO fewer than MultiPPO from scratch.",
    "One network kept from task to task (run for fewer seeds after the pilot, in which it learned no task with a grasp): it stays below a new "
    "network per task, and at the end it has lost the tasks it had learned, while the library still solves all of them.",
    "Against the claim would speak: a held-out task on which the library stays below 90 % after training one network; per-task methods "
    "that solve the family within a few times the library's steps; a kept network that still solves the earlier tasks at the end.",
]


# ---- the family ----------------------------------------------------------------------------------------
def generate(prag_setup: Optional[str], max_length: int, samples: int, seed: int) -> dict:
    """The chains of the generator for a PRAG setup, and which of them the GPU task can run."""
    import prag_train
    from myGym.gpu.envs.composition_task import ORDER
    path = prag_setup or prag_train.DEFAULT_CONFIG
    setup = prag_train.load_setup(path)[0]
    family = prag_train.chain_family(setup, max_length=max_length, samples=samples, seed=seed)
    runnable = [chain for chain in family["chains"] if all(letter in ORDER for letter in chain)]
    with open(path) as file:
        text = file.read()
    return {"setup_file": os.path.relpath(path, os.path.dirname(os.path.abspath(prag_train.__file__))), "setup_text": text,
            "robot": setup["robot"], "objects": list(setup["objects"]), "protoactions": list(setup["protoactions"]),
            "predicates": list(setup["predicates"]), "samples_per_length": samples, "seed": seed,
            "lengths": family["lengths"], "chains": family["chains"], "runnable": runnable,
            "not_runnable": [chain for chain in family["chains"] if chain not in runnable]}


def curriculum_order(tasks: List[str]) -> List[str]:
    """
    The tasks in the order of their tree: a task comes after the task it extends by one ProtoAction, and of
    the tasks that extend the same task the one with the most tasks below it comes first (then by letters).
    The library so learns its ProtoActions along the biggest branch of the family, where the most tasks need them.
    """
    children = {task: [other for other in tasks if len(other) == len(task) + 1 and other.startswith(task)] for task in tasks}
    below = {}

    def count(task: str) -> int:
        if task not in below:
            below[task] = 1 + sum(count(child) for child in children[task])
        return below[task]

    order = []

    def visit(task: str) -> None:
        order.append(task)
        for child in sorted(children[task], key=lambda c: (-count(c), c)):
            visit(child)

    roots = [task for task in tasks if task[:-1] not in tasks]
    for root in sorted(roots, key=lambda c: (len(c), -count(c), c)):
        visit(root)
    return order


def check_grid(iteration: int, fine: int, fine_checks: int, coarse: int, cap: int) -> List[int]:
    """Steps of a task's training at which it is evaluated: `fine_checks` checks every `fine` steps, then every `coarse` up to the cap."""
    whole = lambda steps: max(1, round(steps / iteration)) * iteration
    fine, coarse = whole(fine), whole(coarse)
    grid = [fine * k for k in range(1, fine_checks + 1) if fine * k <= cap]
    while grid[-1] + coarse <= cap:
        grid.append(grid[-1] + coarse)
    return grid


def prepare(args) -> None:
    from myGym.gpu.envs.composition_task import DEFAULTS, MILESTONES, target_kinds
    from myGym.protoaction.common import load_setup
    out = os.path.abspath(args.out)
    path = os.path.join(out, "setup.json")
    if os.path.exists(path):
        raise SystemExit(f"{path} exists: an experiment is prepared once, before its runs. Use a new folder for other settings.")
    generated = generate(args.prag_setup, args.max_length, args.samples, args.generator_seed)
    if generated["not_runnable"]:
        print(f"Not runnable on the GPU and left out: {generated['not_runnable']}")
    tasks = generated["runnable"]
    if args.tasks:
        missing = [chain for chain in args.tasks if chain not in tasks]
        if missing:
            raise SystemExit(f"not in the family of the generator: {missing}")
        tasks = [chain for chain in tasks if chain in args.tasks]
    if args.order == "tree":
        tasks = curriculum_order(tasks)
    setup = load_setup(args.setup)
    for key in ("path", "steps", "code", "prepared", "curriculum", "handcrafted", "budget_per_task", "rollout_steps", "restart_every", "seeds"):
        setup.pop(key, None)
    setup["name"] = os.path.basename(out)
    setup["held_object_turns"] = "always"
    setup["simulator"]["protorewards"] = "compositionality.json"
    setup["composition"] = dict(DEFAULTS, place_area=list(setup["scene"]["target_area"][:4]))
    setup["milestones"] = dict(MILESTONES)
    setup["generator"] = generated
    iteration = args.worlds * args.rollout
    grid = check_grid(iteration, args.check, args.fine_checks, args.coarse_check, args.cap)
    setup["gpu"] = {
        "worlds": args.worlds, "evaluation_worlds": args.evaluation_worlds, "rollout": args.rollout,
        "steps": {"iteration": iteration, "grid": grid, "cap": grid[-1]},
        "gamma": 0.99, "lam": 0.95, "seeds": list(args.seeds), "tasks": tasks, "methods": list(args.methods),
        "targets": {chain: [("place", "final", "start")[kind] for kind in target_kinds(chain)] for chain in tasks},
        "order": args.order, "threshold": args.threshold, "in_a_row": 2, "evaluate_within": args.evaluate_within,
        "code": CODE, "phase_code": "letter",
        "interface": {}, "noise": {"joints": round(math.exp(-0.7), 4), "pose": 0.37},
        "scene_seed": int(setup["evaluation"]["first_scene_seed"]) + 500_000,
        "learners": {"ppo": dict(LEARNERS["ppo"])},
        "prepared": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    setup["preregistration"] = {"written": time.strftime("%Y-%m-%d") + ", before the runs",
                                "expectations": EXPECTATIONS if args.order == "tree" else EXPECTATIONS_PILOT + EXPECTATIONS[2:]}
    if args.note:
        setup["changes"] = list(args.note)
    os.makedirs(out, exist_ok=True)
    with open(path, "w") as file:
        json.dump(setup, file, indent=2)
    print(f"Prepared {out}")
    for length, entry in generated["lengths"].items():
        print(f"  length {length}: {entry['sampled']} sampled, {entry['orders_sampled']} orders of ProtoActions, {entry['in_circles']} go in circles, "
              f"kept {', '.join(entry['kept']) or 'none'}")
    print(f"  family: {len(tasks)} tasks: {' '.join(tasks)}")
    print(f"  methods {', '.join(args.methods)}; seeds {args.seeds}; evaluation after {', '.join(f'{g / 1e6:.1f}' for g in grid)} M steps; "
          f"threshold {args.threshold} % twice in a row")


def run_folder(out: str, method: str, seed: int) -> str:
    return os.path.join(out, "runs", method, f"seed_{seed}")


def rng_seed(seed: int, method: str) -> int:
    return 1000 * seed + 10 * sorted(METHODS).index(method) + 5


def make_env(setup: dict, method: str, chain: str, worlds: int, device, seed: int):
    from myGym.gpu.envs.composition_task import CompositionEnv
    gpu = setup["gpu"]
    single = METHODS[method]["kind"].startswith("single")
    return CompositionEnv(setup, chain, num_envs=worlds, device=device, seed=seed, reward_mode="handcrafted" if single else "protorewards",
                          interface="joints" if single else (gpu.get("interface") or None), phase_input=gpu["code"] if single else 0,
                          phase_code=gpu.get("phase_code", "index"))


def scene_seed(gpu: dict, chain: str) -> int:
    return gpu["scene_seed"] + 1000 * gpu["tasks"].index(chain)


# ---- one training ------------------------------------------------------------------------------------
class FamilyRun:
    """One method through all tasks of the family."""

    def __init__(self, out: str, method: str, seed: int, device: str = "cuda"):
        self.out, self.method, self.seed = out, method, seed
        self.setup = load_experiment(out)
        self.gpu, self.steps = self.setup["gpu"], self.setup["gpu"]["steps"]
        self.kind = METHODS[method]["kind"]
        self.multi = not self.kind.startswith("single")
        self.keeps = self.kind in ("library", "single_kept")              # the networks go on from task to task
        self.records = Records(run_folder(out, method, seed))
        self.records.start()
        self.device = torch.device(device)
        value = rng_seed(seed, method)
        torch.manual_seed(value)
        first = self.gpu["tasks"][0]
        self.env = make_env(self.setup, method, first, self.gpu["worlds"], device, value)
        self.eval_env = make_env(self.setup, method, first, self.gpu["evaluation_worlds"], device, value + 1)
        self.tracker = Tracker(self.env)
        self.library = self.new_library()
        self.total_steps = 0
        self.state = {"status": "running", "method": method, "seed": seed, "total_steps": 0, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                      "tasks": [], "training_seconds": 0.0, "evaluation_seconds": 0.0}
        self.records.write_state(self.state)

    def new_library(self) -> Library:
        return Library("ppo", self.gpu["learners"]["ppo"], self.device)

    def names(self, env) -> List[str]:
        return list(env.network_names) if self.multi else [SINGLE]

    def add_networks(self, env) -> List[str]:
        """Create the networks of the environment's chain that the library does not have; returns their names."""
        shapes = env.network_shapes if self.multi else [env.single_shape()]
        kinds = env.network_interfaces if self.multi else [env.interfaces[0]]
        new = []
        for name, shape, kind in zip(self.names(env), shapes, kinds):
            if name not in self.library.networks:
                self.library.add(name, shape, self.gpu["noise"][kind])
                new.append(name)
        return new

    def evaluate(self, chain: str, kind: str, context: dict, actions: str = "sampled", final: bool = False) -> dict:
        """The current networks on the stored scenes of a chain: in the evaluation worlds, or (final) in the worlds of training."""
        started = time.perf_counter()
        env = self.env if final else self.eval_env
        if env.chain != chain or final:
            env.set_chain(chain)
        result = evaluate(env, self.library.policy(self.names(env)), self.multi, scene_seed(self.gpu, chain), actions)
        self.state["evaluation_seconds"] += time.perf_counter() - started
        self.records.append("evaluations.jsonl", dict(context, kind=kind, total_steps=self.total_steps, time=time.strftime("%Y-%m-%d %H:%M:%S"), **result))
        return result

    def train(self, names: List[str], frozen: List[str], steps: int, progress: float, context: dict) -> dict:
        """
        Train the networks of the chain the training worlds are in for `steps` environment steps (whole rollouts).
        Returns the record of progress.jsonl, with the episodes that ended meanwhile ("episodes", "ep_success").
        """
        env = self.env
        policy, learner = self.library.policy(names), self.library.learner(names, frozen)
        storage = RolloutStorage(env.num_envs, self.gpu["rollout"], env.num_obs, policy.num_actions, self.device)
        obs = env.get_observations()
        started = time.perf_counter()
        owned = torch.zeros(len(names), device=self.device)
        statistics = {}
        for _ in range(steps // self.steps["iteration"]):
            obs = collect(env, policy, storage, obs, self.multi, self.gpu["gamma"], self.gpu["lam"], self.tracker)
            statistics = learner.update(storage, progress_remaining=1.0 - progress)
            if self.multi:
                owned += torch.bincount(storage.owners.flatten(), minlength=len(names)).float()
            else:
                owned += storage.owners.numel()
            for k in statistics:
                self.library.updates[names[k]] += 1
            self.total_steps += self.steps["iteration"]
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - started
        self.state["training_seconds"] += elapsed
        for name, count in zip(names, owned.tolist()):
            if name not in frozen:
                self.library.steps[name] += int(count)
        record = dict(context, total_steps=self.total_steps, fps=round(steps / max(elapsed, 1e-9)), **self.tracker.report())
        record["acted"] = {name: int(count) for name, count in zip(names, owned.tolist())}
        for k, numbers in statistics.items():
            record[names[k]] = {key: (float(value) if value is not None else None) for key, value in numbers.items()}
            record[names[k]]["std"] = float(self.library.networks[names[k]].log_std.detach().exp().mean())
        self.records.append("progress.jsonl", record)
        return record

    def task(self, index: int, chain: str) -> None:
        from myGym.gpu.envs.chain_reward import LETTERS
        gpu, grid, log = self.gpu, self.steps["grid"], self.records.log
        env = self.env
        env.set_chain(chain)
        env.randomize_episode_starts()
        self.tracker.restart()
        self.tracker.clear()
        if not self.keeps:
            self.library = self.new_library()
        names = self.names(env)
        known = [name for name in names if name in self.library.networks]
        new = self.add_networks(env)
        context = {"task": chain, "task_index": index, "check": 0, "task_steps": 0}
        entry = {"chain": chain, "networks": names, "new": new, "start_total_steps": self.total_steps}
        # which networks are trained
        holds = False
        if self.kind != "library":
            frozen = []
        elif new:
            frozen = known
        else:
            frozen = None                                                  # decided by the evaluation before training
        result = self.evaluate(chain, "check", dict(context, before_training=True))
        if frozen is None:
            holds = result["success_rate"] >= gpu["threshold"]
            if holds:
                frozen = list(names)
            else:
                stuck = result["episodes_by_milestones"][:len(chain)]
                frozen = [name for name in names if name != LETTERS[chain[stuck.index(max(stuck))]]]
        trained = [name for name in names if name not in frozen]
        entry.update(frozen=frozen, trained=trained, holds=holds, start_success=result["success_rate"],
                     start_episodes_by_milestones=result["episodes_by_milestones"])
        log(f"Task {index + 1}/{len(gpu['tasks'])} {chain}: networks {', '.join(names)}; trained: {', '.join(trained) or 'none'}; "
            f"before training {result['success_rate']:.1f} %")
        rates, check, when, done = [result["success_rate"]], 0, None, 0
        if holds:
            when = {"first": 0, "confirmed": 0}
        while when is None and check < len(grid):
            check += 1
            steps = grid[check - 1] - done
            context = dict(context, check=check, task_steps=grid[check - 1])
            progress = self.train(names, frozen, steps, done / grid[-1], context)
            done = grid[check - 1]
            share = 100.0 * progress["ep_success"] if progress.get("episodes", 0) >= 256 else None
            within = gpu.get("evaluate_within")
            if within is not None and share is not None and share < gpu["threshold"] - within:
                # far from the threshold: the share of solved episodes of training stands in for an evaluation
                rates.append(share)
                self.records.append("evaluations.jsonl", dict(context, kind="check", estimated=True, total_steps=self.total_steps, chain=chain,
                                                              time=time.strftime("%Y-%m-%d %H:%M:%S"), episodes=progress["episodes"],
                                                              success_rate=share))
                log(f"{chain} {done:>11,d} steps: {share:5.1f} % of the {progress['episodes']:,d} episodes that ended in training (no evaluation)")
            else:
                result = self.evaluate(chain, "check", context)
                rates.append(result["success_rate"])
                log(f"{chain} {done:>11,d} steps: {result['success_rate']:5.1f} %, episodes by milestones passed {result['episodes_by_milestones']}")
            when = reached(rates, False, gpu["threshold"], gpu["in_a_row"])
            self.state["total_steps"] = self.total_steps
            self.records.write_state(self.state)
        # the end of the task: more scenes, sampled and mean actions
        end = {actions: self.evaluate(chain, "task_end", context, actions, final=True) for actions in ("sampled", "mean")}
        folder = f"task_{index + 1:02d}_{chain}"
        self.library.save(self.records.path(folder), {"total_steps": self.total_steps, "method": self.method, "task": chain, "seed": self.seed})
        at = lambda number: 0 if number == 0 else grid[number - 1]
        entry.update(checks=check, steps=done, rates=rates, ended_by="threshold" if when is not None else "cap",
                     steps_to_threshold=None if when is None else at(when["first"]),
                     steps_to_confirmed=None if when is None else at(when["confirmed"]),
                     end_success={actions: end[actions]["success_rate"] for actions in end},
                     end_episodes_by_milestones=end["sampled"]["episodes_by_milestones"],
                     end_mean_steps_in_part=end["sampled"]["mean_steps_in_part"], end_mean_steps=end["sampled"]["mean_steps"],
                     end_total_steps=self.total_steps, networks_folder=folder)
        self.state["tasks"].append(entry)
        self.state["total_steps"] = self.total_steps
        self.records.write_state(self.state)
        log(f"Task {chain} ended after {done:,d} steps by the {entry['ended_by']}: {end['sampled']['success_rate']:.1f} % "
            f"(mean actions {end['mean']['success_rate']:.1f} %); reached {gpu['threshold']} % after "
            f"{'-' if when is None else format(entry['steps_to_threshold'], ',d')} steps")

    def run(self) -> None:
        tasks = self.gpu["tasks"]
        self.records.log(f"Start: {self.method}, seed {self.seed}, {len(tasks)} tasks {' '.join(tasks)}; evaluation after "
                         f"{', '.join(f'{g / 1e6:.1f}' for g in self.steps['grid'])} M steps of a task")
        try:
            for index, chain in enumerate(tasks):
                self.task(index, chain)
            if self.keeps:
                # the networks of the end on every task of the family
                final = {}
                for index, chain in enumerate(tasks):
                    self.env.set_chain(chain)
                    if not all(name in self.library.networks for name in self.names(self.env)):
                        continue
                    result = self.evaluate(chain, "final", {"task": chain, "task_index": index}, final=True)
                    final[chain] = result["success_rate"]
                self.state["final_success"] = final
                self.records.log("The networks of the end on every task: " + ", ".join(f"{c} {r:.1f} %" for c, r in final.items()))
        except BaseException:
            self.state["status"] = "failed"
            self.records.write_state(self.state)
            raise
        self.state.update(status="done", finished=time.strftime("%Y-%m-%d %H:%M:%S"), network_steps=dict(self.library.steps),
                          network_updates=dict(self.library.updates))
        self.records.write_state(self.state)
        self.records.log(f"Done: {self.total_steps:,d} steps, training {self.state['training_seconds']:.0f} s, "
                         f"evaluation {self.state['evaluation_seconds']:.0f} s")


def run_one(args) -> None:
    FamilyRun(os.path.abspath(args.out), args.method, args.seed, args.device).run()


def is_done(out: str, method: str, seed: int) -> bool:
    path = os.path.join(run_folder(out, method, seed), "state.json")
    if not os.path.exists(path):
        return False
    with open(path) as file:
        return json.load(file).get("status") == "done"


def launch(args) -> None:
    """Seed by seed: the methods of a seed at once (they share the card and nothing else). Finished runs are kept."""
    out = os.path.abspath(args.out)
    gpu = load_experiment(out)["gpu"]
    environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    started = time.time()
    failed_any = False
    for seed in args.seeds or gpu["seeds"]:
        methods = [method for method in (args.methods or gpu["methods"]) if not is_done(out, method, seed)]
        if not methods:
            print(f"seed {seed} is done", flush=True)
            continue
        running = []
        for method in methods:
            os.makedirs(run_folder(out, method, seed), exist_ok=True)
            log = open(os.path.join(run_folder(out, method, seed), "out.txt"), "w")
            command = [sys.executable, "-m", "myGym.gpu.prag_family", "run", "--out", out, "--method", method, "--seed", str(seed), "--device", args.device]
            running.append((subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=environment), method, log))
        print(f"{time.strftime('%H:%M:%S')} seed {seed}: {', '.join(methods)} started", flush=True)
        reported = set()
        while any(process.poll() is None for process, _, _ in running):
            for process, method, _ in running:
                if process.poll() is not None and method not in reported:
                    reported.add(method)
                    word = "done" if process.returncode == 0 else f"FAILED (exit code {process.returncode})"
                    print(f"{time.strftime('%H:%M:%S')} seed {seed} {method}: {word} after {(time.time() - started) / 60:.0f} min", flush=True)
            time.sleep(2)
        for process, method, log in running:
            log.close()
            if process.returncode != 0:
                failed_any = True
                print(f"seed {seed} {method} failed, see {os.path.join(run_folder(out, method, seed), 'out.txt')}", flush=True)
        print(f"{time.strftime('%H:%M:%S')} seed {seed} finished ({(time.time() - started) / 60:.0f} min since the start)", flush=True)
    if failed_any:
        sys.exit(1)


def oraculum(args) -> None:
    """A hand-written controller on the stored scenes of every task: can the generated tasks be solved as they are set up?"""
    out = os.path.abspath(args.out)
    setup = load_experiment(out)
    gpu = setup["gpu"]
    from myGym.gpu.envs.composition_task import CompositionEnv
    env = CompositionEnv(setup, gpu["tasks"][0], num_envs=gpu["evaluation_worlds"], device=args.device, seed=0, interface="pose")
    results = []
    for chain in gpu["tasks"]:
        env.set_chain(chain)
        env.fixed_scenes(scene_seed(gpu, chain))
        env.reset()
        env.fixed_scenes(None)
        n, parts = env.num_envs, len(chain)
        running = torch.ones(n, dtype=torch.bool, device=env.device)
        success = torch.zeros((), device=env.device)
        passed = torch.zeros(parts + 1, device=env.device)
        for _ in range(env.max_episode_length):
            _, _, dones, extras = env.step(env.scripted_actions())
            ended = dones & running
            success += (extras["episode"]["success"] * ended).sum()
            passed += torch.bincount(extras["episode"]["subgoals"][ended].long(), minlength=parts + 1).float()
            running &= ~dones
            if not bool(running.any()):
                break
        beyond = n - passed[0]
        results.append({"chain": chain, "episodes": n, "success_rate": 100.0 * float(success) / n,
                        "success_rate_after_first_approach": 100.0 * float(success) / max(float(beyond), 1.0),
                        "episodes_by_milestones": [int(v) for v in passed.tolist()]})
        print(f"{chain:7s} {results[-1]['success_rate']:5.1f} % solved ({results[-1]['success_rate_after_first_approach']:5.1f} % of the scenes "
              f"where the approach passed), episodes by milestones passed {results[-1]['episodes_by_milestones']}", flush=True)
    with open(os.path.join(out, "oraculum.json"), "w") as file:
        json.dump({"controller": "CompositionEnv.scripted_actions: pose steps straight to the object, the target or the start",
                   "results": results}, file, indent=1)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("prepare", help="generate the family and write the setup of an experiment")
    p.add_argument("--out", required=True)
    p.add_argument("--setup", default=None, help="base setup of the scene (default: configs/protoaction_experiment.json)")
    p.add_argument("--prag-setup", default=None, help="setup of the generator (default: rddl/prag_simple.json)")
    p.add_argument("--max-length", type=int, default=8, help="longest sequence the generator is asked for")
    p.add_argument("--samples", type=int, default=600, help="sequences sampled per length")
    p.add_argument("--generator-seed", type=int, default=1)
    p.add_argument("--tasks", nargs="+", default=None, help="take only these tasks of the family (short test runs)")
    p.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    p.add_argument("--seeds", type=int, nargs="+", default=[1])
    p.add_argument("--worlds", type=int, default=4096)
    p.add_argument("--evaluation-worlds", type=int, default=1024)
    p.add_argument("--rollout", type=int, default=24)
    p.add_argument("--check", type=int, default=1_966_080, help="environment steps between two evaluations at the start of a task")
    p.add_argument("--fine-checks", type=int, default=8, help="evaluations at that distance; after them every --coarse-check steps")
    p.add_argument("--coarse-check", type=int, default=3_932_160)
    p.add_argument("--cap", type=int, default=39_321_600, help="most environment steps of a task")
    p.add_argument("--threshold", type=float, default=90.0)
    p.add_argument("--evaluate-within", type=float, default=15.0,
                   help="evaluate only when the episodes of training are solved within this many points of the threshold (see above)")
    p.add_argument("--order", default="tree", choices=["tree", "length"],
                   help="order of the tasks: the family's tree, biggest branch first (curriculum_order), or by length and letters")
    p.add_argument("--note", action="append", default=None, help="a note kept in the setup under \"changes\"")
    p.set_defaults(function=prepare)
    p = commands.add_parser("run", help="one method through all tasks")
    p.add_argument("--out", required=True)
    p.add_argument("--method", required=True, choices=list(METHODS))
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--device", default="cuda")
    p.set_defaults(function=run_one)
    p = commands.add_parser("launch", help="all methods of every seed, the methods of a seed side by side")
    p.add_argument("--out", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=None)
    p.add_argument("--methods", nargs="+", default=None, choices=list(METHODS))
    p.add_argument("--device", default="cuda")
    p.set_defaults(function=launch)
    p = commands.add_parser("oraculum", help="a hand-written controller on the stored scenes of every task")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda")
    p.set_defaults(function=oraculum)
    args = parser.parse_args(argv)
    args.function(args)


if __name__ == "__main__":
    main()
