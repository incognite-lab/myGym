"""
The compositionality experiment (~/code/train_compositionality.md): chains that grow and repeat their
ProtoActions, A -> AG -> AGM -> AGMD -> AGMDW -> AGMDWA -> AGMDWAG -> AGMDWAGR, on the task of
myGym/gpu/envs/composition_task.py, with three methods trained side by side.

    python -m myGym.gpu.compositionality prepare --out <folder> [--seeds 1] [--stages ...] [--methods ...]
    python -m myGym.gpu.compositionality launch  --out <folder>          all methods of every seed at once
    python -m myGym.gpu.compositionality run     --out <folder> --method ppo --seed 1      (what launch starts)
    python -m myGym.gpu.compositionality scripted --out <folder>         a hand-written controller on every chain

Methods (same robot, objects, scenes, milestones and environment steps for all):

    ppo                    classical PPO: one network for the chain, a staged reward written by hand, joint
                           targets, and the code of the active part of the chain in its observation. A new
                           network for every stage.
    multippo               one network per ProtoAction (a repeated ProtoAction has one network), protorewards,
                           all networks new in every stage
    protoaction_multippo   the same networks kept in a library from stage to stage. In a stage only the
                           ProtoAction that is new is trained, the others are frozen. A stage without a new
                           ProtoAction (AGMDWA, AGMDWAG) is first evaluated as it is: at the threshold or
                           above nothing is trained, below it only the repeated ProtoAction is trained.

The adaptive rule. The methods train a stage in steps of "check" environment steps and are evaluated
after each on the stored scenes of the stage. A method has reached the stage when "in_a_row" evaluations
in a row are at "threshold" % or more. The stage ends for every method when "methods_needed" of them have
reached it, or at "cap" steps. The trainings are separate processes; each waits after every evaluation
until the others have written theirs, and all take the same decision from the same records.

A run writes to <folder>/runs/<method>/seed_<n>: state.json (one entry per stage), evaluations.jsonl
(kind "check": after every check; "stage_end": the networks of the stage on more scenes, with sampled and
with mean actions; "earlier": the library on the chains of earlier stages), progress.jsonl, log.txt and
the networks at the end of every stage (stage_<i>_<chain>/<name>.pt).
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from typing import Dict, List, Optional

import torch

from myGym.gpu.experiment import LEARNERS, SINGLE, Library, Records, Tracker, collect, load_experiment
from myGym.gpu.storage import RolloutStorage

STAGES = ("A", "AG", "AGM", "AGMD", "AGMDW", "AGMDWA", "AGMDWAG", "AGMDWAGR", "AGRDW")
CODE = 8                                # numbers of the code of the active part of the chain (classical PPO)
METHODS = {
    "ppo": dict(kind="single", algo="ppo", label="PPO classical"),
    "multippo": dict(kind="scratch", algo="ppo", label="MultiPPO from scratch"),
    "protoaction_multippo": dict(kind="curriculum", algo="ppo", label="MultiPPO ProtoAction"),
}
EXPECTATIONS = [
    "Short chains (A, AG, AGM): all three methods reach 90 %. Classical PPO is among the fastest, as on AGM in the letter.",
    "From AGMD on, MultiPPO ProtoAction needs the fewest steps of the stage, in every stage.",
    "AGMDWA and AGMDWAG: the library is above 90 % before any training, because Approach and Grasp are reused at their second position.",
    "Steps to 90 % grow with the length of the chain for classical PPO and for MultiPPO from scratch, and stay about flat for the library.",
    "Against the claim would speak: MultiPPO from scratch as fast per stage as the library; a reused Approach or Grasp that fails at its "
    "second position; errors of the frozen networks that add up so that the library cannot reach 90 % on the long chains.",
]
#: for the stage added on 30 Dec 2026, written before it was run
EXPECTATION_AGRDW = ("AGRDW (added 30 Dec 2026; a new chain put together from ProtoActions the library already has, with Rotate before Drop "
                     "and Rotate's target on the table): the library is at 90 % before any training, or reaches it within a few evaluations by "
                     "training one network, in fewer steps than the other two methods, which train five networks or one from a random start. "
                     "Against the claim would speak: the library needs as many steps as MultiPPO from scratch.")


# ---- setup -------------------------------------------------------------------------------------------
def prepare(args) -> None:
    from myGym.gpu.envs.composition_task import DEFAULTS, MILESTONES
    from myGym.protoaction.common import load_setup
    out = os.path.abspath(args.out)
    path = os.path.join(out, "setup.json")
    if os.path.exists(path):
        raise SystemExit(f"{path} exists: an experiment is prepared once, before its runs. Use a new folder for other settings.")
    setup = load_setup(args.setup)
    for key in ("path", "steps", "code", "prepared", "curriculum", "handcrafted", "budget_per_task", "rollout_steps", "restart_every", "seeds"):
        setup.pop(key, None)
    setup["name"] = os.path.basename(out)
    setup["held_object_turns"] = "always"
    setup["simulator"]["protorewards"] = "compositionality.json"
    setup["composition"] = dict(DEFAULTS, place_area=list(setup["scene"]["target_area"][:4]))
    setup["milestones"] = dict(MILESTONES)
    iteration = args.worlds * args.rollout
    check = max(1, round(args.check / iteration)) * iteration
    setup["gpu"] = {
        "worlds": args.worlds, "evaluation_worlds": args.evaluation_worlds, "rollout": args.rollout,
        "steps": {"iteration": iteration, "check": check, "cap": max(1, round(args.cap / check)) * check},
        "gamma": 0.99, "lam": 0.95, "seeds": list(args.seeds), "stages": list(args.stages), "methods": list(args.methods),
        "threshold": args.threshold, "in_a_row": 2, "methods_needed": min(2, len(args.methods)), "code": CODE,
        # a stage without a new ProtoAction in which the library is below the threshold: from this stage on (counted from 1) the
        # network of the part where the most unsolved episodes stop is trained; in earlier stages that of the last ProtoAction
        "train_where_stuck": 1,
        "interface": dict(args.interface or []),
        "noise": {"joints": round(math.exp(-0.7), 4), "pose": 0.37},
        "scene_seed": int(setup["evaluation"]["first_scene_seed"]),
        "learners": {"ppo": dict(LEARNERS["ppo"])},
        "prepared": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    setup["preregistration"] = {"written": time.strftime("%Y-%m-%d") + ", before the runs", "plan": "~/code/train_compositionality.md",
                                "expectations": EXPECTATIONS + ([EXPECTATION_AGRDW] if "AGRDW" in args.stages else [])}
    os.makedirs(out, exist_ok=True)
    with open(path, "w") as file:
        json.dump(setup, file, indent=2)
    steps = setup["gpu"]["steps"]
    print(f"Prepared {out}: stages {' -> '.join(args.stages)}, methods {', '.join(args.methods)}, seeds {args.seeds}, "
          f"evaluation every {steps['check']:,d} steps, cap {steps['cap']:,d} steps per stage, threshold {args.threshold} %")


def run_folder(out: str, method: str, seed: int) -> str:
    return os.path.join(out, "runs", method, f"seed_{seed}")


def rng_seed(seed: int, method: str) -> int:
    return 1000 * seed + 10 * sorted(METHODS).index(method)


def make_env(setup: dict, method: str, chain: str, worlds: int, device, seed: int):
    from myGym.gpu.envs.composition_task import CompositionEnv
    single = METHODS[method]["kind"] == "single"
    interface = "joints" if single else (setup["gpu"].get("interface") or None)
    return CompositionEnv(setup, chain, num_envs=worlds, device=device, seed=seed, reward_mode="handcrafted" if single else "protorewards",
                          interface=interface, phase_input=setup["gpu"]["code"] if single else 0)


# ---- evaluation --------------------------------------------------------------------------------------
@torch.no_grad()
def evaluate(env, policy, multi: bool, scene_seed: int, actions: str = "sampled") -> dict:
    """
    One episode per world on the stored scenes of the chain the environment is in (the scenes a fixed seed
    gives), with sampled or mean actions. The random numbers of training are left as they were; the running
    episodes of the environment are given up.
    """
    device, n, parts = env.device, env.num_envs, len(env.chain)
    cpu_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    torch.manual_seed(scene_seed)
    env.fixed_scenes(scene_seed)
    obs = env.reset()
    env.fixed_scenes(None)
    running = torch.ones(n, dtype=torch.bool, device=device)
    sums = {name: torch.zeros((), device=device) for name in ("success", "subgoals", "position_error", "rotation_error_deg", "steps", "return")}
    returns = torch.zeros(n, device=device)
    steps_in = torch.zeros(parts, device=device)
    passed = torch.zeros(parts + 1, device=device)
    for step in range(1, env.max_episode_length + 1):
        steps_in += torch.bincount(obs["stage"][running], minlength=parts)[:parts].float()
        action = policy.act(obs["policy"], obs["owner"] if multi else None, deterministic=(actions == "mean"))[0]
        obs, rewards, dones, extras = env.step(action)
        returns += rewards
        ended = dones & running
        weight = ended.float()
        for name in ("success", "subgoals", "position_error", "rotation_error_deg"):
            sums[name] += (extras["episode"][name] * weight).sum()
        passed += torch.bincount(extras["episode"]["subgoals"][ended].long(), minlength=parts + 1)[:parts + 1].float()
        sums["steps"] += step * weight.sum()
        sums["return"] += (returns * weight).sum()
        running = running & ~dones
        if (step % 16 == 0 or step == env.max_episode_length) and not bool(running.any()):
            break
    torch.set_rng_state(cpu_state)
    if cuda_state is not None:
        torch.cuda.set_rng_state(cuda_state, device)
    return {"chain": env.chain, "actions": actions, "episodes": n, "successes": int(round(float(sums["success"]))),
            "success_rate": 100.0 * float(sums["success"]) / n, "mean_steps": float(sums["steps"]) / n,
            "milestones_passed_pct": 100.0 * float(sums["subgoals"]) / (parts * n),
            # episodes by the number of milestones they passed (the last entry: all of them, the solved episodes)
            "episodes_by_milestones": [int(count) for count in passed.tolist()],
            "mean_reward": float(sums["return"]) / n, "mean_position_error": float(sums["position_error"]) / n,
            "mean_rotation_error_deg": float(sums["rotation_error_deg"]) / n,
            "mean_steps_in_part": (steps_in / n).tolist()}


# ---- the rule that ends a stage ----------------------------------------------------------------------
def read_records(path: str) -> list:
    """The complete lines of a .jsonl file (a line that is being written is left out)."""
    if not os.path.exists(path):
        return []
    records = []
    with open(path) as file:
        for line in file:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return records


def reached(rates: List[float], holds: bool, threshold: float, in_a_row: int) -> Optional[dict]:
    """
    When a method reached the stage: {"first": check of the first evaluation at the threshold, "confirmed":
    check of the last of the `in_a_row` evaluations}, or None. A method that does not train in the stage
    (`holds`) has reached it with its first evaluation.

    :param rates: success rates of the evaluations after check 0 (before any training), 1, 2, ...
    """
    if holds and rates and rates[0] >= threshold:
        return {"first": 0, "confirmed": 0}
    count = 0
    for check, rate in enumerate(rates):
        count = count + 1 if rate >= threshold else 0
        if count >= in_a_row:
            return {"first": check - in_a_row + 1, "confirmed": check}
    return None


def decision(checks: Dict[str, List[dict]], check: int, gpu: dict) -> Optional[dict]:
    """
    Does the stage end after check `check`? None as long as a method's evaluation of that check is missing.

    :param checks: per method the "check" records of the stage, in order
    """
    if any(len(records) <= check for records in checks.values()):
        return None
    when = {method: reached([record["success_rate"] for record in records[:check + 1]], bool(records[0].get("holds")),
                            gpu["threshold"], gpu["in_a_row"]) for method, records in checks.items()}
    done = sum(1 for entry in when.values() if entry is not None)
    at_cap = check * gpu["steps"]["check"] >= gpu["steps"]["cap"]
    return {"end": done >= gpu["methods_needed"] or at_cap, "by": "rule" if done >= gpu["methods_needed"] else ("cap" if at_cap else None),
            "reached": when}


def stage_checks(out: str, method: str, seed: int, stage_index: int) -> List[dict]:
    records = read_records(os.path.join(run_folder(out, method, seed), "evaluations.jsonl"))
    return [record for record in records if record.get("kind") == "check" and record.get("stage_index") == stage_index]


def wait_for_decision(out: str, seed: int, methods: List[str], stage_index: int, check: int, gpu: dict, patience: float = 3 * 3600.0) -> dict:
    """Wait until every method has written its evaluation of this check, then decide."""
    started = time.time()
    while True:
        result = decision({method: stage_checks(out, method, seed, stage_index) for method in methods}, check, gpu)
        if result is not None:
            return result
        for method in methods:
            path = os.path.join(run_folder(out, method, seed), "state.json")
            if os.path.exists(path):
                with open(path) as file:
                    try:
                        status = json.load(file).get("status")
                    except json.JSONDecodeError:
                        status = None
                if status == "failed":
                    raise RuntimeError(f"the training of {method} failed; the methods of a seed train side by side")
        if time.time() - started > patience:
            raise RuntimeError(f"no evaluation of check {check} of stage {stage_index + 1} from every method within {patience / 3600:.0f} h")
        time.sleep(0.5)


def rewind(out: str, method: str, seed: int, from_stage: int) -> None:
    """
    Take a run back to the start of stage `from_stage` (counted from 1), so that this stage and the later ones are
    trained again: their records leave evaluations.jsonl and progress.jsonl, and state.json keeps the earlier stages.
    What is taken out is kept in <run>/before_stage<n>_again/. Does nothing to a run that is already there.
    """
    folder = run_folder(out, method, seed)
    path = os.path.join(folder, "state.json")
    with open(path) as file:
        state = json.load(file)
    kept = state["stages"][:from_stage - 1]
    if len(kept) < from_stage - 1:
        raise ValueError(f"{method} seed {seed} has {len(state['stages'])} finished stages, stage {from_stage} cannot be trained again")
    if state.get("status") == "running" and len(state["stages"]) == from_stage - 1 and state.get("again_from") == from_stage:
        return
    backup = os.path.join(folder, f"before_stage{from_stage}_again")
    number = 2
    while os.path.exists(backup):
        backup, number = os.path.join(folder, f"before_stage{from_stage}_again_{number}"), number + 1
    os.makedirs(backup)
    for name in ("state.json", "evaluations.jsonl", "progress.jsonl", "log.txt"):
        if os.path.exists(os.path.join(folder, name)):
            shutil.copy2(os.path.join(folder, name), os.path.join(backup, name))
    for entry in state["stages"][from_stage - 1:]:
        if os.path.isdir(os.path.join(folder, entry["networks_folder"])):
            shutil.move(os.path.join(folder, entry["networks_folder"]), os.path.join(backup, entry["networks_folder"]))
    for name in os.listdir(folder):                                   # results that were made from the stages taken out
        if name.startswith("pybullet_stage") and int(name[len("pybullet_stage"):].split("_")[0]) >= from_stage:
            shutil.move(os.path.join(folder, name), os.path.join(backup, name))
    dropped_training = 0.0
    for name in ("evaluations.jsonl", "progress.jsonl"):
        records = read_records(os.path.join(folder, name))
        with open(os.path.join(folder, name) + ".tmp", "w") as file:
            for record in records:
                if record.get("stage_index", 0) < from_stage - 1:
                    file.write(json.dumps(record) + "\n")
                elif name == "progress.jsonl" and record.get("fps"):
                    dropped_training += state_steps(out) / record["fps"]
        os.replace(os.path.join(folder, name) + ".tmp", os.path.join(folder, name))
    trained = sum(entry["trained_steps"] for entry in kept)
    state.update(status="running", stages=kept, total_steps=trained, trained_steps=trained, again_from=from_stage,
                 training_seconds=max(0.0, state["training_seconds"] - dropped_training))
    for key in ("finished", "network_steps", "network_updates"):
        state.pop(key, None)
    with open(path + ".tmp", "w") as file:
        json.dump(state, file, indent=1)
    os.replace(path + ".tmp", path)


def state_steps(out: str) -> int:
    return load_experiment(out)["gpu"]["steps"]["check"]


# ---- one training ------------------------------------------------------------------------------------
class Training:
    """One method through all stages."""

    def __init__(self, out: str, method: str, seed: int, device: str = "cuda", alone: bool = False, from_stage: Optional[int] = None,
                 go_on: bool = False):
        """
        :param from_stage: train this stage (counted from 1) and the later ones again, on top of the earlier stages of the run
        :param go_on: go on after the stages the run has finished, with the stages that were added to the setup since
        """
        self.out, self.method, self.seed = out, method, seed
        self.first = (from_stage or 1) - 1
        self.go_on = go_on
        if go_on:
            self.first = stages_finished(out, method, seed)
            if not self.first:
                raise ValueError(f"{method} seed {seed} has no finished stage to go on from")
        self.setup = load_experiment(out)
        self.gpu, self.steps = self.setup["gpu"], self.setup["gpu"]["steps"]
        self.info = METHODS[method]
        self.kind = self.info["kind"]
        self.multi = self.kind != "single"
        self.methods = [method] if alone else list(self.gpu["methods"])
        self.rule = dict(self.gpu, methods_needed=min(self.gpu["methods_needed"], len(self.methods)))
        self.records = Records(run_folder(out, method, seed))
        if self.go_on:
            pass                                                    # the records of the finished stages stay as they are
        elif self.first:
            rewind(out, method, seed, from_stage)
        else:
            self.records.start()
        self.device = torch.device(device)
        value = rng_seed(seed, method) + (500 + self.first if self.first else 0)        # other random numbers than at the first start
        torch.manual_seed(value)
        first = self.gpu["stages"][0]
        self.env = make_env(self.setup, method, first, self.gpu["worlds"], device, value)
        self.eval_env = make_env(self.setup, method, first, self.gpu["evaluation_worlds"], device, value + 1)
        self.tracker = Tracker(self.env)
        self.library = self.new_library()
        self.total_steps = 0
        self.state = {"status": "running", "method": method, "seed": seed, "total_steps": 0, "trained_steps": 0,
                      "started": time.strftime("%Y-%m-%d %H:%M:%S"), "stages": [], "training_seconds": 0.0, "evaluation_seconds": 0.0}
        if self.first:
            self.state = self.records.state()
            self.state["status"] = "running"
            for key in ("finished", "network_steps", "network_updates"):
                self.state.pop(key, None)
            self.total_steps = self.state["total_steps"]
            if self.kind == "curriculum":
                self.library.load(self.records.path(self.state["stages"][-1]["networks_folder"]))
        self.records.write_state(self.state)

    def new_library(self) -> Library:
        return Library(self.info["algo"], self.gpu["learners"][self.info["algo"]], self.device)

    def names(self, env) -> List[str]:
        return list(env.network_names) if self.multi else [SINGLE]

    def scene_seed(self, chain: str) -> int:
        return self.gpu["scene_seed"] + 1000 * STAGES.index(chain) if chain in STAGES else self.gpu["scene_seed"] + 1000 * (len(STAGES) + len(chain))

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
        result = evaluate(env, self.library.policy(self.names(env)), self.multi, self.scene_seed(chain), actions)
        self.state["evaluation_seconds"] += time.perf_counter() - started
        self.records.append("evaluations.jsonl", dict(context, kind=kind, total_steps=self.total_steps, time=time.strftime("%Y-%m-%d %H:%M:%S"), **result))
        return result

    def train(self, names: List[str], frozen: List[str], steps: int, progress: float, context: dict) -> None:
        """Train the networks of the chain the training worlds are in for `steps` environment steps (whole rollouts)."""
        env = self.env
        policy, learner = self.library.policy(names), self.library.learner(names, frozen)
        storage = RolloutStorage(env.num_envs, self.gpu["rollout"], env.num_obs, policy.num_actions, self.device)
        iterations = steps // self.steps["iteration"]
        obs = env.get_observations()
        started = time.perf_counter()
        owned = torch.zeros(len(names), device=self.device)
        statistics = {}
        for _ in range(iterations):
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

    def stage(self, index: int, chain: str) -> None:
        from myGym.gpu.envs.chain_reward import LETTERS
        gpu, steps, log = self.gpu, self.steps, self.records.log
        env = self.env
        env.set_chain(chain)
        env.randomize_episode_starts()
        self.tracker.restart()
        self.tracker.clear()
        if self.kind != "curriculum":
            self.library = self.new_library()
        names = self.names(env)
        known = [name for name in names if name in self.library.networks]
        new = self.add_networks(env)
        context = {"stage": chain, "stage_index": index, "check": 0, "stage_steps": 0}
        entry = {"chain": chain, "networks": names, "new": new, "start_total_steps": self.total_steps}
        # which networks are trained
        if self.kind != "curriculum":
            frozen, holds = [], False
        elif new:
            frozen, holds = known, False
        else:
            frozen, holds = [name for name in names if name != LETTERS[chain[-1]]], None      # decided by the first evaluation
        result = self.evaluate(chain, "probe" if holds is None else "check", dict(context, holds=False, trained=[n for n in names if n not in frozen]))
        if holds is None:
            # a stage without a new ProtoAction: at the threshold the library is left as it is
            holds = result["success_rate"] >= gpu["threshold"]
            if holds:
                frozen = list(names)
            elif gpu.get("train_where_stuck") and index >= gpu["train_where_stuck"] - 1:
                # below it: the network of the part of the chain where the most unsolved episodes stop is trained
                stuck = result["episodes_by_milestones"][:len(chain)]
                frozen = [name for name in names if name != LETTERS[chain[stuck.index(max(stuck))]]]
            self.records.append("evaluations.jsonl", dict(context, kind="check", total_steps=self.total_steps, holds=holds,
                                                          trained=[n for n in names if n not in frozen], time=time.strftime("%Y-%m-%d %H:%M:%S"), **result))
        trained = [name for name in names if name not in frozen]
        entry.update(frozen=frozen, trained=trained, holds=holds, start_success=result["success_rate"])
        log(f"Stage {index + 1}/{len(gpu['stages'])} {chain}: networks {', '.join(names)}; trained: {', '.join(trained) or 'none'}; "
            f"before training {result['success_rate']:.1f} %")
        check = 0
        while True:
            verdict = wait_for_decision(self.out, self.seed, self.methods, index, check, self.rule)
            if verdict["end"]:
                break
            check += 1
            context = dict(context, check=check, stage_steps=check * steps["check"])
            if trained:
                self.train(names, frozen, steps["check"], (check - 1) * steps["check"] / steps["cap"], context)
                self.state["trained_steps"] += steps["check"]
                result = self.evaluate(chain, "check", dict(context, holds=False))
                log(f"{chain} {context['stage_steps']:>11,d} steps: {result['success_rate']:5.1f} %, episodes by milestones passed {result['episodes_by_milestones']}")
            else:
                self.records.append("evaluations.jsonl", dict(context, kind="check", total_steps=self.total_steps, holds=True, not_trained=True,
                                                              time=time.strftime("%Y-%m-%d %H:%M:%S"), **result))
            self.state["total_steps"] = self.total_steps
            self.records.write_state(self.state)
        # the end of the stage: more scenes, sampled and mean actions; the library also on the earlier chains
        own = verdict["reached"][self.method]
        end = {actions: self.evaluate(chain, "stage_end", context, actions, final=True) for actions in ("sampled", "mean")}
        folder = f"stage_{index + 1}_{chain}"
        self.library.save(self.records.path(folder), {"total_steps": self.total_steps, "method": self.method, "stage": chain, "seed": self.seed})
        entry.update(checks=check, steps=check * steps["check"], trained_steps=check * steps["check"] if trained else 0, ended_by=verdict["by"],
                     reached={method: when for method, when in verdict["reached"].items()},
                     steps_to_threshold=None if own is None else own["first"] * steps["check"],
                     end_success={actions: end[actions]["success_rate"] for actions in end},
                     end_episodes_by_milestones=end["sampled"]["episodes_by_milestones"],
                     end_mean_steps_in_part=end["sampled"]["mean_steps_in_part"], end_mean_steps=end["sampled"]["mean_steps"], networks_folder=folder)
        if self.kind == "curriculum":
            earlier = {}
            for before in gpu["stages"][:index]:
                earlier[before] = self.evaluate(before, "earlier", context)["success_rate"]
            entry["earlier"] = earlier
        self.state["stages"].append(entry)
        self.state["total_steps"] = self.total_steps
        self.records.write_state(self.state)
        log(f"Stage {chain} ended after {entry['steps']:,d} steps by {verdict['by']}: {end['sampled']['success_rate']:.1f} % "
            f"(mean actions {end['mean']['success_rate']:.1f} %); reached {gpu['threshold']} %: "
            + ", ".join(f"{m} {'-' if w is None else format(w['first'] * steps['check'], ',d')}" for m, w in verdict["reached"].items())
            + (f"; earlier chains: {', '.join(f'{c} {r:.1f} %' for c, r in entry['earlier'].items())}" if entry.get("earlier") else ""))

    def run(self) -> None:
        stages = self.gpu["stages"]
        if self.go_on:
            self.records.log(f"Going on after {self.first} finished stages with {' -> '.join(stages[self.first:])}")
        elif self.first:
            self.records.log(f"Stage {self.first + 1} ({stages[self.first]}) and later are trained again, cap {self.steps['cap']:,d} per stage")
        self.records.log(f"Start: {self.method}, seed {self.seed}, stages {' -> '.join(stages)}, with {', '.join(self.methods)}; evaluation every "
                         f"{self.steps['check']:,d} steps, cap {self.steps['cap']:,d} per stage")
        try:
            for index, chain in enumerate(stages):
                if index >= self.first:
                    self.stage(index, chain)
        except BaseException:
            self.state["status"] = "failed"
            self.records.write_state(self.state)
            raise
        self.state.update(status="done", finished=time.strftime("%Y-%m-%d %H:%M:%S"), network_steps=dict(self.library.steps),
                          network_updates=dict(self.library.updates))
        self.records.write_state(self.state)
        self.records.log(f"Done: training {self.state['training_seconds']:.0f} s, evaluation {self.state['evaluation_seconds']:.0f} s")


def run_one(args) -> None:
    Training(os.path.abspath(args.out), args.method, args.seed, args.device, alone=args.alone, from_stage=args.from_stage, go_on=args.go_on).run()


def is_done(out: str, method: str, seed: int) -> bool:
    path = os.path.join(run_folder(out, method, seed), "state.json")
    if not os.path.exists(path):
        return False
    with open(path) as file:
        return json.load(file).get("status") == "done"


def stages_finished(out: str, method: str, seed: int) -> int:
    path = os.path.join(run_folder(out, method, seed), "state.json")
    if not os.path.exists(path):
        return 0
    with open(path) as file:
        return len(json.load(file).get("stages", []))


def launch(args) -> None:
    """Seed by seed: all methods of the seed at once, because the rule that ends a stage needs them side by side."""
    out = os.path.abspath(args.out)
    gpu = load_experiment(out)["gpu"]
    environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    started = time.time()
    for seed in args.seeds or gpu["seeds"]:
        finished = [stages_finished(out, method, seed) for method in gpu["methods"]]
        done = all(is_done(out, method, seed) for method in gpu["methods"])
        # every method is done with the same stages, and the setup has more since: go on with those
        go_on = done and not args.from_stage and len(set(finished)) == 1 and 0 < finished[0] < len(gpu["stages"])
        if done and not args.from_stage and not go_on:
            print(f"seed {seed} is done", flush=True)
            continue
        running = []
        for method in gpu["methods"]:
            folder = run_folder(out, method, seed)
            os.makedirs(folder, exist_ok=True)
            if go_on:
                continue
            if args.from_stage:
                rewind(out, method, seed, args.from_stage)                   # before any training starts: they read each other's records
                continue
            for name in ("state.json", "evaluations.jsonl"):                 # the records the other methods wait for
                if os.path.exists(os.path.join(folder, name)):
                    os.remove(os.path.join(folder, name))
        for method in gpu["methods"]:
            log = open(os.path.join(run_folder(out, method, seed), "out.txt"), "a" if args.from_stage or go_on else "w")
            command = [sys.executable, "-m", "myGym.gpu.compositionality", "run", "--out", out, "--method", method, "--seed", str(seed), "--device", args.device]
            if args.from_stage:
                command += ["--from-stage", str(args.from_stage)]
            if go_on:
                command += ["--go-on"]
            running.append((subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=environment), method, log))
        print(f"{time.strftime('%H:%M:%S')} seed {seed}: {len(running)} trainings started"
              + (f", going on after stage {finished[0]}" if go_on else ""), flush=True)
        failed = []
        while any(process.poll() is None for process, _, _ in running):
            for process, method, _ in running:
                if process.poll() not in (None, 0) and method not in failed:
                    failed.append(method)
                    print(f"{time.strftime('%H:%M:%S')} FAILED (exit code {process.returncode}): {method} seed {seed}; stopping the others", flush=True)
                    for other, _, _ in running:
                        if other.poll() is None:
                            other.terminate()
            time.sleep(2)
        for process, method, log in running:
            log.close()
            if process.returncode != 0 and method not in failed:
                failed.append(method)
        if failed:
            print(f"seed {seed} failed: {failed}", flush=True)
            sys.exit(1)
        print(f"{time.strftime('%H:%M:%S')} seed {seed} done ({(time.time() - started) / 60:.0f} min)", flush=True)


def scripted(args) -> None:
    """A hand-written controller on the stored scenes of every stage: can the chains be solved as they are set up?"""
    out = os.path.abspath(args.out)
    setup = load_experiment(out)
    gpu = setup["gpu"]
    from myGym.gpu.envs.composition_task import CompositionEnv
    env = CompositionEnv(setup, gpu["stages"][0], num_envs=gpu["evaluation_worlds"], device=args.device, seed=0, interface="pose")
    results = []
    for chain in gpu["stages"]:
        env.set_chain(chain)
        env.fixed_scenes(gpu["scene_seed"] + 1000 * STAGES.index(chain) if chain in STAGES else gpu["scene_seed"] + 1000 * (len(STAGES) + len(chain)))
        env.reset()
        env.fixed_scenes(None)
        n, parts = env.num_envs, len(chain)
        running = torch.ones(n, dtype=torch.bool, device=env.device)
        success, steps = torch.zeros((), device=env.device), torch.zeros((), device=env.device)
        passed = torch.zeros(parts + 1, device=env.device)
        for step in range(1, env.max_episode_length + 1):
            _, _, dones, extras = env.step(env.scripted_actions())
            ended = dones & running
            success += (extras["episode"]["success"] * ended).sum()
            steps += step * ended.sum()
            passed += torch.bincount(extras["episode"]["subgoals"][ended].long(), minlength=parts + 1).float()
            running &= ~dones
            if not bool(running.any()):
                break
        beyond = n - passed[0]
        results.append({"chain": chain, "episodes": n, "success_rate": 100.0 * float(success) / n,
                        "success_rate_after_first_approach": 100.0 * float(success) / max(float(beyond), 1.0),
                        "episodes_by_milestones": [int(v) for v in passed.tolist()], "mean_steps": float(steps) / n})
        print(f"{chain:9s} {results[-1]['success_rate']:5.1f} % solved ({results[-1]['success_rate_after_first_approach']:5.1f} % of the scenes "
              f"where the first approach passed), episodes by milestones passed {results[-1]['episodes_by_milestones']}", flush=True)
    with open(os.path.join(out, "scripted.json"), "w") as file:
        json.dump({"controller": "CompositionEnv.scripted_actions: pose steps straight to the object, the target or the start", "results": results}, file, indent=1)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("prepare", help="write the setup of an experiment")
    p.add_argument("--out", required=True)
    p.add_argument("--setup", default=None, help="base setup (default: configs/protoaction_experiment.json)")
    p.add_argument("--stages", nargs="+", default=list(STAGES))
    p.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    p.add_argument("--seeds", type=int, nargs="+", default=[1])
    p.add_argument("--worlds", type=int, default=4096)
    p.add_argument("--evaluation-worlds", type=int, default=1024)
    p.add_argument("--rollout", type=int, default=24)
    p.add_argument("--check", type=int, default=1_966_080, help="environment steps between two evaluations")
    p.add_argument("--cap", type=int, default=78_643_200, help="most environment steps of a stage")
    p.add_argument("--threshold", type=float, default=90.0)
    p.add_argument("--interface", nargs=2, action="append", metavar=("LETTER", "KIND"),
                   help="what a ProtoAction's network commands in the multi-network methods, e.g. --interface D pose "
                        "(default: joint targets, and pose steps for R)")
    p.set_defaults(function=prepare)
    p = commands.add_parser("run", help="one method through all stages")
    p.add_argument("--out", required=True)
    p.add_argument("--method", required=True, choices=list(METHODS))
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--alone", action="store_true", help="do not wait for the other methods: the stage ends when this one has reached it")
    p.add_argument("--from-stage", type=int, default=None, help="train this stage (counted from 1) and the later ones again, keeping the earlier ones")
    p.add_argument("--go-on", action="store_true", help="go on after the finished stages of the run with the stages added to the setup since")
    p.set_defaults(function=run_one)
    p = commands.add_parser("launch", help="all methods of every seed, side by side")
    p.add_argument("--out", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--from-stage", type=int, default=None, help="with --seeds: train this stage (counted from 1) and the later ones of these "
                                                                "seeds again, keeping the earlier ones (e.g. after the cap was raised)")
    p.set_defaults(function=launch)
    p = commands.add_parser("scripted", help="a hand-written controller on the stored scenes of every stage")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda")
    p.set_defaults(function=scripted)
    args = parser.parse_args(argv)
    args.function(args)


if __name__ == "__main__":
    main()
