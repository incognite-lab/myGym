"""
The ProtoAction experiment (myGym/protoaction) on the GPU: the same scene, tasks, goal test and rules,
trained in thousands of worlds at once with the runner of myGym/gpu.

    python -m myGym.gpu.experiment prepare --out <folder> [--budget 40000000] [--worlds 8192]
    python -m myGym.gpu.experiment run     --out <folder> --method multippo --task AGM --seed 1
    python -m myGym.gpu.experiment launch  --out <folder> [--jobs 3] [--methods ...] [--tasks ...] [--seeds ...]
    python -m myGym.gpu.experiment exchange --out <folder>      networks of separate runs put together (after the runs)

Methods (same robot, objects, tasks and number of environment steps for all):

    ppo, acktr                  one network per task, the hand-written reward, joint targets (33 numbers)
    ppo_pose, acktr_pose        the same with pose steps and the way to the goal (9 numbers out, 54 in)
    multippo, multiacktr        one network per ProtoAction, protorewards, all trained from scratch on the task
    protoaction_multippo,       one network per ProtoAction, trained by the curriculum A -> AG -> AGM -> AGR -> AGMR
    protoaction_multiacktr      and reused: a stage is left when its chain succeeds in 80 % of the stored scenes
                                at two checks in a row, the unused steps move on; in AGR and AGMR only the new
                                (last) network is trained

In the multi-network methods approach, grasp and move command joint targets and rotate commands pose
steps (see envs/protoaction_task.py).

The rules of the comparison, as in the PyBullet experiment: every environment step counts (in a
curriculum run also the steps of networks that are not trained); success is the goal test of the
setup, apart from the reward and the same for every method; every evaluation uses the same stored
scenes (one per world, drawn from a fixed seed per task) and sampled actions; networks are stored and
evaluated at fixed step counts, no "best" model is picked; `prepare` writes the setup with all step
counts before any run.

A run writes to <folder>/runs/<method>/<task or "curriculum">/seed_<n>: state.json, evaluations.jsonl
(one line per evaluation), progress.jsonl (training statistics), log.txt and the networks at every
evaluation point (networks/steps_<n>/<name>.pt) and at the end (final/).
"""
import argparse
import copy
import json
import math
import os
import subprocess
import sys
import time
from typing import Dict, List, Optional

import torch

from myGym.gpu import checkpoint
from myGym.gpu.algos import ACKTR_PRESETS, ALGORITHMS, PPO_PRESETS, MultiAlgorithm, MultiPolicy
from myGym.gpu.networks import ActorCritic
from myGym.gpu.storage import RolloutStorage

TASKS = ("AGM", "AGR", "AGMR")
STAGES = ("A", "AG", "AGM", "AGR", "AGMR")
SINGLE = "policy"
METHODS = {
    "ppo": dict(kind="single", algo="ppo", interface="joints", label="PPO classical"),
    "ppo_pose": dict(kind="single", algo="ppo", interface="pose", label="PPO classical, pose steps"),
    "acktr": dict(kind="single", algo="acktr", interface="joints", label="ACKTR classical"),
    "acktr_pose": dict(kind="single", algo="acktr", interface="pose", label="ACKTR classical, pose steps"),
    "multippo": dict(kind="scratch", algo="ppo", label="MultiPPO from scratch"),
    "multiacktr": dict(kind="scratch", algo="acktr", label="MultiACKTR from scratch"),
    "protoaction_multippo": dict(kind="curriculum", algo="ppo", label="MultiPPO ProtoAction"),
    "protoaction_multiacktr": dict(kind="curriculum", algo="acktr", label="MultiACKTR ProtoAction"),
}
#: learner settings: the "parallel" presets of the runner with the changes train_gpu.py makes for the GPU simulator
#: (no entropy bonus: the rewards of a step are of the order of 0.001)
LEARNERS = {
    "ppo": dict({k: v for k, v in PPO_PRESETS["parallel"].items() if k != "num_steps"}, entropy_coef=0.0),
    "acktr": dict(ACKTR_PRESETS["parallel"], entropy_coef=0.0),
}
NETWORK = dict(hidden=(64, 64), activation="tanh")


# ---- setup -------------------------------------------------------------------------------------------
def plan_steps(budget: int, worlds: int, rollout: int, dense: int = 10, sparse: int = 8) -> dict:
    """
    Step counts of the experiment as whole rollouts of all worlds. A task budget holds 40 stage checks.
    Evaluations follow the steps of a stage (for a single-task run: of the run): at every check for the
    first `dense` checks, where the curves move, and at every `sparse`-th check afterwards.
    """
    iteration = worlds * rollout
    check = max(1, round(budget / 40 / iteration)) * iteration
    budget = 40 * check
    shares = {"A": 8 * check, "AG": 12 * check, "AGM": 20 * check, "AGR": budget, "AGMR": budget}
    return {"iteration": iteration, "check": check, "every": check, "dense_until": dense * check, "sparse_every": sparse * check,
            "budget": budget, "shares": shares, "total": sum(shares.values())}


def evaluation_grid(steps: dict) -> str:
    if "dense_until" not in steps:
        return f"evaluation every {steps['every']:,d}"
    return f"evaluation every {steps['check']:,d} for the first {steps['dense_until']:,d} steps of a stage, then every {steps['sparse_every']:,d}"


def evaluation_point(steps: dict, stage_steps: int) -> bool:
    """Is an evaluation due after this many steps of the stage (of the run, for a single task)?"""
    if "dense_until" not in steps:
        return stage_steps % steps["every"] == 0
    return stage_steps % steps["check"] == 0 and (stage_steps <= steps["dense_until"] or stage_steps % steps["sparse_every"] == 0)


def prepare(args) -> None:
    from myGym.protoaction.common import load_setup
    out = os.path.abspath(args.out)
    path = os.path.join(out, "setup.json")
    if os.path.exists(path):
        raise SystemExit(f"{path} exists: an experiment is prepared once, before its runs. Use a new folder for other settings.")
    setup = load_setup(args.setup)
    # what belongs to the PyBullet run the setup may come from is kept apart
    source = {key: setup.pop(key) for key in ("path", "steps", "code", "prepared") if key in setup}
    setup["source"] = {"setup_file": source.get("path"), "prepared": source.get("prepared"), "steps": source.get("steps"), "code": source.get("code")}
    setup["gpu"] = {
        "worlds": args.worlds, "evaluation_worlds": args.evaluation_worlds, "rollout": args.rollout, "steps": plan_steps(args.budget, args.worlds, args.rollout, args.dense, args.sparse),
        "gamma": 0.99, "lam": 0.95,
        "seeds": list(args.seeds), "tasks": list(TASKS), "stages": list(STAGES), "methods": list(args.methods),
        # in the stages that compose trained ProtoActions with a new one only the new network is trained
        "frozen": {"AGR": ["approach", "grasp"], "AGMR": ["approach", "grasp", "move"]},
        "leave_at_success": 80.0, "checks_in_a_row": 2,
        # the standard deviation the networks start with: joint targets on the action range -1 ... 1, pose steps
        "noise": {"joints": round(math.exp(-0.7), 4), "pose": 0.37},
        "scene_seed": int(setup["evaluation"]["first_scene_seed"]),
        "learners": {name: dict(settings) for name, settings in LEARNERS.items()},
        "prepared": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    os.makedirs(out, exist_ok=True)
    with open(path, "w") as file:
        json.dump(setup, file, indent=2)
    steps = setup["gpu"]["steps"]
    print(f"Prepared {out}: {steps['budget']:,d} steps per task, {evaluation_grid(steps)}, stage check every "
          f"{steps['check']:,d}, curriculum {steps['total']:,d} steps with shares {steps['shares']}")


def load_experiment(out: str) -> dict:
    with open(os.path.join(out, "setup.json")) as file:
        return json.load(file)


def run_folder(out: str, method: str, task: Optional[str], seed: int) -> str:
    return os.path.join(out, "runs", method, task or "curriculum", f"seed_{seed}")


def rng_seed(seed: int, method: str, task: Optional[str]) -> int:
    """A different random stream for every run."""
    return 1000 * seed + 10 * sorted(METHODS).index(method) + (TASKS.index(task) + 1 if task else 0)


# ---- networks ----------------------------------------------------------------------------------------
class Library:
    """One network with its learner per name (a ProtoAction, or "policy" for a single network)."""

    def __init__(self, algo: str, settings: dict, device):
        self.algo, self.settings, self.device = algo, settings, device
        self.networks: Dict[str, ActorCritic] = {}
        self.learners: Dict[str, object] = {}
        self.updates: Dict[str, int] = {}          # how often each network was trained
        self.steps: Dict[str, int] = {}            # environment steps in which each network acted while it was trained

    def add(self, name: str, shape, noise: float) -> None:
        network = ActorCritic(shape[0], shape[1], NETWORK["hidden"], NETWORK["activation"], math.log(noise)).to(self.device)
        self.networks[name] = network
        self.learners[name] = ALGORITHMS[self.algo](network, **self.settings)
        self.updates[name], self.steps[name] = 0, 0

    def policy(self, names: List[str]) -> MultiPolicy:
        return MultiPolicy([self.networks[name] for name in names]).to(self.device)

    def learner(self, names: List[str], frozen: List[str]) -> MultiAlgorithm:
        return MultiAlgorithm([self.learners[name] for name in names], frozen=[i for i, name in enumerate(names) if name in frozen])

    def version(self, names: List[str]) -> tuple:
        return tuple(self.updates[name] for name in names)

    def save(self, folder: str, extra: dict) -> None:
        for name, network in self.networks.items():
            checkpoint.save_network(os.path.join(folder, f"{name}.pt"), network,
                                    extra=dict(extra, network=name, algo=self.algo, updates=self.updates[name], steps=self.steps[name]))


    def load(self, folder: str) -> None:
        """Take every network stored in a folder by save(), each with a new learner (the optimizer's state is not stored)."""
        for file in sorted(os.listdir(folder)):
            if file.endswith(".pt"):
                network, _, extra = checkpoint.load_network(os.path.join(folder, file), self.device)
                name = file[:-3]
                self.networks[name] = network
                self.learners[name] = ALGORITHMS[self.algo](network, **self.settings)
                self.updates[name], self.steps[name] = int(extra.get("updates", 0)), int(extra.get("steps", 0))


def load_networks(folder: str, names: List[str], device) -> MultiPolicy:
    """The stored networks of a folder as a policy for the chain with these network names."""
    return MultiPolicy([checkpoint.load_network(os.path.join(folder, f"{name}.pt"), device)[0] for name in names]).to(device)


# ---- collecting and evaluating -----------------------------------------------------------------------
class Tracker:
    """Statistics of the training episodes that ended since the last report."""

    def __init__(self, env):
        self.returns = torch.zeros(env.num_envs, device=env.device)
        self.lengths = torch.zeros(env.num_envs, device=env.device)
        self.clear()

    def clear(self) -> None:
        self.sums, self.episodes = {}, 0.0

    def restart(self) -> None:
        self.returns.zero_()
        self.lengths.zero_()

    def add(self, rewards, dones, extras) -> None:
        self.returns += rewards
        self.lengths += 1
        ended = dones.float()
        entries = {"return": self.returns, "length": self.lengths}
        entries.update({name: values.float() for name, values in extras["episode"].items()})
        for name, values in entries.items():
            self.sums[name] = self.sums.get(name, 0) + (values * ended).sum()
        self.episodes = self.episodes + ended.sum()
        self.returns *= 1 - ended
        self.lengths *= 1 - ended

    def report(self) -> dict:
        episodes = float(self.episodes)
        record = {"episodes": int(episodes)}
        if episodes > 0:
            record.update({f"ep_{name}": float(total) / episodes for name, total in self.sums.items()})
        self.clear()
        return record


@torch.no_grad()
def collect(env, policy: MultiPolicy, storage: RolloutStorage, obs: dict, multi: bool, gamma: float, lam: float, tracker: Tracker) -> dict:
    """Fill the storage with its number of steps of every world (as OnPolicyRunner.collect); returns the next observation."""
    owner_of = (lambda o: o["owner"]) if multi else (lambda o: None)
    storage.clear()
    for _ in range(storage.num_steps):
        policy_obs, owner = obs["policy"], owner_of(obs)
        actions, log_prob, value, mean, std = policy.act(policy_obs, owner)
        next_obs, rewards, dones, extras = env.step(actions)
        tracker.add(rewards, dones, extras)
        # an episode cut by the step limit goes on in principle: add the value of what follows
        final = extras["final_obs"]
        rewards = rewards + gamma * policy.values(final["policy"], owner_of(final)) * extras["time_outs"].float()
        storage.add(policy_obs, actions, rewards, dones.float(), value, log_prob, mean, std, 0 if owner is None else owner)
        obs = next_obs
    storage.compute_returns(policy.values(obs["policy"], owner_of(obs)), gamma, lam)
    return obs


@torch.no_grad()
def evaluate(env, policy: MultiPolicy, chain: str, multi: bool, scene_seed: int, actions: str = "sampled",
             stop_at: Optional[float] = None) -> dict:
    """
    One episode per world on the stored scenes of the chain (the scenes a fixed seed gives), with sampled
    or mean actions. The random numbers of training are left as they were. The environment has to be in
    the chain already; its running episodes are given up (a run evaluates in worlds of its own).

    :param stop_at: a success rate in %. The evaluation stops as soon as that rate is reached (used for the
        stage checks of the curriculum, where only "reached or not" matters); the result then has "complete": False
    """
    device, n = env.device, env.num_envs
    cpu_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    torch.manual_seed(scene_seed)
    env.fixed_scenes(scene_seed)
    obs = env.reset()
    env.fixed_scenes(None)
    running = torch.ones(n, dtype=torch.bool, device=device)
    sums = {name: torch.zeros((), device=device) for name in ("success", "subgoals", "position_error", "rotation_error_deg", "steps", "return")}
    returns = torch.zeros(n, device=device)
    steps_in = torch.zeros(len(env.network_names), device=device)
    complete = True
    for step in range(1, env.max_episode_length + 1):
        owner = obs["owner"]
        steps_in += torch.bincount(owner[running], minlength=steps_in.numel())[:steps_in.numel()].float()
        action = policy.act(obs["policy"], owner if multi else None, deterministic=(actions == "mean"))[0]
        obs, rewards, dones, extras = env.step(action)
        returns += rewards
        ended = (dones & running).float()
        for name in ("success", "subgoals", "position_error", "rotation_error_deg"):
            sums[name] += (extras["episode"][name] * ended).sum()
        sums["steps"] += step * ended.sum()
        sums["return"] += (returns * ended).sum()
        running = running & ~dones
        if step % 16 == 0 or step == env.max_episode_length:
            if not bool(running.any()):
                break
            if stop_at is not None and 100.0 * float(sums["success"]) / n >= stop_at:
                complete = False
                break
    torch.set_rng_state(cpu_state)
    if cuda_state is not None:
        torch.cuda.set_rng_state(cuda_state, device)
    networks = len(env.network_names)
    result = {"chain": chain, "actions": actions, "episodes": n, "successes": int(round(float(sums["success"]))),
              "success_rate": 100.0 * float(sums["success"]) / n, "complete": complete}
    if complete:
        result.update({"mean_steps": float(sums["steps"]) / n, "primitives_finished_pct": 100.0 * float(sums["subgoals"]) / (networks * n),
                       "mean_reward": float(sums["return"]) / n, "mean_position_error": float(sums["position_error"]) / n,
                       "mean_rotation_error_deg": float(sums["rotation_error_deg"]) / n,
                       "mean_steps_in_primitive": (steps_in / n).tolist()})
    return result


# ---- one run -----------------------------------------------------------------------------------------
class Records:
    def __init__(self, folder: str):
        self.folder = folder
        os.makedirs(folder, exist_ok=True)

    def path(self, name: str) -> str:
        return os.path.join(self.folder, name)

    def log(self, message: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {message}"
        print(line, flush=True)
        with open(self.path("log.txt"), "a") as file:
            file.write(line + "\n")

    def append(self, name: str, record: dict) -> None:
        with open(self.path(name), "a") as file:
            file.write(json.dumps(record) + "\n")

    def state(self) -> Optional[dict]:
        if not os.path.exists(self.path("state.json")):
            return None
        with open(self.path("state.json")) as file:
            return json.load(file)

    def write_state(self, state: dict) -> None:
        with open(self.path("state.json") + ".tmp", "w") as file:
            json.dump(state, file, indent=1)
        os.replace(self.path("state.json") + ".tmp", self.path("state.json"))

    def start(self) -> None:
        for name in ("evaluations.jsonl", "progress.jsonl", "log.txt"):
            if os.path.exists(self.path(name)):
                os.remove(self.path(name))


class Run:
    """What the single-task runs and the curriculum share: environment, networks, training of a chain, evaluations."""

    def __init__(self, out: str, method: str, task: Optional[str], seed: int, device: str = "cuda"):
        from myGym.gpu.envs.protoaction_task import ProtoActionEnv
        self.setup = load_experiment(out)
        self.gpu, self.steps = self.setup["gpu"], self.setup["gpu"]["steps"]
        self.method, self.task, self.seed = method, task, seed
        self.info = METHODS[method]
        self.multi = self.info["kind"] != "single"
        self.records = Records(run_folder(out, method, task, seed))
        self.records.start()
        self.device = torch.device(device)
        value = rng_seed(seed, method, task)
        torch.manual_seed(value)
        self.reward_mode = "protorewards" if self.multi else "handcrafted"
        self.interface = None if self.multi else self.info["interface"]
        first = task or self.gpu["stages"][0]
        self.env = ProtoActionEnv(self.setup, first, num_envs=self.gpu["worlds"], device=device, seed=value,
                                  reward_mode=self.reward_mode, interface=self.interface)
        # evaluations have worlds of their own, so that the episodes of training go on undisturbed
        self.eval_env = ProtoActionEnv(self.setup, first, num_envs=self.gpu.get("evaluation_worlds", self.gpu["worlds"]), device=device,
                                       seed=value + 1, reward_mode=self.reward_mode, interface=self.interface)
        self._chain = None                                     # the chain the training worlds are in
        self.library = Library(self.info["algo"], self.gpu["learners"][self.info["algo"]], self.device)
        self.tracker = Tracker(self.env)
        self.state = {"status": "running", "method": method, "task": task, "seed": seed, "total_steps": 0,
                      "started": time.strftime("%Y-%m-%d %H:%M:%S"), "stages": [], "training_seconds": 0.0, "evaluation_seconds": 0.0}
        self.total_steps = 0
        self._cache = {}

    # -- names and networks of a chain
    def names(self, chain: str) -> List[str]:
        from myGym.gpu.envs.chain_reward import LETTERS
        return [LETTERS[letter] for letter in chain] if self.multi else [SINGLE]

    def _networks_for(self, env, chain: str) -> None:
        """Create the networks of the chain that do not exist yet (the environment is in the chain)."""
        shapes = env.network_shapes if self.multi else [env.single_shape()]
        kinds = env.interfaces if self.multi else [env.interfaces[0]]
        for name, shape, kind in zip(self.names(chain), shapes, kinds):
            if name not in self.library.networks:
                self.library.add(name, shape, self.gpu["noise"][kind])

    def enter(self, chain: str) -> None:
        """
        Put the training worlds into the chain and create the networks it needs and that do not exist yet.
        Worlds that are in the chain already go on with their episodes.
        """
        if chain != self._chain:
            self.env.set_chain(chain, self.reward_mode, self.interface)
            self.env.randomize_episode_starts()
            self.tracker.restart()
            self._chain = chain
        self._networks_for(self.env, chain)

    def scene_seed(self, chain: str) -> int:
        known = list(self.gpu["stages"]) + [task for task in self.gpu["tasks"] if task not in self.gpu["stages"]]
        return self.gpu["scene_seed"] + 1000 * known.index(chain)

    # -- evaluation
    def evaluate_chain(self, chain: str, kind: str, context: dict, actions: str = "sampled", stop_at: Optional[float] = None) -> dict:
        """
        Evaluate the current networks on the stored scenes of a chain; the same networks are not evaluated twice.
        The final evaluation (kind "final") uses the worlds of training, which is over by then: more scenes.
        """
        names = self.names(chain)
        final = kind == "final"
        key = (chain, actions, final, self.library.version(names) if all(name in self.library.networks for name in names) else None)
        started = time.perf_counter()
        if key in self._cache and stop_at is None:
            result = dict(self._cache[key])
        else:
            env = self.env if final else self.eval_env
            env.set_chain(chain, self.reward_mode, self.interface)
            if final:
                self._chain = None                             # the training worlds have been taken
            self._networks_for(env, chain)
            result = evaluate(env, self.library.policy(names), chain, self.multi, self.scene_seed(chain), actions, stop_at)
            if result["complete"]:
                self._cache = {k: v for k, v in self._cache.items() if k[:3] != key[:3]}
                self._cache[key] = dict(result)
        self.state["evaluation_seconds"] += time.perf_counter() - started
        record = dict(context, kind=kind, total_steps=self.total_steps, time=time.strftime("%Y-%m-%d %H:%M:%S"), **result)
        self.records.append("evaluations.jsonl", record)
        return result

    def save(self, folder: str) -> None:
        self.library.save(self.records.path(folder), {"total_steps": self.total_steps, "method": self.method, "task": self.task, "seed": self.seed})

    # -- training
    def train(self, chain: str, steps: int, frozen: List[str], progress_start: float, progress_end: float, context: dict) -> None:
        """
        Train the networks of the chain for `steps` environment steps (whole rollouts).

        :param progress_start, progress_end: the share of the training (of the stage) that is done before and after
            these steps; the learning-rate schedules of the learners run along it
        """
        names = self.names(chain)
        self.enter(chain)
        env = self.env
        policy, learner = self.library.policy(names), self.library.learner(names, frozen)
        storage = RolloutStorage(env.num_envs, self.gpu["rollout"], env.num_obs, policy.num_actions, self.device)
        iterations = steps // self.steps["iteration"]
        obs = env.get_observations()
        started = time.perf_counter()
        owned = torch.zeros(len(names), device=self.device)
        statistics = {}
        for i in range(iterations):
            obs = collect(env, policy, storage, obs, self.multi, self.gpu["gamma"], self.gpu["lam"], self.tracker)
            progress = progress_start + (progress_end - progress_start) * i / iterations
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
        record = dict(context, total_steps=self.total_steps, chain=chain, fps=round(steps / max(elapsed, 1e-9)), **self.tracker.report())
        record["acted"] = {name: int(count) for name, count in zip(names, owned.tolist())}
        for k, numbers in statistics.items():
            record[names[k]] = {key: (float(value) if value is not None else None) for key, value in numbers.items()}
            record[names[k]]["std"] = float(self.library.networks[names[k]].log_std.detach().exp().mean())
        self.records.append("progress.jsonl", record)
        self.state["total_steps"] = self.total_steps

    def finish(self, tasks: List[str], context: dict) -> None:
        """The final networks: stored, and evaluated on every task with sampled and with mean actions."""
        self.save("final")
        results = {}
        for task in tasks:
            results[task] = {actions: self.evaluate_chain(task, "final", context, actions)["success_rate"] for actions in ("sampled", "mean")}
        self.state.update(status="done", final=results, finished=time.strftime("%Y-%m-%d %H:%M:%S"),
                          network_steps=dict(self.library.steps), network_updates=dict(self.library.updates))
        self.records.write_state(self.state)
        self.records.log("Done: " + "; ".join(f"{task} {r['sampled']:.1f} % (mean actions {r['mean']:.1f} %)" for task, r in results.items())
                         + f"; training {self.state['training_seconds']:.0f} s, evaluation {self.state['evaluation_seconds']:.0f} s")


def train_single_task(run: Run) -> None:
    """One task for the budget of a task: the classical baselines and the multi-network methods from scratch."""
    steps, task = run.steps, run.task
    run.records.log(f"Start: {run.method} on {task}, seed {run.seed}, {steps['budget']:,d} steps, {evaluation_grid(steps)}")
    run.records.write_state(run.state)
    context = {"stage": task}
    result = run.evaluate_chain(task, "evaluation", context)
    while run.total_steps < steps["budget"]:
        before = run.total_steps
        run.train(task, steps["check"], [], before / steps["budget"], (before + steps["check"]) / steps["budget"], context)
        if evaluation_point(steps, run.total_steps):
            run.save(f"networks/steps_{run.total_steps}")
            result = run.evaluate_chain(task, "evaluation", context)
            run.records.log(f"{run.total_steps:>11,d} steps: {task} {result['success_rate']:.1f} %, "
                            f"{result['primitives_finished_pct']:.0f} % of the ProtoActions finished")
            run.records.write_state(run.state)
    run.finish([task], context)


def train_curriculum(run: Run) -> None:
    """The ProtoAction method: one budget for all stages, one step count."""
    gpu, steps, stages, tasks = run.gpu, run.steps, run.gpu["stages"], run.gpu["tasks"]
    records, state = run.records, run.state
    records.log(f"Start: {run.method}, seed {run.seed}, stages {' -> '.join(stages)}, {steps['total']:,d} steps, "
                f"stage check every {steps['check']:,d}, {evaluation_grid(steps)}")
    for chain in dict.fromkeys(list(stages) + list(tasks)):      # every network exists from the start, untrained
        run.enter(chain)
    carried = 0

    def evaluate_tasks(kind: str, context: dict, only_trained: bool = False) -> dict:
        """
        The tasks on their stored scenes. With only_trained, a task with a network that has had no training
        yet is left out: between the ends of the stages (where every task is evaluated) it has nothing to show.
        """
        chosen = [task for task in tasks if not only_trained or all(run.library.steps[name] > 0 for name in run.names(task))]
        results = {task: run.evaluate_chain(task, kind, context) for task in chosen}
        records.log(f"{run.total_steps:>11,d} steps ({context['stage']} {context['stage_steps']:,d}, {kind}): "
                    + ("; ".join(f"{task} {results[task]['success_rate']:.1f} %" for task in chosen) or "no task has all its networks trained yet"))
        return results

    for index, chain in enumerate(stages):
        last = index == len(stages) - 1
        budget = steps["total"] - run.total_steps if last else steps["shares"][chain] + carried
        frozen = list(gpu["frozen"].get(chain, []))
        stage = {"chain": chain, "start_steps": run.total_steps, "budget": budget, "frozen": frozen}
        state["stages"].append(stage)
        stage_steps, in_a_row, left = 0, 0, False
        context = {"stage": chain, "stage_index": index, "stage_steps": 0}
        records.log(f"Stage {index + 1}/{len(stages)} {chain}: budget {budget:,d} steps; frozen: {', '.join(frozen) or 'none'}")
        evaluate_tasks("stage_start", context)
        while stage_steps < budget and not left:
            run.train(chain, steps["check"], frozen, stage_steps / budget, (stage_steps + steps["check"]) / budget, context)
            stage_steps += steps["check"]
            context = dict(context, stage_steps=stage_steps)
            results = {}
            if evaluation_point(steps, stage_steps):
                run.save(f"networks/steps_{run.total_steps}")
                results = evaluate_tasks("evaluation", context, only_trained=True)
            if not last:
                # is the stage learned? Its own chain on its stored scenes
                if chain in results:
                    rate = results[chain]["success_rate"]
                else:
                    check = run.evaluate_chain(chain, "stage_check", context, stop_at=gpu["leave_at_success"])
                    rate = check["success_rate"]
                    records.log(f"{run.total_steps:>11,d} steps ({chain} {stage_steps:,d}): check {rate:.1f} %"
                                + ("" if check["complete"] else " or more"))
                in_a_row = in_a_row + 1 if rate >= gpu["leave_at_success"] else 0
                left = in_a_row >= gpu["checks_in_a_row"]
            if left or stage_steps >= budget:
                ended = evaluate_tasks("stage_end", context)
                if chain not in ended:
                    ended[chain] = run.evaluate_chain(chain, "stage_end", context)
                carried = budget - stage_steps
                stage.update(end_steps=run.total_steps, steps=stage_steps, left_by="success" if left else "budget",
                             success_rate=ended[chain]["success_rate"], tasks={task: ended[task]["success_rate"] for task in tasks})
                run.save(f"stage_{index + 1}_{chain}")
                records.log(f"Stage {chain} left after {stage_steps:,d} steps ({'success at ' + str(in_a_row) + ' checks in a row' if left else 'budget used'}), "
                            f"{chain} {ended[chain]['success_rate']:.1f} %; {carried:,d} steps move on")
            records.write_state(state)
    run.finish(list(tasks), {"stage": stages[-1], "stage_index": len(stages) - 1, "stage_steps": stage_steps})


def run_one(args) -> None:
    out = os.path.abspath(args.out)
    kind = METHODS[args.method]["kind"]
    task = None if kind == "curriculum" else args.task
    if kind != "curriculum" and task not in TASKS:
        raise SystemExit(f"--task must be one of {TASKS} for the method {args.method}")
    folder = run_folder(out, args.method, task, args.seed)
    if os.path.exists(os.path.join(folder, "state.json")):
        with open(os.path.join(folder, "state.json")) as file:
            if json.load(file).get("status") == "done" and not args.again:
                print(f"{folder} is done.")
                return
    run = Run(out, args.method, task, args.seed, args.device)
    (train_curriculum if kind == "curriculum" else train_single_task)(run)


# ---- many runs ---------------------------------------------------------------------------------------
def jobs_of(setup: dict, methods=None, tasks=None, seeds=None) -> list:
    """(method, task or None, seed) of every run, seed by seed so that a part of the runs is a balanced part."""
    gpu = setup["gpu"]
    jobs = []
    for seed in seeds or gpu["seeds"]:
        for method in methods or gpu["methods"]:
            if METHODS[method]["kind"] == "curriculum":
                jobs.append((method, None, seed))
            else:
                jobs.extend((method, task, seed) for task in (tasks or gpu["tasks"]))
    return jobs


def is_done(out: str, job) -> bool:
    path = os.path.join(run_folder(out, *job), "state.json")
    if not os.path.exists(path):
        return False
    with open(path) as file:
        return json.load(file).get("status") == "done"


def launch(args) -> None:
    out = os.path.abspath(args.out)
    setup = load_experiment(out)
    waiting = [job for job in jobs_of(setup, args.methods, args.tasks, args.seeds) if not is_done(out, job)]
    print(f"{len(waiting)} runs to do, {args.jobs} at once", flush=True)
    environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    running, failed, started = [], [], time.time()
    while waiting or running:
        for entry in list(running):
            process, job, log = entry
            if process.poll() is None:
                continue
            log.close()
            running.remove(entry)
            name = f"{job[0]} {job[1] or 'curriculum'} seed {job[2]}"
            if process.returncode == 0 and is_done(out, job):
                print(f"{time.strftime('%H:%M:%S')} done: {name} ({len(waiting) + len(running)} left, {(time.time() - started) / 60:.0f} min)", flush=True)
            else:
                failed.append(name)
                print(f"{time.strftime('%H:%M:%S')} FAILED (exit code {process.returncode}): {name}", flush=True)
        while waiting and len(running) < args.jobs:
            job = waiting.pop(0)
            folder = run_folder(out, *job)
            os.makedirs(folder, exist_ok=True)
            log = open(os.path.join(folder, "out.txt"), "w")
            command = [sys.executable, "-m", "myGym.gpu.experiment", "run", "--out", out, "--method", job[0], "--seed", str(job[2]),
                       "--device", args.device] + (["--task", job[1]] if job[1] else [])
            running.append((subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=environment), job, log))
        time.sleep(2)
    print(f"All runs ended after {(time.time() - started) / 60:.0f} min; failed: {failed or 'none'}", flush=True)
    if failed:
        sys.exit(1)


# ---- exchanging networks -----------------------------------------------------------------------------
#: (chain evaluated, {network: task of the from-scratch run it is taken from})
EXCHANGES = [
    ("AGM", {"approach": "AGR", "grasp": "AGR", "move": "AGM"}),
    ("AGR", {"approach": "AGM", "grasp": "AGM", "rotate": "AGR"}),
    ("AGMR", {"approach": "AGM", "grasp": "AGM", "move": "AGM", "rotate": "AGR"}),
    ("AGMR", {"approach": "AGR", "grasp": "AGR", "move": "AGM", "rotate": "AGR"}),
]


def exchange(args) -> None:
    """
    Networks of the multi-network runs from scratch, trained in separate tasks, put together without
    further training (same seed) and evaluated on the stored scenes. Written to <folder>/exchange.json.
    """
    from myGym.gpu.envs.chain_reward import LETTERS
    from myGym.gpu.envs.protoaction_task import ProtoActionEnv
    out = os.path.abspath(args.out)
    setup = load_experiment(out)
    gpu = setup["gpu"]
    device = torch.device(args.device)
    env = ProtoActionEnv(setup, "AGM", num_envs=gpu["worlds"], device=args.device, seed=0)
    known = list(gpu["stages"]) + [task for task in gpu["tasks"] if task not in gpu["stages"]]
    results = []
    for method in (args.methods or [m for m in gpu["methods"] if METHODS[m]["kind"] == "scratch"]):
        for seed in gpu["seeds"]:
            for chain, sources in EXCHANGES:
                if not all(is_done(out, (method, task, seed)) for task in set(sources.values())):
                    continue
                names = [LETTERS[letter] for letter in chain]
                networks = [checkpoint.load_network(os.path.join(run_folder(out, method, sources[name], seed), "final", f"{name}.pt"), device)[0]
                            for name in names]
                env.set_chain(chain, "protorewards", None)
                result = evaluate(env, MultiPolicy(networks).to(device), chain, True, gpu["scene_seed"] + 1000 * known.index(chain))
                results.append(dict(result, method=method, seed=seed, sources=sources))
                print(f"{method} seed {seed}: {chain} from {sources}: {result['success_rate']:.1f} %", flush=True)
    with open(os.path.join(out, "exchange.json"), "w") as file:
        json.dump(results, file, indent=1)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("exchange", help="evaluate chains put together from networks of separate from-scratch runs")
    p.add_argument("--out", required=True)
    p.add_argument("--methods", nargs="+", default=None, choices=list(METHODS))
    p.add_argument("--device", default="cuda")
    p.set_defaults(function=exchange)
    p = commands.add_parser("prepare", help="write the setup of an experiment with all step counts")
    p.add_argument("--out", required=True)
    p.add_argument("--setup", default=None, help="setup of the PyBullet experiment: its setup.json, or a config "
                                                 "(default: configs/protoaction_experiment.json)")
    p.add_argument("--budget", type=int, default=40_000_000, help="environment steps per task (rounded to whole stage checks)")
    p.add_argument("--dense", type=int, default=10, help="an evaluation at every stage check for this many checks of a stage (a task budget has 40 checks)")
    p.add_argument("--sparse", type=int, default=8, help="afterwards an evaluation at every this many checks")
    p.add_argument("--worlds", type=int, default=8192, help="worlds of a training (the experiment main_20261228 used 4096)")
    p.add_argument("--evaluation-worlds", type=int, default=1024,
                   help="worlds (stored scenes) of the evaluations during training; the final evaluation uses --worlds scenes")
    p.add_argument("--rollout", type=int, default=24, help="steps per world between two updates")
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6, 7])
    p.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    p.set_defaults(function=prepare)
    p = commands.add_parser("run", help="one training")
    p.add_argument("--out", required=True)
    p.add_argument("--method", required=True, choices=list(METHODS))
    p.add_argument("--task", default=None, help="AGM, AGR or AGMR (not for the curriculum methods)")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--again", action="store_true", help="train again a run that is done")
    p.set_defaults(function=run_one)
    p = commands.add_parser("launch", help="all runs that are not done, several at once")
    p.add_argument("--out", required=True)
    p.add_argument("--jobs", type=int, default=3, help="trainings at once")
    p.add_argument("--methods", nargs="+", default=None, choices=list(METHODS))
    p.add_argument("--tasks", nargs="+", default=None, choices=list(TASKS))
    p.add_argument("--seeds", type=int, nargs="+", default=None)
    p.add_argument("--device", default="cuda")
    p.set_defaults(function=launch)
    args = parser.parse_args(argv)
    args.function(args)


if __name__ == "__main__":
    main()
