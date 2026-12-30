"""
Rotate with pose steps: the last ProtoAction of a chain, trained behind stored networks.

    python -m myGym.protoaction.rotate_pose --experiment <experiment folder> --seed 1 [--chain AGR]

The networks of the ProtoActions before the last one are those the curriculum run of the same seed
had after its AGM stage (<experiment folder>/runs/protoaction/seed_<n>). They act as they are and
are not trained. The last ProtoAction gets a new network, trained by PPO of Stable-Baselines3 with
the protoreward of the chain. It does not command the motors the way the stored networks do (joint
targets, velocity limits and force limits, used as they come out of the network) but a step of the
gripper's pose:

    3 numbers  shift of the gripper, at most --shift metres per step
    3 numbers  turn of the gripper as a rotation vector, at most --turn radians per step
    g numbers  gripper joints, from open to closed

All are between -1 and 1. Inverse kinematics turns the new pose into joint targets; the velocity and
force limits are the largest the simulator allows. The network starts with a noise of --noise on
these numbers.

With --curriculum the module does not train one chain but goes on with the curriculum run of the
seed from the stage --from-stage (default AGR) to the end, by the rules of that run: see
continue_curriculum().

Steps are counted in the simulator: the steps of the stored networks that bring an episode to the
last ProtoAction count as well, as they do in a MultiPPO run of the chain. The run evaluates on the
stored scenes of the experiment every "evaluation.every" steps and at the end, with the goal test of
the setup and with a looser one (--loose-goal), and can evaluate other chains with the same networks
(--also AGMR: the chain is assembled from the stored networks and the new one, without training).

The run is written to <experiment folder>/runs/rotate_pose/<chain>/seed_<n> (or --out). Started
again, it goes on from its last stored step. Like the other runs of the experiment it gives up the
episode in progress every "restart_every" steps, and a process that has grown beyond
--restart-above-mb stores its state there and starts itself again (see run.py on the memory the
simulator keeps). Unlike them, a run that was started again does not give exactly the numbers of
one that was not: the inverse kinematics of the simulator depends on what the process did before.
Two runs with the same restarts are the same.
"""
import argparse
import glob
import json
import os
import random
import shutil
import sys
import tempfile
import time

import numpy as np

from myGym.protoaction.common import PROJECT_ROOT, TASKS, chain_arguments, chain_predicates, load_setup, make_env, primitive_names, quiet
from myGym.protoaction.evaluate import action_mode, evaluate
from myGym.protoaction.models import NetworkError, load_network, new_model, new_policy, policies_of
from myGym.protoaction.run import EXIT_LOCKED, Records, describe, lock_run, memory_mb, plan, rng_seed
from myGym.protoaction.scenes import load_scene_list

METHOD = "rotate_pose"
CURRICULUM_METHOD = "protoaction_pose"     # the curriculum run with its last stages trained by this module
LIBRARY_STAGE = "AGM"          # the stored networks are those the curriculum had after this stage
LOOSE_FILES = ("evaluations_loose.jsonl", "episodes_loose.jsonl")
LOOSE_EVERY = 2                # in a curriculum run: the looser goal test at every n-th evaluation of all tasks
GIVE_UP_AFTER = 100            # scenes in a row in which the stored networks do not get to the trained ProtoAction


class NoHandOver(Exception):
    """The stored networks did not bring a scene to the trained ProtoAction for GIVE_UP_AFTER scenes in a row, past the step given."""


SHIFT, TURN, NOISE = 0.01, 0.05, 0.37
LOOSE_GOAL = {"position": 0.10, "orientation_deg": 30.0}


def run_folder(experiment, chain, seed):
    return os.path.join(experiment, "runs", METHOD, chain, f"seed_{seed}")


def curriculum_folder(experiment, seed):
    return os.path.join(experiment, "runs", CURRICULUM_METHOD, f"seed_{seed}")


def stored_networks(experiment, seed, names, stage=LIBRARY_STAGE):
    """Files of the networks of the curriculum run of this seed, as they were at the end of its AGM stage (or the stage given)."""
    run = os.path.join(experiment, "runs", "protoaction", f"seed_{seed}")
    files = {}
    for name in names:
        found = glob.glob(os.path.join(run, f"stage_*_{stage}", name, "steps_*.zip"))
        if not found:
            raise NetworkError(f"The curriculum run {run} has no stored network {name} of its {stage} stage.")
        files[name] = max(found, key=lambda path: int(os.path.basename(path)[len("steps_"):-len(".zip")]))
    return files


class PoseSteps:
    """Turns the numbers of the network into the action of the motors, and adds to the observation when asked."""

    ERROR_NUMBERS = 12

    def __init__(self, env, shift=SHIFT, turn=TURN, errors=False):
        self.sim = env.unwrapped
        self.robot = self.sim.robot
        self.shift, self.turn, self.errors = float(shift), float(turn), bool(errors)
        joints, gripper = self.robot.joints_num, self.robot.gjoints_num
        low, high = np.array(env.action_space.low, dtype=np.float64), np.array(env.action_space.high, dtype=np.float64)
        if len(low) != 3 * joints + gripper:
            raise ValueError("Pose steps need an environment with the robot action 'joints_gripper' "
                             f"({3 * joints + gripper} numbers), this one takes {len(low)}.")
        self.gripper_low, self.gripper_high = low[3 * joints:], high[3 * joints:]
        self.fast, self.strong = np.full(joints, high[joints]), np.full(joints, high[2 * joints])
        self.numbers = 6 + gripper

    def action_space(self):
        import gymnasium as gym
        return gym.spaces.Box(-1.0, 1.0, (self.numbers,), dtype=np.float64)

    def observation_space(self, space):
        import gymnasium as gym
        if not self.errors:
            return space
        return gym.spaces.Box(np.concatenate([space.low, -np.full(self.ERROR_NUMBERS, 10.0)]).astype(np.float32),
                              np.concatenate([space.high, np.full(self.ERROR_NUMBERS, 10.0)]).astype(np.float32), dtype=np.float32)

    def gripper_pose_after(self, action):
        """Position and quaternion the gripper is asked to have after this step."""
        from scipy.spatial.transform import Rotation
        step = np.clip(np.asarray(action, dtype=np.float64)[:6], -1.0, 1.0)
        position = np.array(self.robot.get_position(), dtype=np.float64) + self.shift * step[:3]
        orientation = (Rotation.from_rotvec(self.turn * step[3:6]) * Rotation.from_quat(self.robot.get_orientation())).as_quat()
        return position, orientation

    def motors(self, action):
        """The action of the simulator (joint targets, velocity limits, force limits, gripper joints) for a pose step."""
        action = np.asarray(action, dtype=np.float64)
        position, orientation = self.gripper_pose_after(action)
        joints = np.array(self.robot._calculate_joint_poses(list(position), list(orientation)), dtype=np.float64)
        gripper = self.gripper_low + (np.clip(action[6:], -1.0, 1.0) + 1.0) / 2.0 * (self.gripper_high - self.gripper_low)
        return np.concatenate([joints, self.fast, self.strong, gripper])

    def observation(self, observation):
        """The observation the network sees: with errors, the way to the goal in the world's and in the gripper's frame is added."""
        if not self.errors:
            return observation
        from scipy.spatial.transform import Rotation
        seen = self.sim._observation
        actual, goal = np.array(seen["actual_state"], dtype=float), np.array(seen["goal_state"], dtype=float)
        gripper = Rotation.from_quat(self.robot.get_orientation())
        position = goal[:3] - actual[:3]
        turn = (Rotation.from_quat(goal[3:7]) * Rotation.from_quat(actual[3:7]).inv()).as_rotvec()
        added = np.concatenate([position, turn, gripper.inv().apply(position), gripper.inv().apply(turn)])
        return np.concatenate([np.asarray(observation, dtype=np.float32), added.astype(np.float32)])


class PoseStepPolicy:
    """
    A network that commands pose steps, with the predict() of a policy that commands the motors:
    so it can stand in a chain next to the stored networks (see evaluate.act).
    """

    def __init__(self, policy, pose_steps):
        self.policy, self.pose_steps = policy, pose_steps

    def predict(self, observation, deterministic=False):
        action, state = self.policy.predict(self.pose_steps.observation(observation), deterministic=deterministic)
        return self.pose_steps.motors(action), state


def last_protoaction_env(env, chain, policies, pose_steps):
    """
    The last ProtoAction of the chain as a task of its own. A reset draws a scene and lets the
    stored networks act until the last ProtoAction is in charge; the steps they take are counted
    in `steps_before`. Scenes in which they do not get that far are counted and drawn again. After
    GIVE_UP_AFTER such scenes in a row a reset fails: with a RuntimeError, or, when `stop_at` is set
    (a count of the steps of this environment), it goes on drawing until that count is reached and
    then raises NoHandOver, so that a run whose stored networks never hand over still spends its steps.
    """
    import gymnasium as gym

    names = primitive_names(chain)

    class LastProtoAction(gym.Env):
        metadata = {}

        def __init__(self):
            self.env, self.sim = env, env.unwrapped
            self.action_space = pose_steps.action_space()
            self.observation_space = pose_steps.observation_space(env.observation_space)
            self.steps_before = self.steps_own = 0
            self.episodes = self.solved = self.not_handed_over = 0
            self.stop_at = None

        def hand_over(self, observation):
            """The stored networks act until the last ProtoAction is in charge. Returns (observation, episode ended)."""
            terminated = truncated = False
            while self.sim.reward.current_network < len(names) - 1 and not (terminated or truncated):
                action, _ = policies[names[self.sim.reward.current_network]].predict(observation, deterministic=False)
                observation, _, terminated, truncated, _ = self.env.step(action)
                self.steps_before += 1
            return observation, terminated or truncated

        def reset(self, seed=None, options=None):
            with quiet():
                while True:
                    for _ in range(GIVE_UP_AFTER):
                        observation, info = self.env.reset()
                        observation, ended = self.hand_over(observation)
                        if not ended:
                            self.episodes += 1
                            return pose_steps.observation(observation), info
                        self.not_handed_over += 1
                    if self.stop_at is None:
                        raise RuntimeError(f"The stored networks did not bring the chain {chain} to its last ProtoAction "
                                           f"in {GIVE_UP_AFTER} scenes in a row.")
                    if self.steps_before + self.steps_own >= self.stop_at:
                        raise NoHandOver(chain)

        def step(self, action):
            with quiet():
                observation, reward, terminated, truncated, info = self.env.step(pose_steps.motors(action))
            self.steps_own += 1
            self.solved += bool(terminated and not info["f"])
            return pose_steps.observation(observation), float(reward), bool(terminated), bool(truncated), info

    return LastProtoAction()


def parse_goal(text):
    try:
        position, orientation = (float(value) for value in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"a goal test is given as metres,degrees (e.g. 0.10,30), got: {text!r}")
    return {"position": position, "orientation_deg": orientation}


def goal_name(goal):
    return f"{100 * goal['position']:g} cm / {goal['orientation_deg']:g} deg"


def train(args):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.monitor import Monitor

    experiment = os.path.abspath(args.experiment)
    setup = load_setup(os.path.join(experiment, "setup.json"))
    chain, seed = args.chain, args.seed
    names = primitive_names(chain)
    others = [other for other in (args.also or []) if other != chain]
    for other in others:
        if primitive_names(other)[-1] != names[-1]:
            raise SystemExit(f"--also {other}: its last ProtoAction is not the {names[-1]} this run trains.")
    out = os.path.abspath(args.out) if args.out else run_folder(experiment, chain, seed)
    records = Records(out)
    lock = lock_run(out)
    if lock is None:
        print(f"Another process is training the run {out}.")
        return EXIT_LOCKED
    steps = plan(setup)
    rollout, every = steps["rollout"], args.evaluate_every or steps["every"]
    budget = args.budget or steps["budget"]
    goals = {"setup": dict(setup["goal_test"]), "loose": dict(args.loose_goal)}
    episodes_each = args.evaluation_episodes or setup["evaluation"]["episodes"]
    episodes_final = args.final_episodes or setup["evaluation"]["final_episodes"]
    settings = {"shift": args.shift, "turn": args.turn, "noise": args.noise, "errors_in_observation": bool(args.errors),
                "start_from": args.start_from, "also": others, "also_every": args.also_every, "loose_goal": goals["loose"],
                "evaluate_every": every, "evaluation_episodes": episodes_each, "final_episodes": episodes_final}
    state = records.read_state()
    if state is None:
        state = {"status": "running", "method": METHOD, "chain": chain, "seed": seed, "budget": budget, "simulator_steps": 0,
                 "learner_steps": 0, "steps_before": 0, "episodes": 0, "solved": 0, "not_handed_over": 0, "evaluations": 0,
                 "restarts": 0, "model": None, "settings": settings, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    elif state["settings"] != settings or state["budget"] != budget:
        print(f"The run {out} was started with other settings: {state['settings']}, budget {state['budget']}.")
        return 2
    if state["status"] == "done":
        records.log(f"The run is done ({state['simulator_steps']:,d} steps).")
        return 0

    seed_value = rng_seed(seed, chain)
    env = make_env(chain_arguments(setup, chain, "multippo", seed=seed_value))
    sim = env.unwrapped
    with tempfile.TemporaryDirectory() as scratch:      # the model leaves empty folders for its own records
        host = new_model("multippo", env, chain, seed_value, scratch, rollout)
    policies = policies_of(host, chain)                 # networks of the right kind to load the stored ones into
    needed = sorted({name for each in [chain] + others for name in primitive_names(each)[:-1]})
    files = stored_networks(experiment, seed, needed)
    for name in needed:
        if name not in policies:
            policies[name] = new_policy(policies[names[0]])
        load_network(policies[name], files[name])
    state["stored_networks"] = files
    pose_steps = PoseSteps(env, args.shift, args.turn, args.errors)
    stage = last_protoaction_env(env, chain, policies, pose_steps)
    learner_env = Monitor(stage, filename=out, allow_early_resets=True, override_existing=not os.path.isfile(os.path.join(out, "monitor.csv")))
    if state["model"]:
        model = PPO.load(state["model"], env=learner_env, device="cpu")
        records.load_rng()
        records.drop_after(max(0, state["evaluations"] - 1) * every)
        records.log(f"Going on from {state['simulator_steps']:,d} steps ({state['learner_steps']:,d} of {names[-1]}); {memory_mb():.0f} MB")
    else:
        random.seed(seed_value)
        np.random.seed(seed_value)
        model = PPO("MlpPolicy", learner_env, n_steps=rollout, seed=seed_value, device="cpu", verbose=0,
                    policy_kwargs={"log_std_init": float(np.log(args.noise))})
        if args.start_from:
            model.set_parameters(args.start_from, exact_match=True, device="cpu")
        records.drop_after(-1)
        records.log(f"Start: {names[-1]} of {chain} with pose steps (at most {100 * args.shift:g} cm and {args.turn:g} rad a step), seed {seed}, "
                    f"budget {budget:,d} simulator steps, {pose_steps.numbers} action numbers, {stage.observation_space.shape[0]} observation numbers, "
                    f"starting noise {args.noise:g}" + (f", network taken from {args.start_from}" if args.start_from else "")
                    + f"; stored networks: {', '.join(os.path.relpath(files[name], experiment) for name in needed)}")
    policies[names[-1]] = PoseStepPolicy(model.policy, pose_steps)
    scenes = {each: load_scene_list(os.path.join(experiment, "scenes"), each) for each in [chain] + others}
    base = {key: state[key] for key in ("steps_before", "learner_steps", "episodes", "solved", "not_handed_over")}
    started, steps_at_start = time.time(), state["simulator_steps"]

    def count():
        state["steps_before"] = base["steps_before"] + stage.steps_before
        state["learner_steps"] = base["learner_steps"] + stage.steps_own
        state["simulator_steps"] = state["steps_before"] + state["learner_steps"]
        state["episodes"] = base["episodes"] + stage.episodes
        state["solved"] = base["solved"] + stage.solved
        state["not_handed_over"] = base["not_handed_over"] + stage.not_handed_over

    def evaluate_here(kind, total_steps, episodes, chains, modes=("sampled",)):
        """
        Evaluate with every goal test on the first `episodes` stored scenes of each chain; the training
        chain is put back. A chain that is no task of the experiment has no goal test (it ends inside
        the reward) and is evaluated once.
        """
        results = {}
        try:
            for name, goal in goals.items():
                for each in chains:
                    if each not in TASKS:
                        if name != "setup":
                            continue
                        goal = None
                    for mode in modes if (name == "setup" and each == chain) else modes[:1]:
                        sim.set_task_chain(each, predicates=chain_predicates(each), goal_test=dict(goal) if goal else None)
                        summary, episode_records = evaluate(policies, each, env, scenes[each][:episodes], actions=mode)
                        context = {"total_steps": total_steps, "simulator_steps": state["simulator_steps"], "learner_steps": state["learner_steps"],
                                   "kind": kind, "goal": name, "goal_test": goal, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
                        records.add_evaluation(context, summary, episode_records)
                        results.setdefault(each, {}).setdefault(name, {})[mode] = summary
                        records.log(f"{total_steps:>9,d} steps, {('goal ' + goal_name(goal)) if goal else 'end inside the reward'}, {mode} actions: {describe(summary)}, "
                                    f"errors {100 * summary['mean_position_error']:.1f} cm and {summary['mean_rotation_error_deg']:.1f} deg")
        finally:
            sim.set_task_chain(chain, predicates=chain_predicates(chain), goal_test=dict(goals["setup"]) if chain in TASKS else None)
            model._last_obs = None          # the evaluation used the simulator of the training: go on with a new episode
        return results

    def store(path=None):
        path = path or os.path.join(out, "checkpoint.zip")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        model.save(path)
        state["model"] = path
        records.save_rng()
        records.write_state(state)

    def chains_of(index):
        return [chain] + (others if index % max(1, args.also_every) == 0 else [])

    if state["evaluations"] == 0:
        evaluate_here("evaluation", 0, episodes_each, chains_of(0))
        state["evaluations"] = 1
        store()
    since_fresh = 0
    logged = state["simulator_steps"] // steps["check"]
    solved_at_log, episodes_at_log = state["solved"], state["episodes"]
    while state["simulator_steps"] < budget:
        with quiet():
            model.learn(total_timesteps=rollout, reset_num_timesteps=False, log_interval=None)
        count()
        since_fresh += rollout
        due = state["simulator_steps"] >= min(state["evaluations"] * every, budget)
        if not (due or since_fresh >= steps["slice"]):
            continue
        if state["simulator_steps"] // steps["check"] > logged or due:
            logged = state["simulator_steps"] // steps["check"]
            recent = state["episodes"] - episodes_at_log
            records.log(f"{state['simulator_steps']:>9,d} steps ({state['learner_steps']:,d} of {names[-1]}), "
                        f"{(state['simulator_steps'] - steps_at_start) / (time.time() - started):.0f} steps/s, training episodes solved since the last line: "
                        f"{100 * (state['solved'] - solved_at_log) / max(1, recent):.0f} % of {recent}, noise {float(torch.exp(model.policy.log_std).mean()):.2f}, {memory_mb():.0f} MB")
            solved_at_log, episodes_at_log = state["solved"], state["episodes"]
        if due:
            index = state["evaluations"]
            total_steps = min(index * every, budget)
            evaluate_here("evaluation", total_steps, episodes_each, chains_of(index))
            state["evaluations"] = index + 1
            store(os.path.join(out, names[-1], f"steps_{total_steps}.zip"))
        store()
        since_fresh = 0
        model._last_obs = None              # a new episode after every slice, as after a restart
        if args.restart_above_mb and memory_mb() > args.restart_above_mb and state["simulator_steps"] < budget:
            state["restarts"] += 1
            records.write_state(state)
            records.log(f"The process holds {memory_mb():.0f} MB, more than {args.restart_above_mb:.0f} MB: starting again from this step")
            sys.stdout.flush()
            os.execv(sys.executable, [sys.executable, "-m", "myGym.protoaction.rotate_pose"] + args.argv)

    final = evaluate_here("final", state["simulator_steps"], episodes_final, [chain] + others, modes=("sampled", "mean"))
    with open(os.path.join(out, "final.json"), "w") as f:
        json.dump({"method": METHOD, "chain": chain, "seed": seed, "simulator_steps": state["simulator_steps"], "learner_steps": state["learner_steps"],
                   "goal_tests": goals, "network": state["model"], "stored_networks": files, "results": final}, f, indent=1)
    state["status"] = "done"
    store(os.path.join(out, names[-1], "final.zip"))
    records.log(f"Done: {state['simulator_steps']:,d} steps, {state['learner_steps']:,d} of them by {names[-1]}; {state['episodes']:,d} training episodes, "
                f"{state['not_handed_over']:,d} scenes did not reach {names[-1]}; started again {state['restarts']} times")
    with quiet():
        env.close()
    return 0


def read_lines(path):
    try:
        with open(path, "r") as f:
            return f.readlines()
    except OSError:
        return []


def continue_curriculum(args):
    """
    Go on with the curriculum run of a seed (<experiment>/runs/protoaction/seed_<n>) from the stage
    --from-stage to the end, with the ProtoAction these stages add trained through pose steps.

    Everything else is as in the curriculum run (run.train_protoaction), so that the two can be
    compared: the networks, step count and left-over budget the run had when it left the stage
    before; the budget of every stage and of the whole run; a check of the stage's chain every
    "check_every" steps and leaving the stage after "checks_in_a_row" checks at "leave_at_success";
    every task evaluated on its stored scenes at the start and end of a stage and at the fixed
    steps of the run and of the stage; the records, in the same files and form. The records of
    the stages before are copied from the curriculum run, the networks of its ProtoActions too.

    What differs: the one network that is trained commands pose steps and is trained by PPO alone,
    all other networks stay as they are in every stage (in the curriculum run the last stage trained
    all of them). Steps are counted in the simulator; a check is made when they pass its step, which
    is at most one rollout and its hand-overs later, and is recorded at its step ("simulator_steps"
    has the count). Where the stored networks do not bring any scene to the trained ProtoAction, the
    steps are spent and the checks made all the same. Tasks without the trained ProtoAction are
    evaluated once: their networks do not change. The looser goal test is recorded in
    evaluations_loose.jsonl and episodes_loose.jsonl, at
    the start and end of a stage and at every second evaluation of the whole run.
    """
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.monitor import Monitor

    experiment = os.path.abspath(args.experiment)
    setup = load_setup(os.path.join(experiment, "setup.json"))
    seed, steps, rules = args.seed, plan(setup), setup["curriculum"]
    rollout, check_every, every = steps["rollout"], steps["check"], steps["every"]
    with open(os.path.join(experiment, "curriculum.json"), "r") as f:
        stages = json.load(f)["stages"]
    if args.from_stage not in stages[1:]:
        raise SystemExit(f"--from-stage {args.from_stage}: the curriculum has the stages {' -> '.join(stages)}; the first one cannot be taken over.")
    first = stages.index(args.from_stage)
    learned = primitive_names(stages[first])[-1]
    if any(primitive_names(chain)[-1] != learned for chain in stages[first:]) or any(learned in primitive_names(chain) for chain in stages[:first]):
        raise SystemExit(f"The stages from {stages[first]} on must all end with {learned}, and no stage before may use it.")
    source = os.path.join(experiment, "runs", "protoaction", f"seed_{seed}")
    try:
        with open(os.path.join(source, "state.json"), "r") as f:
            done = json.load(f).get("stages", [])
    except OSError:
        raise SystemExit(f"There is no curriculum run {source} to go on from.")
    if len(done) < first or "end_steps" not in done[first - 1]:
        raise SystemExit(f"The curriculum run {source} has not finished its stage {stages[first - 1]}.")
    start_total, carried = done[first - 1]["end_steps"], done[first - 1]["budget"] - done[first - 1]["steps"]
    budgets = args.stage_budgets
    if budgets and len(budgets) != len(stages) - first:
        raise SystemExit(f"--stage-budgets needs {len(stages) - first} numbers, one for each of the stages {', '.join(stages[first:])}.")
    total = start_total + sum(budgets) if budgets else steps["total"]

    out = os.path.abspath(args.out) if args.out else curriculum_folder(experiment, seed)
    records = Records(out)
    lock = lock_run(out)
    if lock is None:
        print(f"Another process is training the run {out}.")
        return EXIT_LOCKED
    goals = {"setup": dict(setup["goal_test"]), "loose": dict(args.loose_goal)}
    count, final_count = setup["evaluation"]["episodes"], setup["evaluation"]["final_episodes"]
    library = sorted({name for chain in stages[first:] + list(TASKS) for name in primitive_names(chain)} - {learned})
    settings = {"trained": learned, "shift": args.shift, "turn": args.turn, "noise": args.noise, "errors_in_observation": bool(args.errors),
                "loose_goal": goals["loose"], "from_stage": stages[first], "stage_budgets": budgets}
    state = records.read_state()
    if state is None:
        for name in ("evaluations.jsonl", "episodes.jsonl"):        # what the stages before have recorded
            with open(records.path(name), "w") as f:
                f.writelines(line for line in read_lines(os.path.join(source, name)) if json.loads(line).get("stage_index", 0) < first)
        networks = {}
        for name, path in stored_networks(experiment, seed, library, stage=stages[first - 1]).items():
            networks[name] = os.path.join(out, f"stage_{first}_{stages[first - 1]}", name, os.path.basename(path))
            os.makedirs(os.path.dirname(networks[name]), exist_ok=True)
            shutil.copy2(path, networks[name])
        state = {"status": "running", "method": CURRICULUM_METHOD, "task": None, "seed": seed, "total_steps": start_total, "budget": total,
                 "networks": networks, "stage_index": first, "stage_steps": 0, "stage_budget": None, "carried": carried, "in_a_row": 0,
                 "stage_started": False, "stages": [dict(entry) for entry in done[:first]],
                 "continues": {"run": source, "from_stage": stages[first], "at_steps": start_total},
                 "simulator_steps": start_total, "stage_simulator_steps": 0, "learner_steps": 0, "steps_before": 0, "episodes": 0, "solved": 0,
                 "not_handed_over": 0, "restarts": 0, "model": None, "settings": settings, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
        records.log(f"Start: the curriculum run of seed {seed} from its stage {stages[first]} on ({start_total:,d} of {total:,d} steps are spent, "
                    f"{carried:,d} were left over); {learned} is trained with pose steps (at most {100 * args.shift:g} cm and {args.turn:g} rad a step, "
                    f"starting noise {args.noise:g}{', the way to the goal in the observation' if args.errors else ''}); "
                    f"not trained: {', '.join(library)}, as stored at the end of the stage {stages[first - 1]}")
        records.write_state(state)
    elif state["settings"] != settings:
        print(f"The run {out} was started with other settings: {state['settings']}.")
        return 2
    if state["status"] == "done":
        records.log(f"The run is done ({state['total_steps']:,d} steps).")
        return 0
    state["pid"] = os.getpid()
    records.drop_after(state["total_steps"], from_stage=None if state["stage_started"] else state["stage_index"],
                       names=("evaluations.jsonl", "episodes.jsonl") + LOOSE_FILES)

    library_chain = "".join(dict.fromkeys("".join(stages)))
    env = make_env(chain_arguments(setup, library_chain, "multippo", seed=rng_seed(seed, "library")))
    sim = env.unwrapped
    with tempfile.TemporaryDirectory() as scratch:      # the model leaves empty folders for its own records
        host = new_model("multippo", env, library_chain, rng_seed(seed, "library"), scratch, rollout)
    policies = policies_of(host, library_chain)         # networks of the right kind to load the stored ones into
    for name in library:
        load_network(policies[name], state["networks"][name])
    pose_steps = PoseSteps(env, args.shift, args.turn, args.errors)
    scenes = {task: load_scene_list(os.path.join(experiment, "scenes"), task) for task in TASKS}
    try:
        with open(records.path("fixed_evaluations.json"), "r") as f:
            fixed = json.load(f)        # tasks without the trained ProtoAction: measured once
    except OSError:
        fixed = {}
    current = {"at": None, "results": {}}
    model, stage_env, base = None, None, {}
    started, steps_at_start = time.time(), state["simulator_steps"]

    def context(kind):
        return {"total_steps": state["total_steps"], "stage": stages[state["stage_index"]], "stage_index": state["stage_index"],
                "stage_steps": state["stage_steps"], "kind": kind, "simulator_steps": state["simulator_steps"],
                "time": time.strftime("%Y-%m-%d %H:%M:%S")}

    def measure(task, goal, number, mode=None, stop_below=None):
        """One evaluation of a task on its first stored scenes. The chain of the stage has to be put back afterwards (train_on)."""
        sim.set_task_chain(task, predicates=chain_predicates(task), goal_test=dict(goals[goal]))
        chosen = {name: policies[name] for name in primitive_names(task)}
        return evaluate(chosen, task, env, scenes[task][:number], stop_below=stop_below, actions=mode or action_mode(setup))

    def result(task, goal):
        """(summary, episodes) of a task with the networks as they are now; not measured again while its networks are the same."""
        key = f"{task} {goal} {count}"
        if learned not in primitive_names(task):
            if key not in fixed:
                fixed[key] = measure(task, goal, count)
                with open(records.path("fixed_evaluations.json"), "w") as f:
                    json.dump(fixed, f)
            return fixed[key]
        if current["at"] != state["simulator_steps"]:
            current.update(at=state["simulator_steps"], results={})
        if key not in current["results"]:
            current["results"][key] = measure(task, goal, count)
        return current["results"][key]

    def evaluate_tasks(kind):
        """Every task with the current networks; the tasks with the trained ProtoAction also with the looser goal test when it is due."""
        results, loose = {}, {}
        for task in TASKS:
            results[task], episodes = result(task, "setup")
            records.add_evaluation(context(kind), results[task], episodes)
        if kind != "evaluation" or state["total_steps"] % (LOOSE_EVERY * every) == 0:
            for task in TASKS:
                if learned in primitive_names(task):
                    loose[task], episodes = result(task, "loose")
                    with open(records.path(LOOSE_FILES[0]), "a") as f:
                        f.write(json.dumps(dict(context(kind), goal_test=goals["loose"], **loose[task])) + "\n")
                    with open(records.path(LOOSE_FILES[1]), "a") as f:
                        f.write(json.dumps(dict(context(kind), chain=task, episodes=episodes)) + "\n")
        records.log(f"{state['total_steps']:>9,d} steps ({context(kind)['stage']} {state['stage_steps']:,d}): "
                    + "; ".join(f"{task} {results[task]['success_rate']:.0f} %" for task in TASKS)
                    + (f"; with the goal test {goal_name(goals['loose'])}: " + ", ".join(f"{task} {loose[task]['success_rate']:.0f} %" for task in loose)
                       if loose else "") + f"; {memory_mb():.0f} MB")
        return results

    def train_on(chain):
        """Put the chain of the stage back after evaluations; training goes on with a new episode."""
        sim.set_task_chain(chain, predicates=chain_predicates(chain), goal_test=dict(goals["setup"]))
        model._last_obs = None

    def count_steps():
        own = stage_env.steps_before + stage_env.steps_own
        state["steps_before"] = base["steps_before"] + stage_env.steps_before
        state["learner_steps"] = base["learner_steps"] + stage_env.steps_own
        state["simulator_steps"] = base["simulator_steps"] + own
        state["stage_simulator_steps"] = base["stage_simulator_steps"] + own
        state["episodes"] = base["episodes"] + stage_env.episodes
        state["solved"] = base["solved"] + stage_env.solved
        state["not_handed_over"] = base["not_handed_over"] + stage_env.not_handed_over

    def store(path=None):
        path = path or os.path.join(out, "checkpoint.zip")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        model.save(path)
        state["model"] = path
        records.save_rng()
        records.write_state(state)

    def start_again_if_large():
        if args.restart_above_mb and memory_mb() > args.restart_above_mb:
            state["restarts"] += 1
            records.write_state(state)
            records.log(f"The process holds {memory_mb():.0f} MB, more than {args.restart_above_mb:.0f} MB: starting again from this step")
            sys.stdout.flush()
            os.execv(sys.executable, [sys.executable, "-m", "myGym.protoaction.rotate_pose"] + args.argv)

    for index in range(state["stage_index"], len(stages)):
        chain, last = stages[index], index == len(stages) - 1
        stage_folder = os.path.join(out, f"stage_{index + 1}_{chain}")
        os.makedirs(stage_folder, exist_ok=True)
        if not state["stage_started"] or state["stage_index"] != index:
            share = budgets[index - first] if budgets else (total - state["total_steps"] if last else steps["shares"][chain] + state["carried"])
            state.update(stage_index=index, stage_steps=0, stage_simulator_steps=0, in_a_row=0, stage_started=False, stage_budget=share)
        sim.set_task_chain(chain, predicates=chain_predicates(chain), goal_test=dict(goals["setup"]))
        stage_env = last_protoaction_env(env, chain, policies, pose_steps)
        base = {key: state[key] for key in ("steps_before", "learner_steps", "simulator_steps", "stage_simulator_steps", "episodes", "solved", "not_handed_over")}
        learner_env = Monitor(stage_env, filename=stage_folder, allow_early_resets=True,
                              override_existing=not os.path.isfile(os.path.join(stage_folder, "monitor.csv")))
        if model is not None:
            model.set_env(learner_env)
        elif state["model"]:
            model = PPO.load(state["model"], env=learner_env, device="cpu")
            records.load_rng()
            records.log(f"Going on from {state['total_steps']:,d} steps, stage {chain} ({state['stage_simulator_steps']:,d} steps in the simulator); {memory_mb():.0f} MB")
        else:
            random.seed(rng_seed(seed, chain))
            np.random.seed(rng_seed(seed, chain))
            model = PPO("MlpPolicy", learner_env, n_steps=rollout, seed=rng_seed(seed, chain), device="cpu", verbose=0,
                        policy_kwargs={"log_std_init": float(np.log(args.noise))})
        policies[learned] = PoseStepPolicy(model.policy, pose_steps)
        if not state["stage_started"]:
            records.log(f"Stage {index + 1}/{len(stages)} {chain}: budget {state['stage_budget']:,d} steps; trained: {learned}; not trained: "
                        f"{', '.join(name for name in primitive_names(chain) if name != learned)}")
            evaluate_tasks("stage_start")
            state["stage_started"] = True
            state["stages"].append({"chain": chain, "start_steps": state["total_steps"], "budget": state["stage_budget"]})
            train_on(chain)
            store()
        stage_start = state["stages"][-1]["start_steps"]
        solved_at_log, episodes_at_log = state["solved"], state["episodes"]

        left = False
        while state["stage_steps"] < state["stage_budget"] and not left:
            target = min((state["stage_steps"] // check_every + 1) * check_every, state["stage_budget"])      # the next stage check
            since_fresh = 0
            stage_env.stop_at = target - base["stage_simulator_steps"]
            while state["stage_simulator_steps"] < target:
                try:
                    with quiet():
                        model.learn(total_timesteps=rollout, reset_num_timesteps=False, log_interval=None)
                except NoHandOver:
                    # the stored networks do not reach the trained ProtoAction: the steps are spent, nothing is learned
                    model._last_obs = None
                count_steps()
                since_fresh += rollout
                if since_fresh >= steps["slice"] and state["stage_simulator_steps"] < target:
                    store()
                    since_fresh = 0
                    model._last_obs = None          # a new episode after every slice, as after a restart
                    start_again_if_large()
            state["stage_steps"], state["total_steps"] = target, stage_start + target
            recent = state["episodes"] - episodes_at_log
            records.log(f"{state['total_steps']:>9,d} steps ({chain} {state['stage_steps']:,d}; {state['learner_steps']:,d} of {learned} so far), "
                        f"{(state['simulator_steps'] - steps_at_start) / (time.time() - started):.0f} steps/s, training episodes solved since the last line: "
                        f"{100 * (state['solved'] - solved_at_log) / max(1, recent):.0f} % of {recent}, noise {float(torch.exp(model.policy.log_std).mean()):.2f}")
            solved_at_log, episodes_at_log = state["solved"], state["episodes"]
            path = os.path.join(stage_folder, learned, f"steps_{state['total_steps']}.zip")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            model.save(path)
            state["networks"][learned] = path
            # every task is evaluated at fixed steps of the whole run and at fixed steps of the stage
            on_grid = state["total_steps"] % every == 0 or state["stage_steps"] % every == 0
            results = evaluate_tasks("evaluation") if on_grid else {}
            if not last:
                # is the stage learned? Its own chain is checked; the check stops early once the needed success rate is out of reach
                if chain in results:
                    check = results[chain]
                else:
                    check, episodes = measure(chain, "setup", count, stop_below=rules["leave_at_success"])
                    records.add_evaluation(context("stage_check"), check, episodes)
                    records.log(f"{state['total_steps']:>9,d} steps ({chain} {state['stage_steps']:,d}): check {describe(check)}")
                enough = check.get("complete", True) and check["success_rate"] >= rules["leave_at_success"]
                state["in_a_row"] = state["in_a_row"] + 1 if enough else 0
            left = not last and state["in_a_row"] >= rules["checks_in_a_row"]
            if left or state["stage_steps"] >= state["stage_budget"]:
                # how every task stands when the stage ends (the next stage starts from the same networks)
                ended = evaluate_tasks("stage_end")
                state["stages"][-1].update(end_steps=state["total_steps"], steps=state["stage_steps"], simulator_steps=state["stage_simulator_steps"],
                                           left_by="success" if left else "budget", success_rate=ended[chain]["success_rate"])
                state["carried"] = state["stage_budget"] - state["stage_steps"]
                state["stage_started"] = False
                state["stage_index"] = index + 1
                records.log(f"Stage {chain} left after {state['stage_steps']:,d} steps "
                            f"({'success in ' + str(state['in_a_row']) + ' checks in a row' if left else 'budget used'}); "
                            f"{state['carried']:,d} steps move on")
            train_on(chain)
            store()
            if state["total_steps"] < total:
                start_again_if_large()

    results = []
    for goal in goals:
        for task in TASKS:
            for mode in ("sampled", "mean"):
                summary, episodes = measure(task, goal, final_count, mode=mode)
                results.append(dict(summary, task=task, goal=goal, goal_test=goals[goal], episode_records=episodes))
                records.log(f"Final, {final_count} scenes, goal {goal_name(goals[goal])}, {mode} actions: {describe(summary)}, "
                            f"errors {100 * summary['mean_position_error']:.1f} cm and {summary['mean_rotation_error_deg']:.1f} deg")
    path = os.path.join(out, "final", learned, "final.zip")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    model.save(path)
    state["networks"][learned] = state["model"] = path
    with open(os.path.join(out, "final.json"), "w") as f:
        json.dump({"method": CURRICULUM_METHOD, "seed": seed, "scenes": final_count, "total_steps": state["total_steps"],
                   "simulator_steps": state["simulator_steps"], "goal_tests": goals, "networks": state["networks"], "results": results}, f)
    state["status"] = "done"
    records.write_state(state)
    records.log(f"Done: {state['total_steps']:,d} steps ({state['simulator_steps']:,d} counted in the simulator), {state['learner_steps']:,d} of them by {learned}; "
                f"{state['episodes']:,d} training episodes of {learned}, {state['not_handed_over']:,d} scenes did not reach it; started again {state['restarts']} times")
    with quiet():
        env.close()
    return 0


def parse_budgets(text):
    try:
        return [int(value) for value in text.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(f"budgets are given as whole numbers with commas between them, got: {text!r}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", required=True, help="experiment folder with setup.json, scenes and the curriculum runs")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--chain", default="AGR", help="chain whose last ProtoAction is trained (default: AGR)")
    parser.add_argument("--out", help="folder of the run (default: <experiment>/runs/rotate_pose/<chain>/seed_<seed>)")
    parser.add_argument("--budget", type=int, help="simulator steps (default: the budget per task of the setup)")
    parser.add_argument("--evaluate-every", type=int, help="simulator steps between evaluations (default: as in the setup)")
    parser.add_argument("--shift", type=float, default=SHIFT, help=f"largest shift of the gripper per step in metres (default: {SHIFT})")
    parser.add_argument("--turn", type=float, default=TURN, help=f"largest turn of the gripper per step in radians (default: {TURN})")
    parser.add_argument("--noise", type=float, default=NOISE, help=f"starting standard deviation of the action numbers (default: {NOISE})")
    parser.add_argument("--errors", action="store_true", help="add the way to the goal, in the world's and the gripper's frame, to the observation")
    parser.add_argument("--start-from", help="stored network of another run of this module to start from instead of a random one")
    parser.add_argument("--also", action="append", metavar="CHAIN", help="evaluate this chain too, with the same networks (can be repeated)")
    parser.add_argument("--also-every", type=int, default=2, help="evaluate the --also chains at every n-th evaluation (default: 2) and at the end")
    parser.add_argument("--loose-goal", type=parse_goal, default=dict(LOOSE_GOAL), metavar="METRES,DEGREES",
                        help="second goal test of every evaluation (default: 0.10,30)")
    parser.add_argument("--evaluation-episodes", type=int, help="stored scenes per evaluation (default: as in the setup)")
    parser.add_argument("--final-episodes", type=int, help="stored scenes of the final evaluation (default: as in the setup)")
    parser.add_argument("--restart-above-mb", type=float, default=None, help="store the state and start again when the process holds more memory than this")
    parser.add_argument("--curriculum", action="store_true",
                        help="go on with the curriculum run of the seed from --from-stage to the end, by its rules (see continue_curriculum)")
    parser.add_argument("--from-stage", default="AGR", help="with --curriculum: the first stage that is trained here (default: AGR)")
    parser.add_argument("--stage-budgets", type=parse_budgets, metavar="STEPS,STEPS",
                        help="with --curriculum, for trials: steps of each stage trained here, instead of those the curriculum gives")
    args = parser.parse_args(argv)
    args.argv = list(sys.argv[1:] if argv is None else argv)
    os.chdir(PROJECT_ROOT)
    return continue_curriculum(args) if args.curriculum else train(args)


if __name__ == "__main__":
    sys.exit(main())
