"""
The networks of the compositionality experiment in PyBullet: a check that what was learned in the GPU
simulator is not tied to it.

    python -m myGym.gpu.compositionality_pybullet --out <experiment folder> [--episodes 100] [--jobs 6]
           [--methods ...] [--stages ...] [--seed 1] [--actions sampled] [--again]

For every method and stage, the networks the stage ended with play the first --episodes stored scenes of
the stage (the scenes of the evaluations in the GPU simulator: same object, place of the object, place
target and final target). PyBullet's environment of myGym supplies the robot, the motors, the magnet of
the gripper and the physics of a released object; the task of envs/composition_task.py is applied on top
of it, step by step as there: milestones in order, the target shown, the network chosen by the milestone,
the code of the active part for a single network, pose steps with one damped least-squares step, and the
step limit of the chain. PyBullet's own rewards and episode ends are not used.

Differences that remain: the object rests at the height PyBullet gives it (the place target lies
"place_lift" above that), and one step is PyBullet's step of myGym (20 sub-steps).

Results: <run>/pybullet_stage<i>_<chain>.json with a summary and the record of every episode.
"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch

from myGym.gpu import checkpoint
from myGym.gpu.compositionality import METHODS, SINGLE, STAGES, load_experiment, make_env, run_folder
from myGym.gpu.envs.chain_reward import LETTERS
from myGym.gpu.envs.composition_task import DEFAULTS, FINAL_LETTERS
from myGym.gpu.envs.protoaction_task import POSE_LETTERS, way_to_goal

HOLD_OPEN, HOLD_CLOSED = 0.85, 0.15


def store_scenes(out: str, setup: dict, episodes: int, device: str) -> dict:
    """The first `episodes` stored scenes of every stage, read from the GPU environment; kept in <out>/pybullet_scenes.json."""
    path = os.path.join(out, "pybullet_scenes.json")
    if os.path.exists(path):
        with open(path) as file:
            stored = json.load(file)
        if stored["episodes"] >= episodes and all(chain in stored["chains"] for chain in setup["gpu"]["stages"]):
            return stored
        if stored["episodes"] < episodes:
            stored = None
    else:
        stored = None
    gpu = setup["gpu"]
    env = make_env(setup, "multippo", gpu["stages"][0], gpu["evaluation_worlds"], device, 0)
    stored = stored or {"episodes": episodes, "chains": {}}
    episodes = stored["episodes"]
    for chain in gpu["stages"]:
        if chain in stored["chains"]:                       # stages that were added to the setup later: only their scenes are new
            continue
        env.set_chain(chain)
        env.fixed_scenes(gpu["scene_seed"] + 1000 * STAGES.index(chain))
        env.reset()
        env.fixed_scenes(None)
        actual = env.sim.object_pose("actual")[:episodes].cpu()
        stored["chains"][chain] = [{"object": int(env.variant[i]), "object_xy": actual[i, :2].tolist(), "place": env.place_pose[i].tolist(),
                                    "final": env.final_pose[i].tolist()} for i in range(episodes)]
    del env
    with open(path, "w") as file:
        json.dump(stored, file)
    return stored


class Player:
    """The PyBullet environment of myGym with one kind of object, and the task of the experiment on top of it."""

    def __init__(self, setup: dict, kind: int, seed: int):
        from myGym.protoaction.common import chain_arguments, make_env as make_pybullet_env
        from myGym.protoaction.rotate_pose import PoseSteps
        one = copy.deepcopy(setup)
        scene = one["scene"]
        scene["objects"], scene["targets"] = [scene["objects"][kind]], [scene["targets"][kind]]
        one["simulator"]["protorewards"] = "relative.json"
        self.env = make_pybullet_env(chain_arguments(one, "AGM", "multippo", seed=seed))
        self.sim = self.env.unwrapped
        self.sim.robot.orientation_in_rew = True            # a held object turns with the gripper in every chain
        self.p = self.sim.p
        self.pose_steps = PoseSteps(self.env, errors=True)
        self.options = dict(DEFAULTS, **setup.get("composition", {}))
        self.test = setup["goal_test"]
        self.gripper_at = float(setup.get("gripper_at_distance") or 0.02)

    def observe(self) -> np.ndarray:
        observation = self.sim.get_observation()
        self.sim._observation = observation
        return np.asarray(self.sim.flatten_obs(observation.copy()), dtype=np.float32)

    def episode(self, policies: dict, chain: str, scene: dict, index: int, actions: str, single: bool, code: int, interface: dict) -> dict:
        from myGym.gpu.experiment_pybullet import least_squares_motors
        from myGym.protoaction.common import quiet
        from myGym.protoaction.scenes import draw_scene
        sim, p, options, test = self.sim, self.p, self.options, self.test
        with quiet():
            draw_scene(self.env, 10_000 + index)
            actual, goal = sim.task_objects["actual_state"].uid, sim.task_objects["goal_state"].uid
            position, orientation = p.getBasePositionAndOrientation(actual)
            rest = position[2]
            p.resetBasePositionAndOrientation(actual, list(scene["object_xy"]) + [rest], orientation)
            p.resetBaseVelocity(actual, [0, 0, 0], [0, 0, 0])
            place = np.array(scene["place"], dtype=np.float64)
            place[2] = rest + float(options["place_lift"])
            final = np.array(scene["final"], dtype=np.float64)
            # a rotate that ends the chain goes for the floating target, any other part for the place target
            target = lambda stage: final if chain[stage] in FINAL_LETTERS and stage == len(chain) - 1 else place
            show = lambda pose: p.resetBasePositionAndOrientation(goal, pose[:3].tolist(), pose[3:7].tolist())
            show(target(0))
            observation = self.observe()
            stage, resting, steps_in = 0, 0, [0] * len(chain)
            limit = int(options["steps_per_protoaction"]) * len(chain)
            torch.manual_seed(10_000 + index)
            success = False
            for step in range(1, limit + 1):
                letter = chain[stage]
                steps_in[stage] += 1
                kind = "joints" if single else interface.get(letter, "pose" if letter in POSE_LETTERS else "joints")
                policy = policies[SINGLE if single else LETTERS[letter]]
                seen = observation
                if single:
                    seen = np.concatenate([observation, np.eye(code, dtype=np.float32)[min(stage, code - 1)]])
                if kind == "pose":
                    numbers = torch.as_tensor(observation)[None]
                    way = way_to_goal(numbers[:, 0:7], numbers[:, 7:14], numbers[:, 17:21])[0].numpy()
                    motors = least_squares_motors(self.pose_steps, policy.numbers(np.concatenate([seen, way]), actions == "mean").numpy().astype(np.float64))
                else:
                    motors = policy.predict(seen, deterministic=(actions == "mean"))[0]
                sim._apply_action_robot(motors)
                observation = self.observe()
                # the milestone of the active part (CompositionEnv._milestone)
                object_position, target_position, gripper = observation[0:3], observation[7:10], observation[14:17]
                metric, start = float(observation[38]), observation[39:42]
                held = len(sim.robot.magnetized_objects) > 0
                open_, closed = metric >= HOLD_OPEN, metric <= HOLD_CLOSED
                near = np.linalg.norm(object_position - target_position) <= test["position"]
                on_table = np.linalg.norm(object_position[:2] - target_position[:2]) <= test["position"]
                speed = float(np.linalg.norm(p.getBaseVelocity(actual)[0]))
                resting = resting + 1 if (not held and open_ and on_table and speed < float(options["rest_speed"])) else 0
                if letter == "A":
                    passed = np.linalg.norm(gripper - object_position) < self.gripper_at and open_
                elif letter == "G":
                    passed = held and closed
                elif letter in "MF":
                    passed = held and near
                elif letter == "D":
                    passed = resting >= int(options["rest_steps"])
                elif letter == "W":
                    passed = np.linalg.norm(gripper - start) <= float(options["withdraw_distance"]) and open_ and on_table and not held
                else:
                    a, b = observation[3:7].astype(np.float64), observation[10:14].astype(np.float64)
                    angle = 2.0 * np.degrees(np.arccos(min(1.0, abs(float(np.dot(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b))))))
                    passed = near and angle <= test["orientation_deg"]
                if passed:
                    if stage == len(chain) - 1:
                        success = True
                        break
                    stage, resting = stage + 1, 0
                    show(target(stage))
                    observation = self.observe()
        return {"scene": index, "object": scene["object"], "success": bool(success), "steps": step,
                "milestones_passed": len(chain) if success else stage, "steps_in_part": steps_in}

    def close(self) -> None:
        from myGym.protoaction.common import quiet
        with quiet():
            self.env.close()


def evaluate_stage(arguments) -> dict:
    """One method and stage: the networks of the end of the stage on the stored scenes."""
    out, method, seed, index, chain, episodes, actions = arguments
    sys.stdout = open(os.devnull, "w")              # the simulator prints several lines per episode
    torch.set_num_threads(1)
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))     # the PyBullet environment finds some of its files from here
    from myGym.gpu.experiment_pybullet import JointPolicy
    setup = load_experiment(out)
    gpu = setup["gpu"]
    folder = run_folder(out, method, seed)
    with open(os.path.join(folder, "state.json")) as file:
        entry = json.load(file)["stages"][index]
    with open(os.path.join(out, "pybullet_scenes.json")) as file:
        scenes = json.load(file)["chains"][chain][:episodes]
    single = METHODS[method]["kind"] == "single"
    names = [SINGLE] if single else list(dict.fromkeys(LETTERS[letter] for letter in chain))
    started = time.time()
    players, policies, records = {}, None, []
    try:
        for number, scene in enumerate(scenes):
            kind = scene["object"]
            if kind not in players:
                players[kind] = Player(setup, kind, seed)
            player = players[kind]
            if policies is None:
                low, high = player.env.action_space.low, player.env.action_space.high
                policies = {name: JointPolicy(checkpoint.load_network(os.path.join(folder, entry["networks_folder"], f"{name}.pt"))[0], low, high)
                            for name in names}
            records.append(player.episode(policies, chain, scene, number, actions, single, gpu["code"], gpu.get("interface") or {}))
    finally:
        for player in players.values():
            player.close()
    solved = sum(record["success"] for record in records)
    by_milestones = np.bincount([record["milestones_passed"] for record in records], minlength=len(chain) + 1).tolist()
    result = {"method": method, "seed": seed, "stage_index": index, "chain": chain, "actions": actions, "episodes": len(records),
              "success_rate": 100.0 * solved / max(len(records), 1), "episodes_by_milestones": by_milestones,
              "mean_steps": float(np.mean([record["steps"] for record in records])), "gpu_success_rate": entry["end_success"][actions],
              "seconds": round(time.time() - started, 1), "episodes_records": records}
    with open(os.path.join(folder, f"pybullet_stage{index + 1}_{chain}.json"), "w") as file:
        json.dump(result, file)
    return {key: value for key, value in result.items() if key != "episodes_records"}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--methods", nargs="+", default=None, choices=list(METHODS))
    parser.add_argument("--stages", nargs="+", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--actions", default="sampled", choices=["sampled", "mean"])
    parser.add_argument("--jobs", type=int, default=6, help="PyBullet processes at once, at most")
    parser.add_argument("--device", default="cuda", help="device of the GPU environment the stored scenes are read from")
    parser.add_argument("--again", action="store_true", help="evaluate again what has a result")
    args = parser.parse_args(argv)
    out = os.path.abspath(args.out)
    setup = load_experiment(out)
    gpu = setup["gpu"]
    seed = args.seed if args.seed is not None else gpu["seeds"][0]
    store_scenes(out, setup, args.episodes, args.device)
    work = []
    for method in (args.methods or gpu["methods"]):
        path = os.path.join(run_folder(out, method, seed), "state.json")
        if not os.path.exists(path):
            continue
        with open(path) as file:
            stages = json.load(file)["stages"]
        for index, entry in enumerate(stages):
            chain = entry["chain"]
            if args.stages and chain not in args.stages:
                continue
            if args.again or not os.path.exists(os.path.join(run_folder(out, method, seed), f"pybullet_stage{index + 1}_{chain}.json")):
                work.append((out, method, seed, index, chain, args.episodes, args.actions))
    from myGym.gpu.experiment_pybullet import processes_that_fit
    processes = processes_that_fit(args.jobs, len(work))
    print(f"{len(work)} evaluations in PyBullet, {processes} at once", flush=True)
    import multiprocessing
    started = time.time()
    with multiprocessing.get_context("spawn").Pool(processes, maxtasksperchild=1) as pool:
        for done, result in enumerate(pool.imap_unordered(evaluate_stage, work), start=1):
            print(f"{time.strftime('%H:%M:%S')} {done}/{len(work)} {result['method']} {result['chain']}: {result['success_rate']:.0f} % in PyBullet "
                  f"({result['gpu_success_rate']:.1f} % in the GPU simulator), episodes by milestones passed {result['episodes_by_milestones']} "
                  f"({result['seconds']:.0f} s)", flush=True)
    print(f"Done in {(time.time() - started) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
