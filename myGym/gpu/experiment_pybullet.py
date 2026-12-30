"""
The networks of the GPU experiment (myGym/gpu/experiment.py) in PyBullet, on the stored scenes of the
PyBullet experiment: the same scenes, goal test and evaluation code (myGym/protoaction/evaluate.py) as
the networks trained in PyBullet were measured with.

    python -m myGym.gpu.experiment_pybullet --out <GPU experiment folder> --scenes <folder with scenes_AGM.json ...>
           [--methods ...] [--seeds ...] [--jobs 10] [--actions sampled mean] [--episodes 100] [--ik same pybullet]
           [--no-videos]

A network that commands joint targets gets the 42 numbers of PyBullet's observation; its output between
-1 and 1 is stretched to the action range, as in the GPU environment. A network that commands pose steps
gets the 12 numbers of the way to the goal added (PoseSteps.observation). How its pose step becomes joint
targets is chosen by --ik:

    same      one damped least-squares step on PyBullet's Jacobian: what the GPU environment does
    pybullet  PyBullet's own inverse kinematics, as the networks trained in PyBullet use it (PoseSteps.motors)

Results go to <run>/pybullet_<chain>.json: a summary per kind of actions and inverse kinematics, and the
record of every episode.

After the evaluation of a run and task, one solved and one unsolved episode of it (when there is one) are
stored as videos in <run>/videos/, listed in <run>/videos/examples_<chain>.json: the first of each kind
among the stored scenes of the evaluation with sampled actions (myGym/gpu/experiment_video.py). A run that
has its evaluation but no examples gets only the examples. --no-videos leaves them out.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

from myGym.gpu import checkpoint
from myGym.gpu.experiment import METHODS, SINGLE, TASKS, jobs_of, load_experiment, run_folder

DAMPING = 0.02
MEMORY_PER_PROCESS = 1.6e9      # bytes one PyBullet process needs at most (evaluation, then a long episode as video)


def processes_that_fit(wanted: int, work: int) -> int:
    """The processes to run at once: as many as asked for, as there is work for and as fit into the free memory."""
    count = max(1, min(wanted, work))
    try:
        with open("/proc/meminfo") as file:
            available = next(int(line.split()[1]) * 1024 for line in file if line.startswith("MemAvailable"))
    except (OSError, StopIteration):
        return count
    return max(1, min(count, int(available // MEMORY_PER_PROCESS)))


class JointPolicy:
    """A GPU network that commands joint targets, with the predict() of a Stable-Baselines3 policy."""

    def __init__(self, network, low, high):
        self.network = network
        self.offset = torch.as_tensor((np.asarray(high) + np.asarray(low)) / 2.0, dtype=torch.float32)
        self.scale = torch.as_tensor((np.asarray(high) - np.asarray(low)) / 2.0, dtype=torch.float32)
        self.low, self.high = np.asarray(low, dtype=np.float64), np.asarray(high, dtype=np.float64)

    @torch.no_grad()
    def numbers(self, observation, deterministic):
        seen = torch.as_tensor(np.asarray(observation, dtype=np.float32))[None, :self.network.num_obs]
        mean, std, _ = self.network(seen)
        return (mean if deterministic else mean + std * torch.randn_like(mean))[0]

    def predict(self, observation, deterministic=False):
        motors = (self.offset + self.scale * self.numbers(observation, deterministic)).numpy().astype(np.float64)
        return np.clip(motors, self.low, self.high), None


class PosePolicy(JointPolicy):
    """A GPU network that commands pose steps."""

    def __init__(self, network, pose_steps, same_ik: bool):
        self.network, self.pose_steps, self.same_ik = network, pose_steps, same_ik

    def predict(self, observation, deterministic=False):
        numbers = self.numbers(self.pose_steps.observation(observation), deterministic).numpy().astype(np.float64)
        return (least_squares_motors(self.pose_steps, numbers) if self.same_ik else self.pose_steps.motors(numbers)), None


def least_squares_motors(pose_steps, action) -> np.ndarray:
    """PoseSteps.motors with the inverse kinematics of the GPU environment: one damped least-squares step on the Jacobian."""
    robot = pose_steps.robot
    p, uid = robot.p, robot.robot_uid
    movable = [i for i in range(p.getNumJoints(uid)) if p.getJointInfo(uid, i)[3] > -1]
    angles = [p.getJointState(uid, i)[0] for i in movable]
    zeros = [0.0] * len(movable)
    linear, angular = p.calculateJacobian(uid, robot.end_effector_index, [0.0, 0.0, 0.0], angles, zeros, zeros)
    columns = [movable.index(i) for i in robot.motor_indices]
    jacobian = np.vstack([np.asarray(linear), np.asarray(angular)])[:, columns]
    step = np.clip(np.asarray(action, dtype=np.float64)[:6], -1.0, 1.0)
    wanted = np.concatenate([pose_steps.shift * step[:3], pose_steps.turn * step[3:6]])
    change = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + DAMPING ** 2 * np.eye(6), wanted)
    now = np.array([angles[c] for c in columns])
    joints = np.clip(now + change, robot.joints_limits[0], robot.joints_limits[1])
    gripper = pose_steps.gripper_low + (np.clip(action[6:], -1.0, 1.0) + 1.0) / 2.0 * (pose_steps.gripper_high - pose_steps.gripper_low)
    return np.concatenate([joints, pose_steps.fast, pose_steps.strong, gripper])


def apply_setup_rules(env, setup: dict) -> None:
    """Settings of a GPU experiment for which the PyBullet environment has no argument."""
    if setup.get("held_object_turns") == "always":
        # a held object turns with the gripper in every chain (GymEnv.set_task_chain: only in chains with Rotate)
        env.unwrapped.robot.orientation_in_rew = True


def evaluate_run(out: str, scenes_dir: str, job, chain: str, actions, episodes: int, iks) -> dict:
    """One run's final networks on the stored scenes of one chain."""
    torch.set_num_threads(1)
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))    # the PyBullet environment finds some of its files from here
    from myGym.gpu.envs.chain_reward import LETTERS
    from myGym.protoaction.common import chain_arguments, make_env, quiet
    from myGym.protoaction.evaluate import evaluate
    from myGym.protoaction.models import PPO_NETWORK
    from myGym.protoaction.rotate_pose import PoseSteps
    from myGym.protoaction.scenes import load_scene_list
    method, task, seed = job
    folder = run_folder(out, method, task, seed)
    setup = load_experiment(out)
    multi = METHODS[method]["kind"] != "single"
    names = [LETTERS[letter] for letter in chain] if multi else [SINGLE]
    networks = {name: checkpoint.load_network(os.path.join(folder, "final", f"{name}.pt"))[0] for name in names}
    env = make_env(chain_arguments(setup, chain, "multippo", seed=seed))
    apply_setup_rules(env, setup)
    low, high = env.action_space.low, env.action_space.high
    pose_steps = PoseSteps(env, errors=True)
    pose_numbers = pose_steps.numbers
    scenes = load_scene_list(scenes_dir, chain, episodes)
    result = {"method": method, "task": task, "seed": seed, "chain": chain, "scenes": len(scenes), "evaluations": []}
    uses_pose = any(network.num_actions == pose_numbers for network in networks.values())
    started = time.time()
    try:
        for ik in (iks if uses_pose else ["none"]):
            policies = {}
            for name, network in networks.items():
                policy = PosePolicy(network, pose_steps, ik == "same") if network.num_actions == pose_numbers else JointPolicy(network, low, high)
                policies[PPO_NETWORK if name == SINGLE else name] = policy
            for mode in actions:
                summary, records = evaluate(policies, chain, env, scenes, actions=mode)
                result["evaluations"].append(dict(summary, ik=ik, episodes_records=records))
    finally:
        with quiet():
            env.close()
    result["seconds"] = round(time.time() - started, 1)
    with open(os.path.join(folder, f"pybullet_{chain}.json"), "w") as file:
        json.dump(result, file)
    return {"job": job, "chain": chain, "seconds": result["seconds"],
            "success": {f"{e['actions']}/{e['ik']}": e["success_rate"] for e in result["evaluations"]}}


def _work(arguments):
    """One run and task: the evaluation (when asked for), then its example episodes as videos (when asked for)."""
    sys.stdout = open(os.devnull, "w")      # the simulator prints several lines per episode
    out, scenes_dir, job, chain, actions, episodes, iks, evaluation, videos = arguments
    started = time.time()
    result = evaluate_run(out, scenes_dir, job, chain, actions, episodes, iks) if evaluation else {"job": job, "chain": chain, "success": {}}
    if videos:
        from myGym.gpu.experiment_video import describe, record_examples
        try:
            result["videos"] = describe(record_examples(out, scenes_dir, job, chain))
        except Exception as error:      # the evaluation is stored already; the videos are asked for again by the next call
            result["videos"] = f"no videos, {type(error).__name__}: {error}"
    result["seconds"] = time.time() - started
    return result


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="folder of the GPU experiment")
    parser.add_argument("--scenes", required=True, help="folder with the stored scenes of the PyBullet experiment")
    parser.add_argument("--methods", nargs="+", default=None, choices=list(METHODS))
    parser.add_argument("--tasks", nargs="+", default=None, choices=list(TASKS))
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--jobs", type=int, default=10, help="PyBullet processes at once, at most; fewer when the free memory holds fewer")
    parser.add_argument("--actions", nargs="+", default=["sampled"], choices=["sampled", "mean"])
    parser.add_argument("--ik", nargs="+", default=["same"], choices=["same", "pybullet"])
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--again", action="store_true", help="evaluate again what has a result")
    parser.add_argument("--videos", action=argparse.BooleanOptionalAction, default=True,
                        help="store one solved and one unsolved episode of every run and task as videos")
    args = parser.parse_args(argv)
    out = os.path.abspath(args.out)
    setup = load_experiment(out)
    work, evaluations = [], 0
    for job in jobs_of(setup, args.methods, args.tasks, args.seeds):
        folder = run_folder(out, *job)
        if not os.path.exists(os.path.join(folder, "final")):
            continue
        for chain in ([job[1]] if job[1] else (args.tasks or setup["gpu"]["tasks"])):
            evaluation = args.again or not os.path.exists(os.path.join(folder, f"pybullet_{chain}.json"))
            videos = args.videos and (evaluation or not os.path.exists(os.path.join(folder, "videos", f"examples_{chain}.json")))
            if evaluation or videos:
                evaluations += evaluation
                work.append((out, os.path.abspath(args.scenes), job, chain, args.actions, args.episodes, args.ik, evaluation, videos))
    processes = processes_that_fit(args.jobs, len(work))
    print(f"{evaluations} evaluations in PyBullet and {len(work) - evaluations} runs with only videos to store, {processes} at once", flush=True)
    import multiprocessing
    started = time.time()
    with multiprocessing.get_context("spawn").Pool(processes, maxtasksperchild=1) as pool:
        for done, result in enumerate(pool.imap_unordered(_work, work), start=1):
            job = result["job"]
            print(f"{time.strftime('%H:%M:%S')} {done}/{len(work)} {job[0]} {job[1] or 'curriculum'} seed {job[2]}, {result['chain']}: "
                  + ", ".join([f"{name} {rate:.0f} %" for name, rate in result["success"].items()]
                              + ([f"videos: {result['videos']}"] if "videos" in result else [])) + f" ({result['seconds']:.0f} s)", flush=True)
    print(f"Done in {(time.time() - started) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
