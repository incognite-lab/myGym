#!/usr/bin/env python3
"""
Evaluate networks trained with train_gpu.py: in the simulator they were trained in, or the same
networks in another one (trained on the GPU in Bullet 4, tested in PyBullet).

    python test_gpu.py -l trained_models/gpu/<run>                     as trained, 100 episodes
    python test_gpu.py -l <run> --env pybullet -n 12 -e 100            the same networks in PyBullet
    python test_gpu.py -l <run> --deterministic 1                      mean actions instead of sampled ones

The task (config file, replaced entries, action normalisation) is read from <run>/task.json;
--override adds to the replaced entries. The result is printed and written to <run>/test_<env>.json.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from myGym.gpu.evaluate import evaluate
from myGym.gpu.runner import OnPolicyRunner
from train_gpu import make_env, parse_settings

#: entries of <run>/train_gpu.json that describe the run and are not settings of the runner
DESCRIPTION = ("network_names", "num_envs", "num_obs", "num_actions", "device", "env")


def main():
    parser = argparse.ArgumentParser(description="Evaluate networks trained with train_gpu.py")
    parser.add_argument("-l", "--logdir", required=True, help="folder of the run")
    parser.add_argument("--env", default=None, choices=["toy", "pybullet", "bullet4"], help="simulator (default: the one of the training)")
    parser.add_argument("-cfg", "--config", default=None, help="myGym config file (default: the one of the training)")
    parser.add_argument("--override", nargs="*", default=[], metavar="KEY=VALUE", help="entries of the myGym config to replace")
    parser.add_argument("-n", "--num_envs", type=int, default=None, help="number of worlds (default: 12 for pybullet, else up to 4096)")
    parser.add_argument("-e", "--eval_episodes", type=int, default=100)
    parser.add_argument("--deterministic", type=int, default=0, choices=[0, 1], help="1: mean actions, 0: sampled actions (as train.py evaluates)")
    parser.add_argument("--file", default="model.pt", help="model.pt (end of the training) or best_model.pt")
    parser.add_argument("--device", default="auto", help="cuda, cpu or auto")
    parser.add_argument("-sd", "--seed", type=int, default=1000)
    args = parser.parse_args()

    with open(os.path.join(args.logdir, "train_gpu.json")) as file:
        saved = json.load(file)
    task_file = os.path.join(args.logdir, "task.json")
    task = {}
    if os.path.exists(task_file):
        with open(task_file) as file:
            task = json.load(file)
    env_name = args.env or task.get("env")
    if env_name is None:
        raise SystemExit(f"{task_file} is missing: say where to test with --env and -cfg")
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() and env_name != "pybullet" else "cpu"
    overrides = dict(task.get("override", {}), **parse_settings(args.override))
    num_envs = args.num_envs or (12 if env_name == "pybullet" else min(4096, args.eval_episodes))
    env = make_env(argparse.Namespace(env=env_name, config=args.config or task.get("config"), num_envs=num_envs, seed=args.seed,
                                      override=[], normalize_actions=int(task.get("normalize_actions", False)),
                                      switch_penalty=int(task.get("switch_penalty", 1)),
                                      toy_dim=task.get("toy_dim", 2), toy_stages=task.get("toy_stages", 1),
                                      toy_episode=task.get("toy_episode", 100)), device, overrides)
    cfg = {key: value for key, value in saved.items() if key not in DESCRIPTION}
    if (env.num_obs, env.num_actions) != (saved["num_obs"], saved["num_actions"]):
        raise SystemExit(f"the task has {env.num_obs} observations and {env.num_actions} actions, the networks "
                         f"{saved['num_obs']} and {saved['num_actions']}")
    if cfg["multi"] and list(env.network_names) != list(saved["network_names"]):
        raise SystemExit(f"the task's networks {env.network_names} are not those of the run {saved['network_names']}")
    runner = OnPolicyRunner(env, cfg, log_dir=None, verbose=False)
    runner.load(args.logdir, args.file)
    torch.manual_seed(args.seed)
    started = time.perf_counter()
    with torch.no_grad():
        results = evaluate(env, runner.policy, args.eval_episodes, bool(args.deterministic), multi=runner.multi)
    results.update({"env": env_name, "file": args.file, "num_envs": num_envs, "seconds": round(time.perf_counter() - started, 1),
                    "override": overrides})
    env.close()
    shown = ", ".join(f"{name} {value:.4g}" for name, value in results.items()
                      if name in ("success_rate", "mean subgoals finished", "mean_reward", "mean_steps_num", "mean_distance_error"))
    print(f"test_gpu: {args.logdir} in {env_name}, {args.eval_episodes} episodes, "
          f"{'mean' if args.deterministic else 'sampled'} actions: {shown}")
    path = os.path.join(args.logdir, f"test_{env_name}{'_deterministic' if args.deterministic else ''}.json")
    with open(path, "w") as file:
        json.dump(results, file, indent=4)
    print(f"written to {path}")


if __name__ == "__main__":
    main()
