#!/usr/bin/env python3
"""
GPU training for myGym: many worlds at once, rollouts and learner on one device
(plan and state: GPU_TRAINING_PLAN.md in the repository root).

    python train_gpu.py --env toy -a ppo -n 4096 -s 2000000                 pure-torch reach task
    python train_gpu.py --env toy -a multiacktr --toy_stages 2 -n 1024      two networks in a chain
    python train_gpu.py --env pybullet -cfg configs/A.json -a ppo -n 12     PyBullet worker processes
    python train_gpu.py --env bullet4 -cfg configs/AGM.json -a multippo -n 4096      Bullet 4 on the GPU
    python train_gpu.py --env bullet4 -cfg configs/AGM.json --override task_type=A   reach only

Algorithms: ppo, acktr (one network), multippo, multiacktr (one network per subtask).
Algorithm settings can be changed with --set key=value (the parameters of myGym.gpu.algos.PPO
and ACKTR, and the keys of myGym.gpu.runner.make_config), e.g. --set learning_rate=3e-4 gamma=0.98

The run folder (-l) gets progress.jsonl, evaluation_results.json, the networks (<network>/model.pt)
and task.json. test_gpu.py evaluates a run folder, also in the other simulator;
python -m myGym.gpu.export writes it in train.py's format for test.py.
Measurements and what was found on the way: docs/gpu_benchmarks.md
"""
import argparse
import ast
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from myGym.gpu.runner import OnPolicyRunner, make_config

#: settings for myGym tasks on the GPU simulator, used unless --set says otherwise.
#: entropy_coef: the rewards of a myGym step are of the order of 0.001, so an entropy bonus of 0.01 outweighs
#:   them and only widens the action noise without end (the actions are clipped, so nothing holds it back).
#: init_log_std: noise of 0.5 at the start, a quarter of the (normalised) action range
#: eval_deterministic: evaluate with sampled actions, as train.py does
BULLET4_SETTINGS = {"entropy_coef": 0.0, "init_log_std": -0.7, "eval_deterministic": False}


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--env", default="toy", choices=["toy", "pybullet", "bullet4"],
                        help="where the worlds are simulated: toy (pure torch), pybullet (worker processes), bullet4 (GPU simulator)")
    parser.add_argument("-cfg", "--config", default=None, help="myGym config file (for --env pybullet and bullet4)")
    parser.add_argument("-a", "--algo", default="ppo", choices=["ppo", "acktr", "multippo", "multiacktr"])
    parser.add_argument("--preset", default=None, choices=["parallel", "sb3"],
                        help="settings: 'parallel' for thousands of worlds (default for toy and bullet4), 'sb3' as train.py (default for pybullet)")
    parser.add_argument("-n", "--num_envs", type=int, default=None, help="number of worlds")
    parser.add_argument("-s", "--steps", type=int, default=None, help="environment steps to train for (all worlds together)")
    parser.add_argument("--num_steps", type=int, default=None, help="steps of each world per update")
    parser.add_argument("--device", default="auto", help="cuda, cpu or auto")
    parser.add_argument("-l", "--logdir", default=None, help="folder of the run")
    parser.add_argument("-sd", "--seed", type=int, default=0)
    parser.add_argument("-ef", "--eval_freq", type=int, default=0, help="evaluate every this many steps (0: only at the end)")
    parser.add_argument("-e", "--eval_episodes", type=int, default=50)
    parser.add_argument("--log_interval", type=int, default=1, help="print every this many updates")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="other settings")
    parser.add_argument("--override", nargs="*", default=[], metavar="KEY=VALUE",
                        help="entries of the myGym config to replace (for --env pybullet and bullet4), values in Python/JSON notation")
    parser.add_argument("--normalize_actions", type=int, default=None, choices=[0, 1],
                        help="1: the networks' outputs -1 ... 1 are stretched to the action range (default for bullet4), "
                             "0: the outputs are the actions themselves, as in train.py (default for pybullet)")
    parser.add_argument("--switch_penalty", type=int, default=0, choices=[0, 1],
                        help="bullet4 only. 0: rewards exactly as in PyBullet. 1: the reward as it was before "
                             "Rewarder._start_stage, where the first step of a new subgoal was charged the jump from the old "
                             "subgoal's distance to the new one's (to show what that does to training)")
    parser.add_argument("--toy_dim", type=int, default=2)
    parser.add_argument("--toy_stages", type=int, default=1)
    parser.add_argument("--toy_episode", type=int, default=100, help="step limit of a toy episode")
    return parser


def parse_settings(pairs) -> dict:
    settings = {}
    for pair in pairs:
        key, _, text = pair.partition("=")
        try:
            settings[key] = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            settings[key] = text
    return settings


def normalize_actions(args) -> bool:
    return bool(args.env == "bullet4" if args.normalize_actions is None else args.normalize_actions)


def make_env(args, device, overrides=None):
    overrides = parse_settings(args.override) if overrides is None else overrides
    if args.env == "toy":
        from myGym.gpu.envs.toy import ToyChainEnv
        return ToyChainEnv(args.num_envs or 4096, device=device, dim=args.toy_dim, stages=args.toy_stages,
                           max_episode_length=args.toy_episode, seed=args.seed)
    if args.config is None:
        raise SystemExit(f"--env {args.env} needs a config: -cfg configs/<name>.json")
    if args.env == "bullet4":
        from myGym.gpu.envs.chain_task import ChainTaskEnv
        return ChainTaskEnv(args.config, args.num_envs or 4096, device=device, seed=args.seed,
                            overrides=overrides, normalize_actions=normalize_actions(args),
                            switch_penalty=bool(getattr(args, "switch_penalty", 0)))
    from myGym.gpu.envs.pybullet_vec import PyBulletVecEnv
    return PyBulletVecEnv(args.config, args.num_envs or 1, device=device, seed=args.seed,
                          overrides=overrides, normalize_actions=normalize_actions(args))


def main():
    args = get_parser().parse_args()
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    env = make_env(args, device)
    preset = args.preset or ("sb3" if args.env == "pybullet" else "parallel")
    settings = dict(BULLET4_SETTINGS) if args.env == "bullet4" and preset == "parallel" else {}
    if settings and not normalize_actions(args):
        settings.pop("init_log_std")  # without normalisation the noise is in rad, rad/s and N·m, as in train.py
    settings.update(parse_settings(args.set))
    cfg = make_config(args.algo, preset, num_steps=args.num_steps, seed=args.seed, eval_interval=args.eval_freq,
                      eval_episodes=args.eval_episodes, log_interval=args.log_interval, **settings)
    logdir = args.logdir or os.path.join("trained_models", "gpu", f"{args.env}_{args.algo}_{time.strftime('%Y%m%d_%H%M%S')}")
    steps = args.steps or 2_000_000
    print(f"train_gpu: {args.algo} ({preset}) on {env.num_envs} worlds of {type(env).__name__}, device {device}, "
          f"{steps:,d} steps, networks {env.network_names if cfg['multi'] else ['policy']}, run folder {logdir}")
    runner = OnPolicyRunner(env, cfg, log_dir=logdir)
    with open(os.path.join(logdir, "task.json"), "w") as file:  # what test_gpu.py needs to build the same task
        json.dump({"env": args.env, "config": args.config, "override": parse_settings(args.override),
                   "normalize_actions": normalize_actions(args), "switch_penalty": args.switch_penalty, "toy_dim": args.toy_dim, "toy_stages": args.toy_stages,
                   "toy_episode": args.toy_episode}, file, indent=4)
    started = time.perf_counter()
    runner.learn(steps)
    elapsed = time.perf_counter() - started
    if not args.eval_freq:
        runner.evaluate()
    print(f"Training time: {elapsed:.1f} s, Training steps: {runner.total_steps}, steps per second: {runner.total_steps / elapsed:,.0f}")
    env.close()


if __name__ == "__main__":
    main()
