"""
myGym's PyBullet environments behind the batched interface: N worker processes, each with one
world of the existing GymEnv built from a myGym config file, exactly as train.py builds it.

Each step a worker sends back only what the runner needs: observation, reward, end of episode,
and the index of the network that acts next (reward.current_network), not the reward object.
This is the reference environment: networks trained in a GPU simulator are checked here, and the
runner's algorithms can be compared with Stable-Baselines3 on the same simulation.
"""
import multiprocessing
import os
import sys

import numpy as np
import torch

from myGym.gpu.env import VecEnv

MYGYM_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # .../myGym/myGym


def load_arguments(config: str, overrides: dict = None) -> dict:
    """The argument dictionary of train.py for a config file (as train.py's main() prepares it)."""
    from myGym import train
    argv, sys.argv = sys.argv, ["train.py", "-cfg", config]
    try:
        arg_dict, _ = train.get_arguments(train.get_parser())
    finally:
        sys.argv = argv
    arg_dict["top_grasp"] = False
    arg_dict.update(overrides or {})
    arg_dict = train.automatic_argument_assignment(arg_dict, keep_logdir=True)
    arg_dict["gui"] = 0
    return arg_dict


def _worker(connection, config, overrides, rank, seed, quiet):
    """One PyBullet world. Commands: ("reset",), ("step", action), ("close",)."""
    sys.path[:0] = [MYGYM_DIR, os.path.dirname(MYGYM_DIR)]
    if quiet:  # the environment and PyBullet print a lot
        null = os.open(os.devnull, os.O_WRONLY)
        os.dup2(null, 1)
        sys.stdout = open(os.devnull, "w")
    try:
        import gymnasium as gym
        import torch as worker_torch
        worker_torch.set_num_threads(1)
        from myGym import train
        from myGym.envs.gym_env import GymEnv

        arg_dict = load_arguments(config, overrides)
        arg_dict["seed"] = seed + rank
        if "Gym-v0" not in gym.registry:
            gym.register("Gym-v0", GymEnv)
        env = train.configure_env(arg_dict, for_train=True)
        raw = env.unwrapped
        low, high = env.action_space.low, env.action_space.high
        names = list(getattr(raw.reward, "network_names", None) or ["policy"])
        observation, _ = env.reset(seed=seed + rank)
        connection.send(("ready", {"num_obs": int(np.asarray(observation).size), "num_actions": int(low.size),
                                   "action_low": low, "action_high": high, "network_names": names,
                                   "max_episode_length": int(arg_dict["max_episode_steps"])}))
        max_owner = 0

        def owner():
            return int(getattr(raw.reward, "current_network", 0))

        while True:
            command = connection.recv()
            if command[0] == "step":
                observation, reward, terminated, truncated, info = env.step(np.clip(command[1], low, high))
                max_owner = max(max_owner, owner())
                done = bool(terminated or truncated)
                final = None
                if done:
                    success = bool(terminated) and not info.get("f", 0)
                    last = getattr(raw.reward, "last_result", None) or {}
                    final = {"obs": np.asarray(observation, dtype=np.float32), "owner": owner(), "success": success,
                             "subgoals": len(names) if success else max_owner,
                             "distance_error": float(last.get("absolute_distance", np.nan))}
                    observation, _ = env.reset()
                    max_owner = 0
                connection.send((np.asarray(observation, dtype=np.float32), float(reward), done,
                                 bool(truncated and not terminated), owner(), final))
            elif command[0] == "reset":
                observation, _ = env.reset()
                max_owner = 0
                connection.send((np.asarray(observation, dtype=np.float32), owner()))
            else:
                env.close()
                break
    except Exception:  # report the error to the parent instead of dying silently
        import traceback
        connection.send(("error", traceback.format_exc()))
    finally:
        connection.close()


class PyBulletVecEnv(VecEnv):
    """
    :param config: path of a myGym config file (configs/*.json), relative to myGym/myGym
    :param num_envs: number of worker processes (one PyBullet world each)
    :param device: device of the returned tensors
    :param seed: world i is seeded with seed + i
    :param overrides: entries of the config to replace, e.g. {"max_episode_steps": 256}
    :param quiet: silence the workers' output
    :param normalize_actions: the networks' outputs -1 ... 1 are stretched to the action range before they
        are clipped (as ChainTaskEnv does with the same option)
    """

    def __init__(self, config: str, num_envs: int = 1, device="cpu", seed: int = 0, overrides: dict = None,
                 quiet: bool = True, normalize_actions: bool = False):
        self.num_envs, self.device = num_envs, torch.device(device)
        self.normalize_actions = bool(normalize_actions)
        context = multiprocessing.get_context("spawn")  # fork is not safe once CUDA is initialised
        self._connections, self._processes = [], []
        for rank in range(num_envs):
            parent, child = context.Pipe()
            process = context.Process(target=_worker, args=(child, config, overrides, rank, seed, quiet), daemon=True)
            process.start()
            child.close()
            self._connections.append(parent)
            self._processes.append(process)
        ready = [self._receive(connection) for connection in self._connections]
        info = ready[0][1]
        self.num_obs, self.num_actions = info["num_obs"], info["num_actions"]
        self.action_low, self.action_high = info["action_low"], info["action_high"]
        self.network_names = info["network_names"]
        self.max_episode_length = info["max_episode_length"]
        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self._obs = None
        self.reset()

    def _receive(self, connection):
        message = connection.recv()
        if isinstance(message, tuple) and message and isinstance(message[0], str) and message[0] == "error":
            self.close()
            raise RuntimeError("a PyBullet worker failed:\n" + message[1])
        return message

    def _tensor(self, rows, dtype=torch.float32):
        return torch.as_tensor(np.asarray(rows), dtype=dtype, device=self.device)

    def get_observations(self):
        return self._obs

    def reset(self):
        for connection in self._connections:
            connection.send(("reset",))
        replies = [self._receive(connection) for connection in self._connections]
        self.episode_length_buf.zero_()
        self._obs = {"policy": self._tensor([r[0] for r in replies]), "owner": self._tensor([r[1] for r in replies], torch.long)}
        return self._obs

    def step(self, actions: torch.Tensor):
        actions = actions.detach().cpu().numpy()
        if self.normalize_actions:
            actions = (self.action_high + self.action_low) / 2.0 + (self.action_high - self.action_low) / 2.0 * actions
        for connection, action in zip(self._connections, actions):
            connection.send(("step", action))
        replies = [self._receive(connection) for connection in self._connections]
        observation, rewards, dones, time_outs, owners, finals = zip(*replies)
        self._obs = {"policy": self._tensor(observation), "owner": self._tensor(owners, torch.long)}
        dones_t = self._tensor(dones, torch.bool)
        final_obs = [f["obs"] if f else o for f, o in zip(finals, observation)]
        final_owner = [f["owner"] if f else w for f, w in zip(finals, owners)]
        extras = {"time_outs": self._tensor(time_outs, torch.bool),
                  "final_obs": {"policy": self._tensor(final_obs), "owner": self._tensor(final_owner, torch.long)},
                  "episode": {name: self._tensor([float(f[name]) if f else 0.0 for f in finals])
                              for name in ("success", "subgoals", "distance_error")}}
        self.episode_length_buf = (self.episode_length_buf + 1) * (~dones_t)
        return self._obs, self._tensor(rewards), dones_t, extras

    def randomize_episode_starts(self) -> None:
        pass  # the workers count their steps themselves

    def close(self):
        for connection in self._connections:
            try:
                connection.send(("close",))
            except (BrokenPipeError, OSError):
                pass
        for process in self._processes:
            process.join(timeout=5)
            if process.is_alive():
                process.terminate()
        self._connections, self._processes = [], []
