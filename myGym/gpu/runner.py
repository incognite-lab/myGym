"""
On-policy runner: collects rollouts from a batched environment, trains the network(s), logs,
saves and evaluates. Environment, storage and learner stay on one device; numbers are copied to
the host only for logging, once per iteration.

    env = ToyChainEnv(4096, device="cuda")
    runner = OnPolicyRunner(env, make_config("ppo"), log_dir="trained_models/toy")
    runner.learn(2_000_000)

Algorithms: "ppo", "acktr" (one network for the whole task) and "multippo", "multiacktr" (one
network per entry of env.network_names, chosen in each world by obs["owner"]).
"""
import json
import math
import os
import time
from typing import Optional

import torch

from myGym.gpu import checkpoint
from myGym.gpu.algos import ACKTR_PRESETS, ALGORITHMS, PPO_PRESETS, MultiAlgorithm, MultiPolicy
from myGym.gpu.evaluate import evaluate, write_results
from myGym.gpu.networks import ActorCritic
from myGym.gpu.storage import RolloutStorage


def make_config(algo: str = "ppo", preset: str = "parallel", **overrides) -> dict:
    """
    Settings of a training.

    :param algo: "ppo", "acktr", "multippo" or "multiacktr"
    :param preset: "parallel" (thousands of worlds, short rollouts) or "sb3" (the settings of train.py)
    :param overrides: any key of the returned dictionary; other keys go to the algorithm
        (see the parameters of PPO and ACKTR)
    """
    if algo not in ("ppo", "acktr", "multippo", "multiacktr"):
        raise ValueError(f"unknown algorithm {algo!r}")
    if preset not in PPO_PRESETS:
        raise ValueError(f"unknown preset {preset!r}")
    cfg = dict(algo=algo.replace("multi", ""), multi=algo.startswith("multi"), preset=preset,
               num_steps=PPO_PRESETS[preset]["num_steps"], gamma=0.99, lam=0.95, hidden=(64, 64), activation="tanh",
               init_log_std=0.0, normalize_obs=False, random_episode_start=(preset == "parallel"), seed=0,
               frozen=(), log_interval=1, save_interval=0,
               eval_interval=0, eval_episodes=50, eval_deterministic=True, algo_cfg={})
    if cfg["algo"] == "ppo":
        cfg["algo_cfg"] = {k: v for k, v in PPO_PRESETS[preset].items() if k != "num_steps"}
    else:
        cfg["algo_cfg"] = dict(ACKTR_PRESETS[preset])
    for key, value in overrides.items():
        if value is None:
            continue
        if key in cfg and key != "algo_cfg":
            cfg[key] = value
        elif key == "algo_cfg":
            cfg["algo_cfg"].update(value)
        else:
            cfg["algo_cfg"][key] = value
    return cfg


class OnPolicyRunner:
    """
    :param env: a VecEnv (myGym/gpu/env.py)
    :param cfg: settings from make_config
    :param log_dir: folder for progress.jsonl, evaluation_results.json and the networks
        (<log_dir>/<network name>/model.pt); None for no files
    :param verbose: print a line per logged iteration
    """

    def __init__(self, env, cfg: dict, log_dir: Optional[str] = None, verbose: bool = True):
        self.env, self.cfg, self.log_dir, self.verbose = env, cfg, log_dir, verbose
        self.device = env.device
        torch.manual_seed(cfg["seed"])
        self.multi = bool(cfg["multi"])
        self.network_names = list(env.network_names) if self.multi else ["policy"]
        # an environment whose networks differ in size tells the sizes (see algos/multi.py)
        if self.multi and hasattr(env, "network_shapes"):
            shapes = list(env.network_shapes)
        elif hasattr(env, "single_shape"):
            shapes = [env.single_shape()]
        else:
            shapes = [(env.num_obs, env.num_actions)] * len(self.network_names)
        noise = cfg["init_log_std"]
        noises = [noise.get(name, noise.get("default", 0.0)) if isinstance(noise, dict) else noise for name in self.network_names]
        networks = [ActorCritic(num_obs, num_actions, cfg["hidden"], cfg["activation"], init_log_std, cfg["normalize_obs"]).to(self.device)
                    for (num_obs, num_actions), init_log_std in zip(shapes, noises)]
        self.policy = MultiPolicy(networks)
        self.algorithm = MultiAlgorithm([ALGORITHMS[cfg["algo"]](network, **cfg["algo_cfg"]) for network in networks],
                                        frozen=cfg["frozen"])
        self.storage = RolloutStorage(env.num_envs, cfg["num_steps"], env.num_obs, env.num_actions, self.device)
        self.total_steps = 0
        self.iteration = 0
        self.best_success = -math.inf
        self.last_evaluation = None
        n = env.num_envs
        self._returns = torch.zeros(n, device=self.device)
        self._lengths = torch.zeros(n, device=self.device)
        self._sums, self._episodes = {}, torch.zeros((), device=self.device)
        if log_dir is not None:
            os.makedirs(log_dir, exist_ok=True)
            with open(os.path.join(log_dir, "train_gpu.json"), "w") as f:
                json.dump({**cfg, "network_names": self.network_names, "num_envs": env.num_envs,
                           "num_obs": env.num_obs, "num_actions": env.num_actions, "device": str(self.device),
                           "env": type(env).__name__}, f, indent=4, default=list)

    # ---- collecting ------------------------------------------------------------------------

    def _owner(self, obs: dict):
        return obs["owner"] if self.multi else None

    def _track(self, rewards, dones, extras) -> None:
        """Statistics of finished episodes, summed on the device until the next log."""
        self._returns += rewards
        self._lengths += 1
        finished = dones.float()
        entries = {"return": self._returns, "length": self._lengths}
        entries.update({name: values.float() for name, values in extras.get("episode", {}).items()})
        for name, values in entries.items():
            self._sums[name] = self._sums.get(name, 0) + (values * finished).sum()
        self._episodes += finished.sum()
        self._returns *= 1 - finished
        self._lengths *= 1 - finished

    @torch.no_grad()
    def collect(self, obs: dict) -> dict:
        """Fill the storage with num_steps steps of every world; returns the observation after them."""
        gamma = self.cfg["gamma"]
        self.storage.clear()
        for _ in range(self.cfg["num_steps"]):
            policy_obs, owner = obs["policy"], self._owner(obs)
            self.policy.update_normalization(policy_obs, owner)
            actions, log_prob, value, mean, std = self.policy.act(policy_obs, owner)
            next_obs, rewards, dones, extras = self.env.step(actions)
            self._track(rewards, dones, extras)
            time_outs = extras.get("time_outs")
            if time_outs is not None:
                # an episode cut by the step limit goes on in principle: add the value of what follows
                final = extras.get("final_obs")
                bootstrap = value if final is None else self.policy.values(final["policy"], self._owner(final))
                rewards = rewards + gamma * bootstrap * time_outs.float()
            self.storage.add(policy_obs, actions, rewards, dones.float(), value, log_prob, mean, std,
                             0 if owner is None else owner)
            obs = next_obs
        last_values = self.policy.values(obs["policy"], self._owner(obs))
        self.storage.compute_returns(last_values, gamma, self.cfg["lam"])
        return obs

    # ---- training --------------------------------------------------------------------------

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def learn(self, total_timesteps: int) -> dict:
        """Train for (at least) total_timesteps environment steps. Returns the last logged numbers."""
        cfg, env = self.cfg, self.env
        per_iteration = cfg["num_steps"] * env.num_envs
        iterations = max(1, math.ceil(total_timesteps / per_iteration))
        if cfg.get("random_episode_start"):
            env.randomize_episode_starts()
        obs = env.get_observations()
        record, started = {}, time.perf_counter()
        steps_at_start, next_eval = self.total_steps, cfg["eval_interval"]
        for i in range(iterations):
            t0 = time.perf_counter()
            obs = self.collect(obs)
            self._sync()
            t1 = time.perf_counter()
            statistics = self.algorithm.update(self.storage, progress_remaining=1 - i / iterations)
            self._sync()
            t2 = time.perf_counter()
            self.total_steps += per_iteration
            self.iteration += 1
            if cfg["log_interval"] and (self.iteration % cfg["log_interval"] == 0 or i == iterations - 1):
                record = self._log(statistics, t1 - t0, t2 - t1, time.perf_counter() - started, steps_at_start)
            done = self.total_steps - steps_at_start
            if cfg["eval_interval"] and (done >= next_eval or i == iterations - 1):
                next_eval += cfg["eval_interval"]
                self.evaluate()
                if cfg.get("random_episode_start"):
                    env.randomize_episode_starts()
                obs = env.get_observations()
            if cfg["save_interval"] and self.iteration % cfg["save_interval"] == 0:
                self.save()
        self.save()
        return record

    def _log(self, statistics: dict, collect_time: float, learn_time: float, elapsed: float, steps_at_start: int) -> dict:
        per_iteration = self.cfg["num_steps"] * self.env.num_envs
        record = {"iteration": self.iteration, "steps": self.total_steps, "time": round(elapsed, 2),
                  "fps": round((self.total_steps - steps_at_start) / max(elapsed, 1e-9)),
                  "collect_fps": round(per_iteration / max(collect_time, 1e-9)),
                  "collect_time": round(collect_time, 4), "learn_time": round(learn_time, 4)}
        episodes = float(self._episodes)
        record["episodes"] = int(episodes)
        if episodes > 0:
            for name, total in self._sums.items():
                record[f"ep_{name}"] = float(total) / episodes
            self._sums, self._episodes = {}, torch.zeros((), device=self.device)
        for k, numbers in statistics.items():
            for name, value in numbers.items():
                value = float(value) if value is not None else float("nan")
                record[f"{self.network_names[k]}/{name}"] = value
            record[f"{self.network_names[k]}/std"] = float(self.policy.networks[k].log_std.detach().exp().mean())
        if self.log_dir is not None:
            with open(os.path.join(self.log_dir, "progress.jsonl"), "a") as f:
                f.write(json.dumps(record) + "\n")
        if self.verbose:
            parts = [f"it {record['iteration']:5d}", f"steps {record['steps']:>10,d}", f"fps {record['fps']:>9,d}"]
            for name, label, form in (("ep_return", "return", "{:8.3f}"), ("ep_length", "len", "{:6.1f}"),
                                      ("ep_success", "success", "{:5.2f}"), ("ep_subgoals", "subgoals", "{:5.2f}")):
                if name in record:
                    parts.append(f"{label} " + form.format(record[name]))
            parts.append(f"collect {collect_time:.2f}s learn {learn_time:.2f}s")
            print(" | ".join(parts), flush=True)
        return record

    # ---- evaluation and files --------------------------------------------------------------

    def evaluate(self, episodes: Optional[int] = None, deterministic: Optional[bool] = None) -> dict:
        """Evaluate in the training environment (its running episodes are reset)."""
        results = evaluate(self.env, self.policy, episodes or self.cfg["eval_episodes"],
                           self.cfg["eval_deterministic"] if deterministic is None else deterministic, multi=self.multi)
        self._returns.zero_()
        self._lengths.zero_()
        self.last_evaluation = results
        if self.verbose:
            shown = ", ".join(f"{name} {value:.3g}" for name, value in results.items()
                              if name in ("success_rate", "mean_reward", "mean_steps_num", "mean subgoals finished"))
            print(f"evaluation after {self.total_steps:,d} steps ({results['n_eval_episodes']} episodes): {shown}", flush=True)
        if self.log_dir is not None:
            write_results(self.log_dir, self.total_steps, results)
        score = results.get("success_rate", results["mean_reward"])
        if score > self.best_success:
            self.best_success = score
            self.save("best_model.pt")
        return results

    def save(self, file_name: str = "model.pt") -> None:
        """Write every network to <log_dir>/<network name>/<file_name>."""
        if self.log_dir is None:
            return
        for name, network, algorithm in zip(self.network_names, self.policy.networks, self.algorithm.algorithms):
            checkpoint.save_network(os.path.join(self.log_dir, name, file_name), network, algorithm.optimizer,
                                    extra={"steps": self.total_steps, "iteration": self.iteration,
                                           "algo": self.cfg["algo"], "network": name})

    def load(self, folder: str, file_name: str = "model.pt", networks=None) -> None:
        """Load networks (all, or those named) with their optimizer state from a run folder."""
        for name, network, algorithm in zip(self.network_names, self.policy.networks, self.algorithm.algorithms):
            if networks is not None and name not in networks:
                continue
            # on the CPU first; load_state_dict moves everything to the parameters' device
            data = torch.load(os.path.join(folder, name, file_name), map_location="cpu", weights_only=False)
            network.load_state_dict(data["model"])
            if data.get("optimizer") is not None and data["extra"].get("algo") == self.cfg["algo"]:
                algorithm.optimizer.load_state_dict(data["optimizer"])
