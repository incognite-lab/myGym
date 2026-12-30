"""
Evaluation of a policy in a batched environment, with results in the format of train.py's
evaluation_results.json.

Every world plays a fixed number of episodes (the first ones it finishes), so short episodes are
not over-represented, as in Stable-Baselines3's evaluate_policy.
"""
import json
import os

import torch


@torch.no_grad()
def evaluate(env, policy, episodes: int, deterministic: bool = True, multi: bool = True) -> dict:
    """
    :param env: a VecEnv (it is reset before and left reset after the evaluation)
    :param policy: a MultiPolicy
    :param episodes: number of episodes to play
    :param deterministic: act with the mean action instead of a sampled one
    :param multi: route worlds to networks by obs["owner"] (False: one network for everything)
    :return: numbers of the evaluation; statistics that the environment reports per episode in
        extras["episode"] appear as "mean_<name>"
    """
    n, device = env.num_envs, env.device
    quota = torch.full((n,), episodes // n, dtype=torch.long, device=device)
    quota[: episodes % n] += 1
    played = torch.zeros(n, dtype=torch.long, device=device)
    returns = torch.zeros(n, device=device)
    lengths = torch.zeros(n, device=device)
    sums, return_squares = {}, torch.zeros((), device=device)

    def add(name, values, counted):
        sums[name] = sums.get(name, 0) + (values * counted).sum()

    obs = env.reset()
    limit = int(quota.max().item()) * (env.max_episode_length + 1) + 1
    for _ in range(limit):
        owner = obs["owner"] if multi else None
        actions = policy.act(obs["policy"], owner, deterministic=deterministic)[0]
        obs, rewards, dones, extras = env.step(actions)
        returns += rewards
        lengths += 1
        counted = (dones & (played < quota)).float()
        add("return", returns, counted)
        add("length", lengths, counted)
        return_squares += (returns ** 2 * counted).sum()
        for name, values in extras.get("episode", {}).items():
            add(name, values.float(), counted)
        played += dones.long()
        returns = returns * (~dones)
        lengths = lengths * (~dones)
        if bool((played >= quota).all()):
            break
    env.reset()

    count = float(episodes)
    means = {name: float(total) / count for name, total in sums.items()}
    variance = max(float(return_squares) / count - means["return"] ** 2, 0.0)
    results = {"n_eval_episodes": episodes, "deterministic": deterministic, "mean_reward": means.pop("return"),
               "std_reward": variance ** 0.5, "mean_steps_num": means.pop("length")}
    if "success" in means:
        results["success_rate"] = 100.0 * means.pop("success")
        results["success_episodes_num"] = round(results["success_rate"] * count / 100.0)
    if "subgoals" in means:
        results["mean subgoals finished"] = 100.0 * means.pop("subgoals") / max(env.num_networks, 1)
    if "distance_error" in means:
        results["mean_distance_error"] = means.pop("distance_error")
    results.update({f"mean_{name}": value for name, value in means.items()})
    results["number of networks"] = len(policy)
    return results


def write_results(folder: str, steps: int, results: dict) -> str:
    """Add an evaluation to <folder>/evaluation_results.json (values as strings, as train.py writes them)."""
    path = os.path.join(folder, "evaluation_results.json")
    data = {}
    if os.path.exists(path):
        with open(path) as f:
            data = json.load(f)
    entry = {"episode": str(steps)}
    for name, value in results.items():
        entry[name] = f"{value:.4g}" if isinstance(value, float) else str(value)
    data[f"evaluation_after_{steps}_steps"] = entry
    with open(path, "w") as f:
        json.dump(data, f, indent=4)
    return path
