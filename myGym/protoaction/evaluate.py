"""
Evaluation on stored scenes. Success is what the environment reports: the goal test of the setup
for the three tasks, the end of the chain for the stages A and AG.

Actions are "sampled" from the policy, the way myGym's own evaluation does it and the way the policy
acted in training, or they are its "mean" (setup: evaluation.actions). Sampling is seeded by the
scene, and the random generators are put back afterwards, so a network and a scene always give the
same episode and evaluation changes nothing in the training that goes on after it. The two differ
most for chains: a network that acts with its mean can stay just outside the distance at which the
chain goes on to the next network, where sampled actions cross it.
"""
import numpy as np
import torch

from myGym.protoaction.common import SetupError, primitive_names, quiet
from myGym.protoaction.models import PPO_NETWORK
from myGym.protoaction.scenes import check_scene, draw_scene


ACTIONS = ("sampled", "mean")


def action_mode(setup):
    """How the evaluations of this setup pick actions; "mean" when the setup does not say."""
    mode = setup["evaluation"].get("actions", "mean")
    if mode not in ACTIONS:
        raise SetupError(f'"actions" of the evaluation must be one of {ACTIONS}, got: {mode!r}')
    return mode


def act(policies, chain, env, observation, actions="mean"):
    """Action of the network in charge: PPO's single network, or the ProtoAction the chain is at."""
    if PPO_NETWORK in policies:
        policy = policies[PPO_NETWORK]
    else:
        policy = policies[primitive_names(chain)[env.unwrapped.reward.current_network]]
    action, _ = policy.predict(observation, deterministic=(actions == "mean"))
    return action


def run_episode(policies, chain, env, scene, actions="mean"):
    """One evaluation episode on a stored scene. Returns its record."""
    if actions not in ACTIONS:
        raise ValueError(f"actions must be one of {ACTIONS}, got: {actions!r}")
    unwrapped = env.unwrapped
    networks = len(chain)
    observation, info = draw_scene(env, scene["seed"])
    check_scene(env, scene)
    steps_in = np.zeros(networks, dtype=int)
    reached, total_reward, terminated, truncated = 0, 0.0, False, False
    sampling = torch.get_rng_state()   # training samples its actions from this generator
    torch.manual_seed(scene["seed"])
    try:
        with quiet():
            while not (terminated or truncated):
                action = act(policies, chain, env, observation, actions)
                steps_in[unwrapped.reward.current_network] += 1
                observation, reward, terminated, truncated, info = env.step(action)
                total_reward += float(reward)
                reached = max(reached, unwrapped.reward.owner)
    finally:
        torch.set_rng_state(sampling)
    success = bool(terminated and not info["f"])
    final = info["o"]
    task = unwrapped.task
    return {
        "seed": scene["seed"],
        "success": success,
        "steps": int(steps_in.sum()),
        "steps_in_primitive": steps_in.tolist(),
        # a primitive counts as finished when the chain moved past it; the last one when the episode succeeded
        "primitives_finished": int(networks if success else reached),
        "reward": total_reward,
        "position_error": float(task.calc_distance(final["goal_state"], final["actual_state"])),
        "rotation_error_deg": float(np.degrees(2 * task.calc_rot_quat(final["goal_state"], final["actual_state"]))),
    }


def summarize(chain, episodes):
    """Numbers of one evaluation from its episode records."""
    networks = len(chain)
    count = len(episodes)
    return {
        "chain": chain,
        "episodes": count,
        "successes": int(sum(e["success"] for e in episodes)),
        "success_rate": 100.0 * sum(e["success"] for e in episodes) / count,
        "mean_steps": float(np.mean([e["steps"] for e in episodes])),
        "mean_steps_in_primitive": np.mean([e["steps_in_primitive"] for e in episodes], axis=0).tolist(),
        "primitives_finished_pct": 100.0 * sum(e["primitives_finished"] for e in episodes) / (networks * count),
        "mean_reward": float(np.mean([e["reward"] for e in episodes])),
        "std_reward": float(np.std([e["reward"] for e in episodes])),
        "mean_position_error": float(np.mean([e["position_error"] for e in episodes])),
        "mean_rotation_error_deg": float(np.mean([e["rotation_error_deg"] for e in episodes])),
    }


def evaluate(policies, chain, env, scenes, stop_below=None, actions="mean"):
    """
    Evaluate the networks on the stored scenes of the chain. Returns (summary, episode records).

    actions: "sampled" or "mean" (see the top of this file).

    stop_below: a success rate in %. The evaluation stops as soon as that rate can no longer be
    reached, and the summary then has "complete": False. Used only to decide whether a curriculum
    stage is learned; evaluations that are reported always run all scenes.
    """
    episodes = []
    allowed_failures = None if stop_below is None else int(np.floor(len(scenes) * (1 - stop_below / 100.0) + 1e-9))
    failures = 0
    for scene in scenes:
        episodes.append(run_episode(policies, chain, env, scene, actions))
        failures += not episodes[-1]["success"]
        if allowed_failures is not None and failures > allowed_failures:
            break
    summary = summarize(chain, episodes)
    summary["actions"] = actions
    summary["complete"] = len(episodes) == len(scenes)
    if not summary["complete"]:
        summary["success_rate_at_most"] = 100.0 * (len(scenes) - failures) / len(scenes)
    return summary, episodes
