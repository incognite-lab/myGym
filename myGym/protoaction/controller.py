"""
Scripted controller for the feasibility check of a chain.

It drives the gripper by inverse kinematics to the pose each primitive of the chain aims at, the way
the oraculum of test.py does, and it also commands the orientation in primitives that turn the
object (the oraculum sets the position only, so it cannot solve a chain with Rotate). A chain is
feasible when this controller solves most random scenes; nothing is learned here.
"""
import numpy as np

from myGym.protoaction.common import chain_arguments, make_env, quiet, scene_of

CONTROL_MODE = "absolute_gripper"


def scripted_action(env):
    """Action of the scripted controller for the current state: target pose of the active primitive."""
    env = env.unwrapped
    reward = env.reward
    params = reward.protoreward_params(reward.network_names[reward.owner])
    target = reward.last_result["goal_state"]
    gripper = list(env.robot.gripper_dict[params["gripper"]])
    if params["rot"]:
        # 3 numbers of position, 4 of the orientation the held object should get, then the gripper
        return list(target[:3]) + list(target[3:7]) + gripper
    return list(target[:3]) + gripper


def run_episode(env):
    """Run one episode with the scripted controller. Returns a dict with the outcome."""
    unwrapped = env.unwrapped
    with quiet():
        env.reset()
        scene = scene_of(env)
        info, steps, reached = {"f": 1}, 0, 0
        for steps in range(1, unwrapped.max_episode_steps + 1):
            _, _, terminated, truncated, info = env.step(scripted_action(env))
            reached = max(reached, unwrapped.reward.owner)
            if terminated or truncated:
                break
    observation = info["o"]
    task = unwrapped.task
    return {
        "success": not info["f"],
        "steps": steps,
        "primitives_reached": reached + 1,
        "object": scene["object"],
        "scene": scene,
        "position_error": float(task.calc_distance(observation["goal_state"], observation["actual_state"])),
        "rotation_error_deg": float(np.degrees(2 * task.calc_rot_quat(observation["goal_state"], observation["actual_state"]))),
    }


def check_feasibility(setup, chain, episodes, seed=0):
    """Let the scripted controller try the chain on random scenes. Returns the list of episode outcomes."""
    import random

    random.seed(seed)
    np.random.seed(seed)
    env = make_env(chain_arguments(setup, chain, algo="multippo", robot_action=CONTROL_MODE, seed=seed))
    try:
        return [run_episode(env) for _ in range(episodes)]
    finally:
        with quiet():
            env.close()
