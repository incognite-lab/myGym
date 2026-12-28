#!/usr/bin/env python3
"""
Tests of the batched myGym task on the GPU simulator (myGym/gpu/envs/chain_task.py and
chain_reward.py) against the PyBullet environment (envs/gym_env.py).

A scripted controller (PyBullet's inverse kinematics) plays AGM episodes in PyBullet: approach
the object, close the gripper, carry the object to the goal. A few more episodes are played with
random actions. Everything the environment returns is recorded. Then:

    reward        the tensor port of the protorewards gets the recorded observations and has to
                  give the same rewards, network switches and successes
    observation   the batched task is put into recorded states and has to give the same
                  observation vectors, element by element
    replay        the recorded actions are replayed in the GPU simulator from the same start;
                  the end-effector has to follow the same path and the episode has to pass
                  through the same subgoals (two simulators: the tolerances are loose)
    episodes      step limit, same-step reset, the magnet

Usage (from myGym/myGym, in the mygym-gpu environment):
    python unittest/test_gpu_task.py                 on the CPU engine and, if there is one, on the GPU
    python unittest/test_gpu_task.py --device cuda
"""

import argparse
import os
import sys
import traceback

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

from myGym.gpu.envs.chain_reward import ChainReward, subgoals_of

DEVICE = "cpu"  # set by main() for every device in turn
CONFIG = "configs/AGM.json"
EPISODE_STEPS = 400
WORLDS = 16
#: where the pieces are in the observation vector of configs/AGM.json
ACTUAL, GOAL, EFFECTOR, JOINTS, GRIPPER_STATE, INIT = slice(0, 7), slice(7, 14), slice(14, 17), slice(25, 38), 38, slice(39, 42)
ARM = 10

_recorded = None
_envs = {}


# ---- PyBullet side ---------------------------------------------------------------------------------
def record_pybullet(scripted: int = 3, random: int = 2, seed: int = 3):
    """Play episodes in the PyBullet environment; a list of dictionaries with what it returned."""
    global _recorded
    if _recorded is not None:
        return _recorded
    import gymnasium as gym
    from myGym import train
    from myGym.envs.gym_env import GymEnv
    from myGym.gpu.envs.pybullet_vec import load_arguments

    arg_dict = load_arguments(CONFIG, {"max_episode_steps": EPISODE_STEPS})
    arg_dict["seed"] = seed
    if "Gym-v0" not in gym.registry:
        gym.register("Gym-v0", GymEnv)
    env = train.configure_env(arg_dict, for_train=True)
    raw = env.unwrapped
    p, robot = raw.p, raw.robot
    low, high = env.action_space.low, env.action_space.high
    movable = [i for i in range(p.getNumJoints(robot.robot_uid)) if p.getJointInfo(robot.robot_uid, i)[3] > -1]
    lower = [p.getJointInfo(robot.robot_uid, i)[8] for i in movable]
    upper = [p.getJointInfo(robot.robot_uid, i)[9] for i in movable]
    from myGym.utils.helpers import get_gripper_dict
    gripper = get_gripper_dict()[arg_dict["robot"]]
    rng = np.random.default_rng(seed)

    def scripted_action(observation):
        owner = int(raw.reward.current_network)
        target = (observation[GOAL][:3] if owner == 2 else observation[ACTUAL][:3]) + np.array([0.0, 0.0, 0.03])
        rest = [p.getJointState(robot.robot_uid, i)[0] for i in movable]
        angles = p.calculateInverseKinematics(robot.robot_uid, robot.end_effector_index, target.tolist(), lowerLimits=lower,
                                              upperLimits=upper, jointRanges=[u - l for l, u in zip(lower, upper)],
                                              restPoses=rest, maxNumIterations=50)
        fingers = gripper["open"] if owner == 0 else gripper["close"]
        return np.concatenate((angles[:ARM], np.full(ARM, 1.0), np.full(ARM, 300.0), fingers))

    episodes = []
    for index in range(scripted + random):
        observation, _ = env.reset(seed=seed + index)
        observation = np.asarray(observation, dtype=np.float64)
        episode = {"scripted": index < scripted, "first_obs": observation, "obs": [], "actions": [], "rewards": [],
                   "owners": [], "held": [], "terminated": False, "truncated": False}
        hold = None
        for step in range(EPISODE_STEPS + 1):
            if episode["scripted"]:
                action = scripted_action(observation)
            else:
                if step % 20 == 0:  # a new random command every 20 steps, so that the arm moves
                    hold = rng.uniform(low, high)
                action = hold
            action = np.clip(action, low, high).astype(np.float32)
            observation, reward, terminated, truncated, info = env.step(action)
            observation = np.asarray(observation, dtype=np.float64)
            episode["obs"].append(observation)
            episode["actions"].append(action)
            episode["rewards"].append(float(reward))
            episode["owners"].append(int(raw.reward.current_network))
            episode["held"].append(len(robot.magnetized_objects) > 0)
            if terminated or truncated:
                episode["terminated"], episode["truncated"] = bool(terminated), bool(truncated and not terminated)
                episode["success"] = bool(terminated) and not info.get("f", 0)
                break
        for key in ("obs", "actions", "rewards", "owners", "held"):
            episode[key] = np.asarray(episode[key])
        episodes.append(episode)
    env.close()
    _recorded = episodes
    return episodes


def get_env(max_episode_steps: int = EPISODE_STEPS):
    """One batched task per device and episode length (building one takes a few seconds)."""
    from myGym.gpu.envs.chain_task import ChainTaskEnv
    key = (DEVICE, max_episode_steps)
    if key not in _envs:
        _envs[key] = ChainTaskEnv(CONFIG, num_envs=WORLDS, device=DEVICE, seed=1, overrides={"max_episode_steps": max_episode_steps})
    return _envs[key]


def points_of(observations: torch.Tensor) -> torch.Tensor:
    """(N, 42) observations -> the (N, 4, 3) points the protorewards measure between."""
    return torch.stack((observations[:, ACTUAL][:, :3], observations[:, GOAL][:, :3], observations[:, EFFECTOR], observations[:, INIT]), dim=1)


def tensor(values, dtype=torch.float32):
    return torch.as_tensor(np.asarray(values), dtype=dtype, device=DEVICE)


# ---- tests -----------------------------------------------------------------------------------------
def test_recorded_episodes_cover_the_chain():
    """The scripted PyBullet episodes go through approach, grasp and move and end with success."""
    episodes = record_pybullet()
    scripted = [e for e in episodes if e["scripted"]]
    assert scripted and all(e["terminated"] and e["success"] for e in scripted), \
        f"scripted episodes: terminated {[e['terminated'] for e in scripted]}, lengths {[len(e['rewards']) for e in scripted]}"
    assert all(set(e["owners"]) == {0, 1, 2} for e in scripted), [sorted(set(e["owners"])) for e in scripted]
    assert all(e["held"].any() for e in scripted)
    assert any(e["truncated"] for e in episodes if not e["scripted"]), "no random episode ran into the step limit"


def test_reward_port_matches_pybullet():
    """Same rewards, network switches and successes as envs/rewards.py for the recorded observations."""
    episodes = record_pybullet()
    n, longest = len(episodes), max(len(e["rewards"]) for e in episodes)
    reward = ChainReward(subgoals_of("AGM"), n, DEVICE)
    first = tensor(np.stack([e["first_obs"] for e in episodes]))
    metric = first[:, GRIPPER_STATE]
    reward.reset(torch.ones(n, dtype=torch.bool, device=DEVICE), points_of(first), metric, metric)
    worst = 0.0
    for step in range(longest):
        running = [step < len(e["rewards"]) for e in episodes]
        observation = tensor(np.stack([e["obs"][min(step, len(e["obs"]) - 1)] for e in episodes]))
        rewards, finished = reward.compute(points_of(observation), observation[:, GRIPPER_STATE])
        for world, episode in enumerate(episodes):
            if not running[world]:
                continue
            difference = abs(float(rewards[world]) - episode["rewards"][step])
            worst = max(worst, difference)
            assert difference < 1e-5, f"episode {world}, step {step}: reward {float(rewards[world])} against PyBullet's {episode['rewards'][step]}"
            assert int(reward.owner[world]) == episode["owners"][step], \
                f"episode {world}, step {step}: network {int(reward.owner[world])} against PyBullet's {episode['owners'][step]}"
            last = step == len(episode["rewards"]) - 1
            assert bool(finished[world]) == (last and episode["terminated"]), f"episode {world}, step {step}: finished {bool(finished[world])}"
    print(f"      {sum(len(e['rewards']) for e in episodes)} steps of {n} episodes, largest reward difference {worst:.2e}")


def test_reward_with_switch_penalty_differs_only_after_a_switch():
    """
    switch_penalty=True (the reward before Rewarder._start_stage) changes one reward per network switch:
    the first one of the new subgoal, by the difference between the old subgoal's distance and the new
    one's (from grasp to move: end-effector-object minus object-goal).
    """
    episodes = [e for e in record_pybullet() if e["scripted"]]
    n, longest = len(episodes), max(len(e["rewards"]) for e in episodes)
    reward = ChainReward(subgoals_of("AGM"), n, DEVICE, switch_penalty=True)
    first = tensor(np.stack([e["first_obs"] for e in episodes]))
    reward.reset(torch.ones(n, dtype=torch.bool, device=DEVICE), points_of(first), first[:, GRIPPER_STATE], first[:, GRIPPER_STATE])
    expected = [dict() for _ in episodes]   # step -> what the penalty adds to the reward there (below 0)
    for world, episode in enumerate(episodes):
        owners = np.concatenate(([0], episode["owners"]))
        for step in np.flatnonzero(np.diff(owners) != 0):
            observation = episode["obs"][step]
            object_goal = np.linalg.norm(observation[ACTUAL][:3] - observation[GOAL][:3])
            effector_object = np.linalg.norm(observation[EFFECTOR] - observation[ACTUAL][:3])
            new = int(episode["owners"][step])
            expected[world][step + 1] = effector_object - object_goal if new == 2 else 0.0
    penalties = []
    for step in range(longest):
        observation = tensor(np.stack([e["obs"][min(step, len(e["obs"]) - 1)] for e in episodes]))
        rewards, _ = reward.compute(points_of(observation), observation[:, GRIPPER_STATE])
        for world, episode in enumerate(episodes):
            if step >= len(episode["rewards"]):
                continue
            difference = float(rewards[world]) - episode["rewards"][step]
            wanted = expected[world].get(step, 0.0)
            assert abs(difference - wanted) < 1e-5, f"episode {world}, step {step}: difference {difference:.5f}, expected {wanted:.5f}"
            assert int(reward.owner[world]) == episode["owners"][step]
            if wanted:
                penalties.append(wanted)
    assert len(penalties) == n and max(penalties) < -0.1, penalties
    print(f"      the penalty is {', '.join(f'{p:.3f}' for p in penalties)} at the first step of 'move' "
          f"(returns of these episodes: {', '.join(f'{e['rewards'].sum():.3f}' for e in episodes)})")


def test_normalised_actions_are_the_same_commands():
    """With normalize_actions the outputs -1 ... 1 span the action range; the same commands give the same worlds."""
    from myGym.gpu.envs.chain_task import ChainTaskEnv
    env = get_env()
    key = (DEVICE, "normalised")
    if key not in _envs:
        _envs[key] = ChainTaskEnv(CONFIG, num_envs=WORLDS, device=DEVICE, seed=1, overrides={"max_episode_steps": EPISODE_STEPS},
                                  normalize_actions=True)
    normalised = _envs[key]
    low, high = tensor(env.action_low), tensor(env.action_high)
    generator = torch.Generator().manual_seed(5)
    apple = torch.tensor([0.15, -0.2, 0.0006, 0.0, 0.0, 0.0, 1.0])
    goal = torch.tensor([0.15, 0.2, 0.02, 0.0, 0.0, 0.0, 1.0])
    first = env.reset_to(actual=apple, goal=goal)["policy"]
    assert float((normalised.reset_to(actual=apple, goal=goal)["policy"] - first).abs().max()) < 1e-6
    for step in range(30):
        unit = (torch.rand(WORLDS, env.num_actions, generator=generator) * 2.4 - 1.2).to(DEVICE)   # some beyond the range
        raw = (high + low) / 2 + (high - low) / 2 * unit
        observation, reward, _, _ = env.step(raw)
        observation_n, reward_n, _, _ = normalised.step(unit)
        assert float((observation["policy"] - observation_n["policy"]).abs().max()) < 1e-3, f"step {step}"
        assert float((reward - reward_n).abs().max()) < 1e-3


def test_observation_matches_pybullet():
    """In a recorded state the batched task gives PyBullet's observation vector, element by element."""
    episodes = record_pybullet()
    env = get_env()
    observations = np.concatenate([e["obs"] for e in episodes])
    held = np.concatenate([e["held"] for e in episodes])
    # states spread over the recording, among them some where the object is carried
    chosen = np.concatenate((np.linspace(0, len(observations) - 1, WORLDS - 4).astype(int), np.flatnonzero(held)[:: max(1, held.sum() // 4)][:4]))
    chosen = np.resize(chosen, WORLDS)
    wanted = tensor(observations[chosen])
    got = env.reset_to(joints=wanted[:, JOINTS], actual=wanted[:, ACTUAL], goal=wanted[:, GOAL])["policy"]
    assert got.shape == wanted.shape, (got.shape, wanted.shape)
    difference = (got - wanted).abs().max(dim=0).values
    print("      largest difference per element:", " ".join(f"{value:.0e}" for value in difference.tolist()))
    # PyBullet reports the pose of a link as it was one of its 20 sub-steps before the joint angles
    # of the same observation, so the end-effector's pose (elements 14 to 24) differs while the arm moves
    pose = torch.zeros_like(difference, dtype=torch.bool)
    pose[14:25] = True
    assert float(difference[~pose].max()) < 2e-5, f"largest difference outside the end-effector's pose: {float(difference[~pose].max()):.2e}"
    assert float(difference[pose].max()) < 1e-3, f"largest difference of the end-effector's pose: {float(difference[pose].max()):.2e}"


def test_replay_of_pybullet_actions():
    """The actions of the scripted PyBullet episodes, replayed from the same start, lead through the same subgoals."""
    episodes = [e for e in record_pybullet() if e["scripted"]]
    env = get_env()
    n = env.num_envs
    rows = [episodes[i % len(episodes)] for i in range(n)]
    first = tensor(np.stack([e["first_obs"] for e in rows]))
    env.reset_to(joints=first[:, JOINTS], actual=first[:, ACTUAL], goal=first[:, GOAL])
    longest = max(len(e["rewards"]) for e in rows)
    done_at = torch.full((n,), -1, dtype=torch.long, device=DEVICE)
    success = torch.zeros(n, device=DEVICE)
    effector_error, joint_error, returns = [], [], torch.zeros(n, device=DEVICE)
    switches = [[] for _ in range(n)]
    owner_before = torch.zeros(n, dtype=torch.long, device=DEVICE)
    for step in range(longest + 40):
        actions = tensor(np.stack([e["actions"][min(step, len(e["actions"]) - 1)] for e in rows]))
        observation, rewards, dones, extras = env.step(actions)
        running = done_at < 0
        returns += rewards * running
        final = extras["final_obs"]
        for world in range(n):
            if not bool(running[world]):
                continue
            if int(final["owner"][world]) != int(owner_before[world]):
                switches[world].append(step)
            if step < len(rows[world]["obs"]):
                reference = tensor(rows[world]["obs"][step])
                effector_error.append(float((final["policy"][world, EFFECTOR] - reference[EFFECTOR]).norm()))
                joint_error.append(float((final["policy"][world, JOINTS][:ARM] - reference[JOINTS][:ARM]).abs().max()))
        owner_before = torch.where(dones, torch.zeros_like(owner_before), final["owner"])
        newly = dones & running
        done_at = torch.where(newly, torch.full_like(done_at, step), done_at)
        success = torch.where(newly, extras["episode"]["success"], success)
        if bool((done_at >= 0).all()):
            break
    lengths = [len(e["rewards"]) for e in rows]
    reference_switches = [list(np.flatnonzero(np.diff(np.concatenate(([0], e["owners"]))) != 0)) for e in rows]
    reference_returns = [float(e["rewards"].sum()) for e in rows]
    print(f"      end-effector against PyBullet: mean {np.mean(effector_error) * 1000:.1f} mm, largest {np.max(effector_error) * 1000:.1f} mm; "
          f"arm joints: largest {np.max(joint_error):.3f} rad")
    print(f"      episode lengths {[int(v) + 1 for v in done_at[:len(episodes)].tolist()]} against PyBullet's {lengths[:len(episodes)]}; "
          f"network switches at {switches[:len(episodes)]} against {[[int(s) for s in r] for r in reference_switches[:len(episodes)]]}; "
          f"returns {[round(float(r), 3) for r in returns[:len(episodes)]]} against {[round(r, 3) for r in reference_returns[:len(episodes)]]}")
    assert success.tolist() == [float(e["success"]) for e in rows], f"successes {success.tolist()}"
    assert np.mean(effector_error) < 0.01 and np.max(effector_error) < 0.05, (np.mean(effector_error), np.max(effector_error))
    for world in range(n):
        assert abs(int(done_at[world]) + 1 - lengths[world]) <= 15, f"world {world}: {int(done_at[world]) + 1} steps against PyBullet's {lengths[world]}"
        assert abs(float(returns[world]) - reference_returns[world]) < 0.1, (float(returns[world]), reference_returns[world])


def test_step_limit_and_same_step_reset():
    """An episode that does not succeed ends at the step limit as a time-out and the world starts anew in that step."""
    limit = 48
    env = get_env(limit)
    env.reset()
    hold = torch.cat((env.sim.init_joints[:ARM], torch.ones(ARM, device=DEVICE), torch.full((ARM,), 300.0, device=DEVICE),
                      env.sim.init_joints[ARM:])).expand(env.num_envs, -1)
    start = env.sim.object_pose("actual").clone()
    for step in range(1, limit + 1):
        observation, rewards, dones, extras = env.step(hold)
        if step < limit:
            assert not bool(dones.any()), f"an episode ended at step {step}"
            assert bool((env.episode_length_buf == step).all())
    assert bool(dones.all()) and bool(extras["time_outs"].all()), (dones.tolist(), extras["time_outs"].tolist())
    assert float(extras["episode"]["success"].sum()) == 0 and float(extras["episode"]["subgoals"].sum()) == 0
    assert bool((env.episode_length_buf == 0).all()) and bool((observation["owner"] == 0).all())
    # the returned observation is the first one of the new episode: robot at its initial pose, object somewhere else
    assert float((observation["policy"][:, JOINTS] - env.sim.init_joints).abs().max()) < 1e-6
    moved = (env.sim.object_pose("actual")[:, :2] - start[:, :2]).norm(dim=-1)
    assert float(moved.max()) > 0.01, "the objects were not placed anew"
    area = env._areas["actual"]
    position = observation["policy"][:, ACTUAL][:, :2]
    assert bool(((position >= area[:2, 0] - 1e-6) & (position <= area[:2, 1] + 1e-6)).all()), "an object is outside its sampling area"
    # the last observation of the old episode is reported too, and it is not the new one
    assert float((extras["final_obs"]["policy"] - observation["policy"]).abs().max()) > 1e-3


def test_magnet_holds_and_releases():
    """A closed gripper near the object carries it; an open one lets it fall."""
    from myGym.gpu.envs.chain_reward import gripper_metric
    env = get_env()
    env.reset()
    effector = env.sim.link_pose("endeffector")[:, :3]
    near = torch.cat((effector + torch.tensor([0.0, 0.0, -0.05], device=DEVICE), torch.tensor([0.0, 0.0, 0.0, 1.0], device=DEVICE).expand(env.num_envs, 4)), dim=1)
    half = torch.arange(env.num_envs, device=DEVICE) % 2 == 0
    far = near.clone()
    far[:, 0] += 0.3   # too far for the magnet
    # the fingers start closed (closing them takes most of a second, in which the object would fall)
    joints = torch.cat((env.sim.init_joints[:ARM], env._grip_close))
    env.reset_to(joints=joints, actual=torch.where(half.unsqueeze(-1), near, far))
    target = env.sim.init_joints[:ARM].clone()
    target[4] += 0.4   # the arm moves while it holds
    command = lambda fingers: torch.cat((target, torch.ones(ARM, device=DEVICE), torch.full((ARM,), 300.0, device=DEVICE), fingers)).expand(env.num_envs, -1)
    before = env.sim.link_pose("endeffector")[:, :3].clone()
    for _ in range(120):
        env.step(command(env._grip_close))
        position = env.sim.object_pose("actual")[:, :3]
        if bool(env.held[half].all()):
            assert float((position - before)[half].norm(dim=-1).max()) < 1e-5, "a held object is not where the end-effector was before the step"
        before = env.sim.link_pose("endeffector")[:, :3].clone()
    assert bool(env.held[half].all()) and not bool(env.held[~half].any()), env.held.tolist()
    assert float(gripper_metric(env.sim.q[:, env._grip], env._grip_close, env._grip_open).max()) <= 0.15
    carried = env.sim.object_pose("actual")[half, 2].clone()
    assert float(carried.min()) > 0.2, "the held objects are not in the air"
    assert float(env.sim.object_pose("actual")[~half, 2].max()) < 0.05, "an object out of reach did not stay on the table"
    for _ in range(240):
        env.step(command(env._grip_open))
    assert not bool(env.held.any())
    assert float(env.sim.object_pose("actual")[half, 2].max()) < 0.05, "released objects did not fall to the table"


def main():
    global DEVICE
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="all", help="cpu, cuda or all (every available one)")
    parser.add_argument("--only", default=None, help="run only the tests whose name contains this text")
    args = parser.parse_args()
    devices = (["cpu"] + (["cuda"] if torch.cuda.is_available() else [])) if args.device == "all" else [args.device]
    tests = [(name, fn) for name, fn in globals().items() if name.startswith("test_") and callable(fn)
             and (args.only is None or args.only in name)]
    failed = 0
    for DEVICE in devices:
        print(f"---- device {DEVICE} ----")
        for name, fn in tests:
            try:
                fn()
                print(f"PASS  {name}")
            except Exception:
                failed += 1
                print(f"FAIL  {name}")
                traceback.print_exc()
    if failed:
        print(f"\n{failed} of {len(tests) * len(devices)} tests failed.")
        sys.exit(1)
    print(f"\nAll tests passed! (devices: {', '.join(devices)})")


if __name__ == "__main__":
    main()
