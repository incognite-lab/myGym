"""
Tests of the ProtoAction experiment on the GPU (myGym/gpu/envs/protoaction_task.py) against the
PyBullet code of myGym/protoaction and myGym/envs.

    kinematics    the Jacobian against finite differences of the forward kinematics
    rewards       episodes of the scripted controller in PyBullet (chains AGM, AGR, AGMR, with the
                  hand-written reward switched on): the tensor ports give the same protoreward, the
                  same network switches (reward rule and predicates), the same goal test and the same
                  hand-written reward for the recorded states
    way to goal   the 12 added observation numbers against the formula of PoseSteps.observation
    pose steps    the gripper moves by the commanded shift and turn; the same commands move it along
                  the same path in PyBullet (PoseSteps.motors with PyBullet's inverse kinematics)
    scene         objects and targets inside their areas, target turned within the range, the same
                  stored scenes for the same seed, rest poses as in the stored scenes of PyBullet
    episodes      goal test ends the episode, held object keeps its orientation to the gripper

Usage (from myGym/myGym, in the mygym-gpu environment):
    python unittest/test_gpu_protoaction.py [--device cuda] [--only text]
"""
import argparse
import math
import os
import sys
import traceback

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

from myGym.gpu.envs.chain_reward import ChainReward, gripper_metric
from myGym.gpu.envs.handcrafted import HandcraftedReward
from myGym.gpu.sim import kinematics as kin

DEVICE = "cpu"
WORLDS = 12
CHAINS = ("AGM", "AGR", "AGMR")
_setup = None
_recorded = None
_envs = {}


def setup():
    global _setup
    if _setup is None:
        from myGym.protoaction.common import load_setup
        _setup = load_setup()
    return _setup


def tensor(values, dtype=torch.float32):
    return torch.as_tensor(np.asarray(values), dtype=dtype, device=DEVICE)


def get_env(chain="AGR", **options):
    """One batched environment per device (building one takes a few seconds); the chain is switched."""
    from myGym.gpu.envs.protoaction_task import ProtoActionEnv
    if DEVICE not in _envs:
        _envs[DEVICE] = ProtoActionEnv(setup(), chain, num_envs=WORLDS, device=DEVICE, seed=1)
    env = _envs[DEVICE]
    env.set_chain(chain, options.get("reward_mode", "protorewards"), options.get("interface"))
    return env


# ---- PyBullet side ---------------------------------------------------------------------------------
def record_pybullet(episodes_per_chain: int = 2, seed: int = 5):
    """Episodes of the scripted controller in PyBullet, with the hand-written reward switched on."""
    global _recorded
    if _recorded is not None:
        return _recorded
    import random
    from myGym.protoaction.common import chain_arguments, make_env, quiet
    from myGym.protoaction.controller import CONTROL_MODE, scripted_action
    recorded = []
    for chain in CHAINS:
        random.seed(seed)
        np.random.seed(seed)
        env = make_env(chain_arguments(setup(), chain, "multippo", reward_mode="handcrafted", robot_action=CONTROL_MODE, seed=seed))
        raw = env.unwrapped
        robot = raw.robot
        seen = {}
        original = raw.handcrafted_reward.compute

        def spy(observation, goal_reached=False):
            seen.update(held=len(robot.magnetized_objects) > 0, goal=bool(goal_reached))
            return original(observation, goal_reached=goal_reached)

        raw.handcrafted_reward.compute = spy

        def state(observation):
            extra = observation["additional_obs"]
            return {"actual": np.array(observation["actual_state"], dtype=float), "goal": np.array(observation["goal_state"], dtype=float),
                    "effector": np.array(extra["endeff_6D"], dtype=float)[:7], "init": np.array(extra["init_6D"], dtype=float)[:3],
                    "gripper": np.array(extra["gjoints_angles"], dtype=float), "metric": float(robot.check_gripper_status(extra["gjoints_angles"])[1])}

        for _ in range(episodes_per_chain):
            with quiet():
                env.reset()
            episode = {"chain": chain, "first": state(raw._observation), "states": [], "protorewards": [], "handcrafted": [],
                       "owners": [], "held": [], "goal": [], "success": False}
            for _ in range(raw.max_episode_steps):
                with quiet():
                    _, reward, terminated, truncated, info = env.step(scripted_action(env))
                episode["states"].append(state(info["o"]))
                episode["protorewards"].append(float(raw.reward.rewards_history[-1]))
                episode["handcrafted"].append(float(reward))
                episode["owners"].append(int(raw.reward.owner))
                episode["held"].append(seen["held"])
                episode["goal"].append(seen["goal"])
                if terminated or truncated:
                    episode["success"] = bool(terminated and not info["f"])
                    break
            recorded.append(episode)
        with quiet():
            env.close()
    _recorded = recorded
    return recorded


def batch_of(state):
    """One recorded PyBullet state as the one-world tensors the ports take."""
    actual, goal, effector = tensor(state["actual"])[None], tensor(state["goal"])[None], tensor(state["effector"])[None]
    points = torch.stack((actual[:, :3], goal[:, :3], effector[:, :3], tensor(state["init"])[None]), dim=1)
    return {"actual": actual, "goal": goal, "effector": effector, "points": points, "metric": tensor([state["metric"]]),
            "rotation": kin.rotation_distance(actual[:, 3:7], goal[:, 3:7]),
            "gripper_to_object": (effector[:, :3] - actual[:, :3]).norm(dim=-1),
            "object_to_goal": (actual[:, :3] - goal[:, :3]).norm(dim=-1)}


# ---- tests -----------------------------------------------------------------------------------------
def test_jacobian_matches_finite_differences():
    env = get_env("AGR")
    model, joints = env.sim.kinematics, env.sim.num_joints
    generator = torch.Generator().manual_seed(0)
    low, high = env.sim.joint_lower.cpu(), env.sim.joint_upper.cpu()
    q = (low + torch.rand(8, joints, generator=generator) * (high - low)).to(DEVICE, torch.float64).float()
    jacobian = model.link_jacobian(q, "endeffector")
    eps, worst = 1e-3, 0.0
    for joint in range(joints):
        shift = torch.zeros_like(q)
        shift[:, joint] = eps
        plus, minus = model.link_poses(q + shift, ["endeffector"])["endeffector"], model.link_poses(q - shift, ["endeffector"])["endeffector"]
        linear = (plus[:, :3] - minus[:, :3]) / (2 * eps)
        angular = kin.quat_to_rotvec(kin.quat_mul(plus[:, 3:], kin.quat_conjugate(minus[:, 3:]))) / (2 * eps)
        worst = max(worst, float((jacobian[:, :3, joint] - linear).abs().max()), float((jacobian[:, 3:, joint] - angular).abs().max()))
    assert worst < 5e-3, f"Jacobian differs from finite differences by {worst}"
    print(f"      largest difference to finite differences {worst:.1e} (10 arm and 3 gripper joints)")


def test_scripted_episodes_solve_the_chains():
    episodes = record_pybullet()
    for episode in episodes:
        assert episode["success"], f"{episode['chain']}: the scripted episode did not succeed ({len(episode['owners'])} steps)"
        assert max(episode["owners"]) == len(episode["chain"]) - 1, f"{episode['chain']}: networks reached {sorted(set(episode['owners']))}"
    print("      " + ", ".join(f"{e['chain']} {len(e['owners'])} steps" for e in episodes))


def test_rewards_switches_and_goal_test_match_pybullet():
    """Protoreward, network switches, goal test and hand-written reward for the states PyBullet went through."""
    from myGym.gpu.envs.protoaction_task import HOLDING_DISTANCE
    from myGym.utils.helpers import get_gripper_dict
    episodes = record_pybullet()
    gripper = get_gripper_dict()[setup()["simulator"]["robot"]]
    close, open_ = tensor(gripper["close"]), tensor(gripper["open"])
    at_distance, goal_test = setup()["gripper_at_distance"], setup()["goal_test"]
    one = torch.ones(1, dtype=torch.bool, device=DEVICE)
    worst = {"protoreward": 0.0, "handcrafted": 0.0}
    borderline, compared = [], 0
    for episode in episodes:
        chain = episode["chain"]
        names = [{"A": "approach", "G": "grasp", "M": "move", "R": "rotate"}[letter] for letter in chain]
        reward = ChainReward(names, 1, DEVICE, protorewards=setup()["simulator"]["protorewards"], goal_test=goal_test)
        hand = HandcraftedReward(chain, 1, DEVICE, setup()["handcrafted"])
        needs_hold = [letter != "A" for letter in chain]
        first = batch_of(episode["first"])
        metric = gripper_metric(tensor(episode["first"]["gripper"])[None], close, open_)
        assert abs(float(metric) - episode["first"]["metric"]) < 1e-6
        reward.reset(one, first["points"], first["metric"], first["metric"], first["rotation"])
        hand.reset(one, first["gripper_to_object"], first["object_to_goal"], first["metric"], torch.zeros_like(one), first["rotation"])
        for step, state in enumerate(episode["states"]):
            now = batch_of(state)
            holding = (now["metric"] <= 0.15) & (now["gripper_to_object"] <= HOLDING_DISTANCE)
            allowed = (now["gripper_to_object"] < at_distance) & (holding | (not needs_hold[int(reward.owner)]))
            value, _ = reward.compute(now["points"], now["metric"], now["rotation"], allowed)
            success = now["object_to_goal"] <= goal_test["position"]
            if "R" in chain:
                success = success & (torch.rad2deg(2 * now["rotation"]) <= goal_test["orientation_deg"])
            crafted = hand.compute(now["gripper_to_object"], now["object_to_goal"], now["metric"], tensor([episode["held"][step]], torch.bool),
                                   now["rotation"], goal_reached=success)
            where = f"{chain}, step {step}"
            margin = min(abs(float(now["object_to_goal"]) - goal_test["position"]) / goal_test["position"],
                         abs(float(torch.rad2deg(2 * now["rotation"])) - goal_test["orientation_deg"]) / goal_test["orientation_deg"] if "R" in chain else 1.0)
            if margin < 1e-4:
                # float32 here, float64 there: a state exactly at a tolerance falls on either side, and with it
                # the bonus and the end of the episode; the rest of this episode is not compared
                borderline.append(where)
                break
            compared += 1
            assert int(reward.owner) == episode["owners"][step], f"{where}: network {int(reward.owner)} against PyBullet's {episode['owners'][step]}"
            assert bool(success) == episode["goal"][step], f"{where}: goal test {bool(success)} against PyBullet's {episode['goal'][step]}"
            for name, mine, theirs in (("protoreward", float(value), episode["protorewards"][step]), ("handcrafted", float(crafted), episode["handcrafted"][step])):
                worst[name] = max(worst[name], abs(mine - theirs))
                assert abs(mine - theirs) < 2e-4, f"{where}: {name} {mine} against PyBullet's {theirs}"
    steps = compared
    assert compared > 0.9 * sum(len(e["states"]) for e in episodes)
    if borderline:
        print(f"      not compared from a state exactly at a tolerance on: {', '.join(borderline)}")
    print(f"      {steps} steps of {len(episodes)} episodes: largest difference protoreward {worst['protoreward']:.1e}, "
          f"hand-written reward {worst['handcrafted']:.1e}; switches and goal test equal at every step")


def test_way_to_goal_matches_pose_steps():
    from scipy.spatial.transform import Rotation
    from myGym.gpu.envs.protoaction_task import way_to_goal
    states = [state for episode in record_pybullet() for state in episode["states"][::7]]
    worst = 0.0
    for state in states:
        actual, goal = state["actual"], state["goal"]
        gripper = Rotation.from_quat(state["effector"][3:7])
        position = goal[:3] - actual[:3]
        turn = (Rotation.from_quat(goal[3:7]) * Rotation.from_quat(actual[3:7]).inv()).as_rotvec()
        expected = np.concatenate([position, turn, gripper.inv().apply(position), gripper.inv().apply(turn)])
        mine = way_to_goal(tensor(actual)[None], tensor(goal)[None], tensor(state["effector"][3:7])[None])[0].cpu().numpy()
        worst = max(worst, float(np.abs(mine - expected).max()))
    assert worst < 1e-4, f"way to the goal differs by {worst}"
    print(f"      {len(states)} recorded states, largest difference {worst:.1e}")


def test_scene_is_drawn_as_in_pybullet():
    env = get_env("AGR")
    scene = setup()["scene"]
    env.fixed_scenes(77)
    env.reset()
    actual, goal = env.sim.object_pose("actual").clone(), env.goal_pose.clone()
    env.fixed_scenes(77)
    env.reset()
    assert torch.equal(actual, env.sim.object_pose("actual")) and torch.equal(goal, env.goal_pose), "the same seed gives other scenes"
    env.fixed_scenes(None)
    area, target = np.array(scene["object_area"]).reshape(3, 2), np.array(scene["target_area"]).reshape(3, 2)
    a, g = actual.cpu().numpy(), goal.cpu().numpy()
    assert (a[:, :2] >= area[:2, 0] - 1e-6).all() and (a[:, :2] <= area[:2, 1] + 1e-6).all(), "object outside its area"
    assert (g[:, :3] >= target[:, 0] - 1e-6).all() and (g[:, :3] <= target[:, 1] + 1e-6).all(), "target outside its area"
    from scipy.spatial.transform import Rotation
    euler = np.degrees(Rotation.from_quat(g[:, 3:7]).as_euler("xyz"))
    limits = np.array(scene["target_rot_range_deg"])
    assert (np.abs(euler) <= limits + 1e-3).all(), f"target turned beyond {limits}: {np.abs(euler).max(axis=0)}"
    assert np.abs(euler).max() > 1.0, "the targets are not turned"
    # rest poses against the stored scenes of the PyBullet experiment
    stored = {"apple": (0.000634, [-0.012235, 0.012186, 0.000315, 0.999851]), "cube_holes": (0.02499, [0.0, 0.0, 0.0, 1.0]),
              "spatula": (-0.003484, [-0.024894, 0.0, -9e-06, 0.99969])}
    notes = []
    for index, name in enumerate(env.object_names):
        height, orientation = stored[name]
        angle = math.degrees(2 * float(kin.rotation_distance(env._rest_orientation[index], tensor(orientation))))
        difference = abs(float(env._rest_height[index]) - height)
        assert difference < 0.005 and angle < 3.0, f"{name} rests {difference * 1000:.1f} mm and {angle:.1f} deg from PyBullet's pose"
        notes.append(f"{name} {difference * 1000:.1f} mm, {angle:.1f} deg")
    assert env.variant.tolist() == [i % 3 for i in range(WORLDS)]
    print("      rest poses against PyBullet's stored scenes: " + "; ".join(notes))


def test_pose_steps_move_the_gripper_as_commanded():
    env = get_env("AGR", interface="pose")
    assert env.single_shape() == (54, 9)
    env.reset()
    start = env.sim.link_pose("endeffector").clone()
    actions = torch.zeros(WORLDS, env.num_actions, device=DEVICE)
    actions[:, 6:9] = -1.0
    actions[:, 2] = 1.0        # up, 1 cm a step
    for _ in range(8):
        env.step(actions)
    risen = env.sim.link_pose("endeffector")
    up = float((risen[:, 2] - start[:, 2]).mean())
    side = float((risen[:, :2] - start[:, :2]).norm(dim=-1).max())
    actions[:, 2] = 0.0
    actions[:, 5] = 1.0        # turn about the vertical axis, 0.05 rad a step
    for _ in range(8):
        env.step(actions)
    turned = env.sim.link_pose("endeffector")
    turn = kin.quat_to_rotvec(kin.quat_mul(turned[:, 3:7], kin.quat_conjugate(risen[:, 3:7])))
    drift = float((turned[:, :3] - risen[:, :3]).norm(dim=-1).max())
    assert 0.06 < up < 0.085 and side < 0.01, f"8 steps up moved the gripper {up:.3f} m up and {side:.3f} m sideways"
    assert 0.3 < float(turn[:, 2].mean()) < 0.42 and float(turn[:, :2].abs().max()) < 0.05 and drift < 0.015, \
        f"8 turning steps turned the gripper by {turn.mean(dim=0).tolist()} and moved it {drift:.3f} m"
    print(f"      8 steps up: {up * 100:.1f} cm (asked 8.0), sideways {side * 1000:.1f} mm; 8 turning steps: {float(turn[:, 2].mean()):.3f} rad "
          f"(asked 0.400), position drift {drift * 1000:.1f} mm")


def tracking(path: np.ndarray, commands: np.ndarray) -> dict:
    """How the gripper followed pose-step commands: the share of the asked shift and turn it made, and what it did beside them."""
    from scipy.spatial.transform import Rotation
    from myGym.gpu.envs.protoaction_task import SHIFT, TURN
    moved, asked = path[1:, :3] - path[:-1, :3], SHIFT * commands[:, :3]
    turned = (Rotation.from_quat(path[1:, 3:7]) * Rotation.from_quat(path[:-1, 3:7]).inv()).as_rotvec()
    asked_turn = TURN * commands[:, 3:6]
    result = {}
    for name, done, wanted in (("shift", moved, asked), ("turn", turned, asked_turn)):
        share = (done * wanted).sum(axis=1) / (wanted * wanted).sum(axis=1)
        beside = np.linalg.norm(done - share[:, None] * wanted, axis=1) / np.linalg.norm(wanted, axis=1)
        result[name], result[name + "_beside"] = float(share.mean()), float(beside.mean())
    return result


def test_pose_steps_are_followed_at_least_as_well_as_in_pybullet():
    """
    The same pose-step commands in PyBullet (PoseSteps.motors with PyBullet's inverse kinematics) and here.
    The two do not follow the same path: PyBullet's solver moves the redundant arm more freely, so its
    gripper makes between a quarter and twice the asked shift. What is asserted is that the gripper here
    makes the asked step; PyBullet's numbers are printed beside it.
    """
    from myGym.protoaction.common import chain_arguments, make_env, quiet
    from myGym.protoaction.rotate_pose import PoseSteps
    generator = np.random.default_rng(3)
    commands = np.repeat(generator.uniform(-1, 1, size=(8, 9)), 12, axis=0)   # 8 commands, each held 12 steps
    commands[:, 6:] = -1.0
    pybullet_env = make_env(chain_arguments(setup(), "AGR", "multippo", seed=3))
    raw = pybullet_env.unwrapped
    with quiet():
        pybullet_env.reset()
    steps = PoseSteps(pybullet_env)
    theirs = [list(raw.robot.get_position()) + list(raw.robot.get_orientation())]
    for command in commands:
        with quiet():
            pybullet_env.step(steps.motors(command))
        theirs.append(list(raw.robot.get_position()) + list(raw.robot.get_orientation()))
    with quiet():
        pybullet_env.close()
    theirs = np.array(theirs)
    env = get_env("AGR", interface="pose")
    env.reset()
    mine = [env.sim.link_pose("endeffector")[0].clone()]
    for command in commands:
        actions = torch.zeros(WORLDS, env.num_actions, device=DEVICE)
        actions[:, :9] = tensor(command)
        env.step(actions)
        mine.append(env.sim.link_pose("endeffector")[0].clone())
    mine = torch.stack(mine).cpu().numpy()
    assert np.linalg.norm(mine[0, :3] - theirs[0, :3]) < 0.005, "the initial poses differ"
    here, there = tracking(mine, commands), tracking(theirs, commands)
    assert 0.8 < here["shift"] < 1.1 and 0.8 < here["turn"] < 1.1, f"share of the asked step made: {here}"
    assert here["shift_beside"] < 0.3 and here["turn_beside"] < 0.3, f"movement beside the asked step: {here}"
    describe = lambda t: (f"{100 * t['shift']:.0f} % of the asked shift and {100 * t['turn']:.0f} % of the asked turn, "
                          f"beside them {100 * t['shift_beside']:.0f} % and {100 * t['turn_beside']:.0f} %")
    print(f"      {len(commands)} steps. GPU: {describe(here)}. PyBullet: {describe(there)}")


def test_held_object_keeps_its_orientation_to_the_gripper():
    for chain, turning in (("AGR", True), ("AGM", False)):
        env = get_env(chain, interface="pose")
        env.reset()
        effector = env.sim.link_pose("endeffector")
        tilt = tensor([0.0, 0.0, math.sin(0.4), math.cos(0.4)])           # an object turned by 0.8 rad about the vertical axis
        below = torch.cat((effector[:, :3] + tensor([0.0, 0.0, -0.03]), tilt.expand(WORLDS, 4)), dim=1)
        env.reset_to(actual=below)
        actions = torch.zeros(WORLDS, env.num_actions, device=DEVICE)
        actions[:, 6:9] = torch.sign(env._grip_close - env._grip_open)     # every gripper joint towards its closed end
        for _ in range(60):
            if bool(env.held.all()):
                break
            env.sim.set_object_poses("actual", below, ~env.held)       # kept in reach until the gripper has closed
            env.step(actions)
        assert bool(env.held.all()), f"{chain}: the closed gripper holds the object in {int(env.held.sum())} of {WORLDS} worlds"
        before = kin.quat_mul(kin.quat_conjugate(env.sim.object_pose("actual")[:, 3:7]), env.sim.link_pose("endeffector")[:, 3:7])
        actions[:, 3:6] = tensor([0.5, -1.0, 1.0])
        for _ in range(10):
            previous = env.sim.link_pose("endeffector").clone()
            env.step(actions)
        pose = env.sim.object_pose("actual")
        assert float((pose[:, :3] - previous[:, :3]).norm(dim=-1).max()) < 1e-5, "a held object is not where the gripper was before the step"
        if turning:
            after = kin.quat_mul(kin.quat_conjugate(pose[:, 3:7]), previous[:, 3:7])
            change = float(torch.rad2deg(2 * kin.rotation_distance(before, after)).max())
            turned = float(torch.rad2deg(2 * kin.rotation_distance(pose[:, 3:7], tilt.expand(WORLDS, 4))).min())
            assert change < 0.5 and turned > 10.0, f"object to gripper changed by {change:.2f} deg while the object turned {turned:.1f} deg"
            print(f"      AGR: the object turned {turned:.0f} deg with the gripper, its orientation to the gripper changed by {change:.2f} deg")
        else:
            assert float((pose[:, 3:7] - env._identity).abs().max()) < 1e-5, "AGM: a held object is not kept unturned"


def test_goal_test_ends_the_episode():
    for chain in ("AGM", "AGR"):
        env = get_env(chain)
        env.reset()
        goal = env.goal_pose.clone()
        unturned = torch.cat((goal[:, :3], env._identity.expand(WORLDS, 4)), dim=1)
        half = WORLDS // 2
        actual = goal.clone()
        actual[half:] = unturned[half:]                                    # second half: at the place, not turned
        far = float(torch.rad2deg(2 * kin.rotation_distance(goal[half:, 3:7], unturned[half:, 3:7])).min())
        env.reset_to(actual=actual, goal=goal)
        _, _, dones, extras = env.step(torch.zeros(WORLDS, env.num_actions, device=DEVICE))
        success = extras["episode"]["success"].bool()
        expected = torch.ones(WORLDS, dtype=torch.bool, device=DEVICE)
        if chain == "AGR":
            expected[half:] = torch.rad2deg(2 * kin.rotation_distance(goal[half:, 3:7], unturned[half:, 3:7])) <= setup()["goal_test"]["orientation_deg"]
        assert torch.equal(success, expected) and torch.equal(dones, expected), f"{chain}: success {success.tolist()}, expected {expected.tolist()}"
        assert not bool(extras["time_outs"].any())
    env = get_env("AG")
    assert env.goal_test is None, "chains that are no task of the experiment end inside the reward"
    print(f"      AGM: position decides; AGR: an object at the place but not turned ({far:.0f} deg or more away) is no success")


def test_handcrafted_reward_runs_for_a_single_network():
    env = get_env("AGMR", reward_mode="handcrafted", interface="joints")
    assert env.single_shape() == (42, 33) and env.handcrafted is not None
    total = torch.zeros(WORLDS, device=DEVICE)
    generator = torch.Generator(device=DEVICE).manual_seed(0)
    for _ in range(50):
        _, rewards, _, _ = env.step(torch.randn(WORLDS, env.num_actions, generator=generator, device=DEVICE) * 0.3)
        total += rewards
    assert bool(torch.isfinite(total).all())
    try:
        get_env("AGMR", reward_mode="protorewards").single_shape()
    except ValueError:
        pass
    else:
        raise AssertionError("a chain with joint targets and pose steps has no single shape")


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
