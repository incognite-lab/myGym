"""
Tests of the task of the compositionality experiment (myGym/gpu/envs/composition_task.py): chains with
Drop, Withdraw and repeated ProtoActions.

    solvable      a hand-written controller passes the milestones of every chain of the experiment in
                  order (A ... AGMDWAGR)
    repeats       a ProtoAction that occurs twice has one network; the observation names network and place
    targets       place target on the table and away from the object, final target floating; the
                  observation shows the place target until Rotate is active
    drop          the object is let go, lies at rest at the place target, and Withdraw leaves it there
    code          the one-hot code of the active part of the chain for a single network
    rewards       the staged hand-written reward is the change of its potential plus the milestones;
                  a protoreward starts from its own distance when its part of the chain begins
    limit         the step limit grows with the chain

Usage (from myGym/myGym, in the mygym-gpu environment):
    python unittest/test_gpu_composition.py [--device cuda] [--only text]
"""
import argparse
import os
import sys
import traceback

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

from myGym.gpu.envs.composition_task import MILESTONES, CompositionEnv
from myGym.gpu.envs.handcrafted import StagedHandcrafted

DEVICE = "cpu"
WORLDS = 48
STAGES = ("A", "AG", "AGM", "AGMD", "AGMDW", "AGMDWA", "AGMDWAG", "AGMDWAGR", "AGRDW")
_setup = None
_envs = {}


def setup():
    global _setup
    if _setup is None:
        from myGym.protoaction.common import load_setup
        _setup = load_setup()
        _setup["held_object_turns"] = "always"
        _setup["simulator"]["protorewards"] = "compositionality.json"
    return _setup


def get_env(chain, kind="pose", **options):
    """One environment per device and kind (building one takes a few seconds); the chain is switched."""
    key = (DEVICE, kind)
    if key not in _envs:
        if kind == "single":
            _envs[key] = CompositionEnv(setup(), chain, num_envs=WORLDS, device=DEVICE, seed=2, reward_mode="handcrafted",
                                        interface="joints", phase_input=8)
        else:
            _envs[key] = CompositionEnv(setup(), chain, num_envs=WORLDS, device=DEVICE, seed=2, interface=None if kind == "multi" else "pose")
    env = _envs[key]
    env.set_chain(chain)
    return env


def play(env, steps=None, until=None):
    """Scripted episodes, one per world. Returns success, milestones passed and the stages seen, per world."""
    n = env.num_envs
    running = torch.ones(n, dtype=torch.bool, device=env.device)
    success, passed = torch.zeros(n, device=env.device), torch.zeros(n, device=env.device)
    for step in range(steps or env.max_episode_length):
        obs, rewards, dones, extras = env.step(env.scripted_actions())
        ended = dones & running
        success += extras["episode"]["success"] * ended
        passed += extras["episode"]["subgoals"] * ended
        running &= ~dones
        if not bool(running.any()) or (until is not None and until(env)):
            break
    return success, passed


def test_scripted_controller_solves_every_chain():
    lines = []
    for chain in STAGES:
        env = get_env(chain)
        success, passed = play(env)
        beyond = passed >= 1
        rate, later = float(success.mean()), float(success[beyond].mean()) if bool(beyond.any()) else 0.0
        lines.append(f"{chain} {100 * rate:.0f} %")
        # the straight-line controller does not reach objects in the far corner of the table; what it reaches it finishes
        assert rate >= 0.6, f"{chain}: the scripted controller solved {100 * rate:.0f} % of the scenes"
        assert later >= 0.85, f"{chain}: of the scenes where the first approach passed, {100 * later:.0f} % were solved"
    print("      " + ", ".join(lines))


def test_repeated_protoactions_share_a_network():
    env = get_env("AGMDWAG", "multi")
    assert env.network_names == ["approach", "grasp", "move", "drop", "withdraw"], env.network_names
    assert env._stage_network.tolist() == [0, 1, 2, 3, 4, 0, 1]
    assert len(env.network_shapes) == 5 and env.max_episode_length == 7 * 256
    obs = env.reset()
    assert obs["owner"].tolist() == [0] * WORLDS and obs["stage"].tolist() == [0] * WORLDS
    env.reward.owner[:] = 5                                  # the second approach
    assert env._publish(obs["policy"])["owner"].tolist() == [0] * WORLDS
    env.reward.owner[:] = 6
    published = env._publish(obs["policy"])
    assert published["owner"].tolist() == [1] * WORLDS and published["stage"].tolist() == [6] * WORLDS
    env = get_env("AGMDWAGR", "multi")
    assert env.interfaces == ["joints"] * 7 + ["pose"]
    assert env.network_shapes[-1] == (env.num_obs, env.num_pose_actions) and env.network_shapes[0] == (42, env.num_actions)


def test_targets_place_on_the_table_and_final_floating():
    env = get_env("AGMDWAGR")
    env.reset()
    options, scene = env.options, setup()["scene"]
    actual = env.sim.object_pose("actual")
    rest = env._rest_height[env.variant]
    assert torch.allclose(env.place_pose[:, 2], rest + options["place_lift"], atol=1e-5)
    area = env._place_area
    assert bool(((env.place_pose[:, :2] >= area[:, 0] - 1e-6) & (env.place_pose[:, :2] <= area[:, 1] + 1e-6)).all())
    apart = (env.place_pose[:, :2] - actual[:, :2]).norm(dim=-1)
    assert float((apart >= options["place_min_distance"] - 1e-6).float().mean()) > 0.95, apart.min()
    assert bool((env.final_pose[:, 2] >= scene["target_area"][4] - 1e-6).all())
    # the place target is turned about the vertical axis only: relative to the rest orientation the x and y parts vanish
    from myGym.gpu.sim.kinematics import quat_conjugate, quat_mul
    relative = quat_mul(env.place_pose[:, 3:7], quat_conjugate(env._rest_orientation[env.variant]))
    assert float(relative[:, :2].abs().max()) < 1e-5
    assert torch.equal(env.goal_pose, env.place_pose), "the observation has to show the place target first"
    seen_final = torch.zeros(WORLDS, dtype=torch.bool, device=env.device)
    for _ in range(env.max_episode_length):
        obs, _, dones, _ = env.step(env.scripted_actions())
        stage = obs["stage"]
        rotating = stage == 7
        assert torch.equal(env.goal_pose[rotating], env.final_pose[rotating])
        assert torch.equal(env.goal_pose[~rotating], env.place_pose[~rotating])
        assert torch.equal(obs["policy"][:, 7:14], env.goal_pose)
        seen_final |= rotating
        if bool(seen_final.float().mean() > 0.6):
            break
    assert bool(seen_final.any()), "no world reached Rotate"


def test_rotate_inside_a_chain_goes_for_the_place_target():
    """AGRDW: Rotate is followed by Drop, so its target is the place target on the table, in position and orientation."""
    env = get_env("AGRDW")
    assert env._final_stage.tolist() == [False] * 5 and env._rotation_matters
    env.reset()
    assert torch.equal(env.goal_pose, env.place_pose)
    test = setup()["goal_test"]
    passed_rotate = torch.zeros(WORLDS, dtype=torch.bool, device=env.device)
    error = torch.full((WORLDS,), float("nan"), device=env.device)
    for _ in range(env.max_episode_length):
        before = env._obs["stage"].clone()
        obs, _, dones, extras = env.step(env.scripted_actions())
        assert torch.equal(env.goal_pose, env.place_pose), "no part of AGRDW goes for the floating target"
        now = (before == 2) & ((obs["stage"] == 3) & ~dones)
        error = torch.where(now, extras["episode"]["rotation_error_deg"], error)
        assert bool((extras["episode"]["position_error"][now] <= test["position"] + 1e-6).all())
        passed_rotate |= now
        if bool(passed_rotate.float().mean() > 0.6):
            break
    assert bool(passed_rotate.any()), "no world passed Rotate"
    assert float(error[passed_rotate].max()) <= test["orientation_deg"] + 1e-3, error[passed_rotate].max()
    assert env.max_episode_length == 5 * 256
    assert get_env("AGMDWAGR")._final_stage.tolist() == [False] * 7 + [True]


def test_drop_leaves_the_object_at_rest_and_withdraw_keeps_it():
    env = get_env("AGMDW")
    env.reset()
    tolerance = setup()["goal_test"]["position"]
    checked = torch.zeros(WORLDS, dtype=torch.bool, device=env.device)
    previous = env.reward.owner.clone()
    heights = []
    for _ in range(env.max_episode_length):
        obs, _, dones, extras = env.step(env.scripted_actions())
        stage = obs["stage"]
        entered = (stage == 4) & (previous == 3) & ~dones       # drop has just been passed
        if bool(entered.any()):
            actual = env.sim.object_pose("actual")[entered]
            assert not bool(env.held[entered].any()), "an object counted as dropped is still held"
            assert bool(((actual[:, :2] - env.place_pose[entered, :2]).norm(dim=-1) <= tolerance + 1e-6).all())
            heights.append((actual[:, 2] - env._rest_height[env.variant[entered]]).abs())
            checked |= entered
        won = extras["episode"]["success"] > 0
        assert not bool((won & (previous != 4)).any()), "success before the last milestone"
        previous = stage.clone()
    assert float(checked.float().mean()) > 0.5, "drop was passed in too few worlds to test it"
    # The rest height is that of an object standing as it is put on the table at a reset. An object that comes to
    # rest in another way (an apple on its side) lies a few millimetres off it, so single drops may exceed 1 cm;
    # none may stay at the height of the place target, which is "place_lift" (2 cm) above the rest height.
    heights = torch.cat(heights)
    assert float(heights.max()) < 0.02, f"a dropped object is {float(heights.max()):.3f} m from its rest height"
    far = float((heights > 0.01).float().mean())
    assert far <= 0.02, f"{100 * far:.1f} % of the dropped objects are more than 1 cm from their rest height"


def test_code_of_the_active_part_for_a_single_network():
    env = get_env("AGMDWAGR", "single")
    assert env.single_shape() == (50, env.num_actions), env.single_shape()
    obs = env.reset()
    assert obs["policy"].shape[1] == 42 + 8 + 12
    code = obs["policy"][:, 42:50]
    assert torch.equal(code.argmax(dim=1), obs["stage"]) and bool((code.sum(dim=1) == 1).all())
    for wanted in (3, 7):
        env.reward.owner[:] = wanted
        code = env._observation()["vector"][:, 42:50]
        assert code.argmax(dim=1).tolist() == [wanted] * WORLDS
    multi = get_env("AGMDWAGR", "multi")
    assert multi.reset()["policy"].shape[1] == 54, "the networks of the multi-network methods get no code"
    try:
        CompositionEnv.set_chain(env, "AGMDWAGRA")
    except ValueError:
        pass
    else:
        raise AssertionError("a chain longer than the code has to be refused")
    env.set_chain("A")


def test_staged_handcrafted_reward():
    reward = StagedHandcrafted("AGMDWR", 4, DEVICE)
    stage = torch.tensor([0, 2, 4, 5], device=DEVICE)
    zeros = torch.zeros(4, device=DEVICE)
    state = lambda d: (zeros + d, zeros + 2 * d, zeros + 3 * d, zeros + 0.1, zeros + 0.25)   # gripper-object, object-target, gripper-start, rotation, openness
    reward.start(torch.ones(4, dtype=torch.bool, device=DEVICE), stage, *state(0.1))
    no = torch.zeros(4, dtype=torch.bool, device=DEVICE)
    got = reward.compute(stage, *state(0.05), passed=no, success=no)
    # approach: reach 1 x 0.05; move: 10 x 0.1; withdraw: 1 x 0.15 + 10 x 0.1; rotate: 10 x 0.1 (rotation and gripper unchanged)
    assert torch.allclose(got, torch.tensor([0.05, 1.0, 1.15, 1.0], device=DEVICE), atol=1e-6), got
    yes = ~no
    got = reward.compute(stage, *state(0.05), passed=yes, success=torch.tensor([False, False, False, True], device=DEVICE))
    assert torch.allclose(got, torch.tensor([1.0, 1.0, 1.0, 6.0], device=DEVICE), atol=1e-6), got
    # the gripper part: open counts for approach, closed for move
    more_open = (zeros + 0.05, zeros + 0.1, zeros + 0.15, zeros + 0.1, zeros + 0.75)
    got = reward.compute(stage, *more_open, passed=no, success=no)
    assert torch.allclose(got, torch.tensor([0.25, -0.25, 0.25, -0.25], device=DEVICE), atol=1e-6), got


def test_rewards_of_an_episode():
    # hand-written reward: a solved episode collects every milestone and the success bonus on top of the potentials
    env = get_env("AGMD", "single")
    env.set_chain("AGMD", "handcrafted", "pose")
    n = env.num_envs
    total, running = torch.zeros(n, device=env.device), torch.ones(n, dtype=torch.bool, device=env.device)
    success = torch.zeros(n, dtype=torch.bool, device=env.device)
    for _ in range(env.max_episode_length):
        obs, rewards, dones, extras = env.step(env.scripted_actions())
        total += rewards * running
        success |= (extras["episode"]["success"] > 0) & running
        running &= ~dones
        if not bool(running.any()):
            break
    assert bool(success.any())
    weights = StagedHandcrafted.WEIGHTS
    least = 4 * weights["milestone"] + weights["success"]
    assert float(total[success].min()) > least, f"a solved episode earned {float(total[success].min()):.2f}, milestones alone give {least}"
    assert float(total[~success].max() if bool((~success).any()) else 0.0) < float(total[success].min())
    env.set_chain("A", "handcrafted", "joints")
    # protorewards: when Rotate begins, its distance is measured to the final target from the first step on
    env = get_env("AGMDWAGR")
    previous = env.reset()["stage"].clone()
    for _ in range(env.max_episode_length):
        obs, rewards, dones, _ = env.step(env.scripted_actions())
        stage = obs["stage"]
        began = (stage == 7) & (previous == 6) & ~dones
        if bool(began.any()):
            actual = env.sim.object_pose("actual")[began, :3]
            own = (actual - env.final_pose[began, :3]).norm(dim=-1)
            assert torch.allclose(env.reward.previous_distance[began], own, atol=1e-5)
            return
        previous = stage.clone()
    raise AssertionError("no world reached Rotate")


def test_step_limit_grows_with_the_chain():
    env = get_env("A", "multi")
    for chain in STAGES:
        env.set_chain(chain)
        assert env.max_episode_length == 256 * len(chain)
    assert set("AGMDWR") <= set(MILESTONES)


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
