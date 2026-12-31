"""
Tests of experiment 3, the task family of the PRAG generator on the GPU (myGym/gpu/prag_family.py):

    python unittest/test_gpu_prag_family.py [--only <text>] [--device cuda]

The tests of the task and of the driver need Bullet 4 and are skipped with a note without it.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PACKAGE = os.path.dirname(HERE)
sys.path.insert(0, os.path.dirname(PACKAGE))
sys.path.insert(0, PACKAGE)

FAMILY = ["A", "AG", "AW", "AGD", "AGM", "AGR", "AGMD", "AGMR", "AGRD", "AGRM", "AGMDW", "AGMRD", "AGRDW", "AGRMD", "AGMRDW", "AGRMDW"]
DEVICE = "cuda"


class Skip(Exception):
    pass


def need_simulator() -> None:
    try:
        import metamorphysics  # noqa: F401
    except ImportError:
        raise Skip("Bullet 4 (metamorphysics) is not installed")
    if DEVICE == "cuda" and not torch.cuda.is_available():
        raise Skip("no CUDA device")


def experiment_setup() -> dict:
    from myGym.gpu.envs.composition_task import DEFAULTS
    from myGym.protoaction.common import load_setup
    setup = load_setup(None)
    setup["held_object_turns"] = "always"
    setup["simulator"]["protorewards"] = "compositionality.json"
    setup["composition"] = dict(DEFAULTS, place_area=list(setup["scene"]["target_area"][:4]))
    return setup


_ENVS = {}


def get_env(chain: str, **options):
    """One environment per set of options, moved from chain to chain (building one takes seconds)."""
    need_simulator()
    from myGym.gpu.envs.composition_task import CompositionEnv
    key = json.dumps(options, sort_keys=True)
    if key not in _ENVS:
        _ENVS[key] = CompositionEnv(experiment_setup(), chain, num_envs=64, device=DEVICE, seed=3, **options)
    env = _ENVS[key]
    env.set_chain(chain)
    return env


def play_scripted(env) -> tuple:
    """One episode per world with the hand-written controller; returns (share solved, targets shown per part of the chain)."""
    n = env.num_envs
    running = torch.ones(n, dtype=torch.bool, device=env.device)
    solved = torch.zeros(n, dtype=torch.bool, device=env.device)
    shown = {}
    for _ in range(env.max_episode_length):
        stage = env.reward.owner.clone()
        for part in stage[running].unique().tolist():
            world = int(((stage == part) & running).nonzero()[0])
            shown.setdefault(part, (world, env.goal_pose[world].clone(), env.place_pose[world].clone(), env.final_pose[world].clone(),
                                    env.start_pose[world].clone()))
        _, _, dones, extras = env.step(env.scripted_actions())
        solved |= dones & running & (extras["episode"]["success"] > 0)
        running &= ~dones
        if not bool(running.any()):
            break
    return float(solved.float().mean()), shown


# ---- without the simulator ---------------------------------------------------------------------------
def test_targets_of_every_chain_of_the_family():
    from myGym.gpu.envs.composition_task import FINAL, PLACE, START, target_kinds
    expected = {
        "A": [PLACE], "AG": [PLACE, PLACE], "AW": [PLACE, START], "AGD": [PLACE, PLACE, START],
        "AGM": [PLACE] * 3, "AGR": [PLACE, PLACE, FINAL], "AGMD": [PLACE] * 4, "AGMR": [PLACE, PLACE, PLACE, FINAL],
        "AGRD": [PLACE] * 4, "AGRM": [PLACE, PLACE, FINAL, PLACE], "AGMDW": [PLACE] * 5, "AGMRD": [PLACE] * 5,
        "AGRDW": [PLACE] * 5, "AGRMD": [PLACE, PLACE, FINAL, PLACE, PLACE], "AGMRDW": [PLACE] * 6,
        "AGRMDW": [PLACE, PLACE, FINAL, PLACE, PLACE, PLACE],
        # the chains of the earlier experiment keep their targets
        "AGMDWAGR": [PLACE] * 7 + [FINAL], "AGMDWAG": [PLACE] * 7,
    }
    assert sorted(expected, key=lambda c: (len(c), c))[:16] == sorted(FAMILY, key=lambda c: (len(c), c))
    for chain, kinds in expected.items():
        assert target_kinds(chain) == kinds, f"{chain}: {target_kinds(chain)}"


def test_the_generator_gives_the_family():
    import prag_train
    setup = prag_train.load_setup(prag_train.DEFAULT_CONFIG)[0]
    family = prag_train.chain_family(setup, max_length=8, samples=300, seed=1)
    assert family["chains"] == FAMILY, family["chains"]
    lengths = family["lengths"]
    assert max(lengths) == 7 and not lengths[7]["kept"], "the search has to end at the first length without a sequence"
    assert lengths[7]["in_circles"] == lengths[7]["orders_sampled"] > 50
    assert lengths[3]["kept"]["AGM"] == 9, "approach, grasp, move: three objects to three places"
    again = prag_train.chain_family(setup, max_length=3, samples=300, seed=1)
    assert again["chains"] == FAMILY[:6] and again["lengths"][3] == lengths[3], "the same seed has to give the same family"


def test_check_grid():
    from myGym.gpu.prag_family import check_grid
    grid = check_grid(98_304, 1_966_080, 8, 3_932_160, 39_321_600)
    assert grid[:8] == [1_966_080 * k for k in range(1, 9)]
    assert grid[8:] == [15_728_640 + 3_932_160 * k for k in range(1, 7)] and grid[-1] == 39_321_600
    assert all(step % 98_304 == 0 for step in grid)
    assert check_grid(100, 250, 2, 500, 900) == [200, 400, 900]             # whole rollouts, never beyond the cap


def test_order_of_the_tasks_follows_the_tree():
    from myGym.gpu.prag_family import curriculum_order
    order = curriculum_order(FAMILY)
    assert order == ["A", "AG", "AGM", "AGMR", "AGMRD", "AGMRDW", "AGMD", "AGMDW", "AGR", "AGRM", "AGRMD", "AGRMDW", "AGRD", "AGRDW", "AGD", "AW"], order
    for place, task in enumerate(order):
        assert place == 0 or task[:-1] in order[:place], f"{task} comes before the task it extends"
    # the six ProtoActions are met along the longest task, in its first six places
    assert [task for place, task in enumerate(order) if not set(task) <= set("".join(order[:place]))] == order[:6]
    assert curriculum_order(list(reversed(FAMILY))) == order, "the order does not depend on how the family is listed"
    assert curriculum_order(["A", "AG", "AW"]) == ["A", "AG", "AW"]
    assert curriculum_order(["AGM", "A", "AGMD"]) == ["A", "AGM", "AGMD"], "a task without the task it extends starts a tree of its own"


def test_rule_that_ends_a_task():
    from myGym.gpu.compositionality import reached
    assert reached([0, 50, 91, 89, 92, 95], False, 90.0, 2) == {"first": 4, "confirmed": 5}
    assert reached([95, 20], False, 90.0, 2) is None, "one evaluation at the threshold is not enough for a network in training"
    assert reached([10, 20, 30], False, 90.0, 2) is None


def test_report_from_records():
    """The numbers of the report from hand-made records of two methods."""
    from myGym.gpu import prag_family_report as report
    tasks = ["A", "AG", "AGM"]
    setup = {"gpu": {"tasks": tasks, "methods": ["prag_library", "classical"], "seeds": [1], "steps": {"cap": 40, "grid": [10, 20, 30, 40]},
                     "threshold": 90.0}}

    def state(steps, start, final=None):
        entries, total = [], 0
        for chain, (to_threshold, trained_steps) in zip(tasks, steps):
            entries.append({"chain": chain, "steps_to_threshold": to_threshold, "steps": trained_steps, "start_total_steps": total,
                            "end_success": {"sampled": 95.0 if to_threshold is not None else 40.0, "mean": 99.0}, "start_success": start,
                            "trained": ["x"] if trained_steps else [], "new": []})
            total += trained_steps
        result = {"status": "done", "tasks": entries, "total_steps": total, "training_seconds": 60.0, "evaluation_seconds": 30.0}
        if final:
            result["final_success"] = dict(zip(tasks, final))
        return result

    runs = {"prag_library": {1: state([(10, 20), (10, 20), (0, 0)], 93.0, final=[99.0, 98.0, 93.0])},
            "classical": {1: state([(10, 20), (30, 40), (None, 40)], 0.0)}}
    summary = report.summarise(setup, runs)
    library, classical = summary["prag_library"]["family"][1], summary["classical"]["family"][1]
    assert library["tasks_solved"] == 3 and library["steps_spent"] == 40 and library["steps_to_threshold_sum"] == 20
    assert library["events"] == [10, 30, 40], "a task without training counts from the step the library had then"
    assert library["trainings"] == 2 and library["final_tasks_at_threshold"] == 3
    assert classical["tasks_solved"] == 2 and classical["at_cap"] == ["AGM"]
    assert classical["steps_to_threshold_sum"] == 10 + 30 + 40, "a task at the cap counts with the cap"
    assert classical["events"] == [10, 50] and classical["mean_final_success"] is None
    assert report.steps_cell([None, 10_000_000], 40_000_000) == "≥ 25.0 M (1/2)"
    assert report.steps_cell([None, None], 40_000_000) == "never (0/2)"


# ---- the task ----------------------------------------------------------------------------------------
def test_withdraw_without_carrying_leaves_the_object_where_it_lies():
    env = get_env("AW", interface="pose")
    env.reset()
    solved, shown = play_scripted(env)
    world, goal, place, _, start = shown[1]
    assert torch.equal(goal, start) and not torch.equal(goal, place), "withdraw after approach has the object's own place as its target"
    lift = env.options["place_lift"]
    assert abs(float(start[2] - env._rest_height[env.variant[world]]) - lift) < 1e-5
    assert torch.equal(shown[0][1], shown[0][2]), "approach shows the place target, as in every other chain"
    assert solved >= 0.6, f"the hand-written controller solved only {100 * solved:.0f} % of AW"


def test_drop_without_carrying_puts_the_object_down_where_it_was():
    env = get_env("AGD", interface="pose")
    env.reset()
    solved, shown = play_scripted(env)
    assert torch.equal(shown[2][1], shown[2][4]), "drop after grasp has the object's own place as its target"
    assert torch.equal(shown[1][1], shown[1][2])
    assert solved >= 0.6, f"the hand-written controller solved only {100 * solved:.0f} % of AGD"


def test_rotate_before_move_goes_for_the_floating_target():
    env = get_env("AGRMD", interface="pose")
    env.reset()
    solved, shown = play_scripted(env)
    assert torch.equal(shown[2][1], shown[2][3]), "rotate that a move follows goes for the floating target"
    assert torch.equal(shown[3][1], shown[3][2]) and torch.equal(shown[4][1], shown[4][2]), "move and drop go for the place target"
    assert solved >= 0.5, f"the hand-written controller solved only {100 * solved:.0f} % of AGRMD"


def test_code_of_the_protoaction_for_a_single_network():
    from myGym.gpu.envs.composition_task import ORDER
    from myGym.gpu.envs.protoaction_task import WAY_NUMBERS
    env = get_env("AGD", interface="joints", phase_input=8, phase_code="letter", reward_mode="handcrafted")
    plain = get_env("AGD", interface="joints")
    assert env.single_shape()[0] == plain.single_shape()[0] + 8
    obs = env.reset()
    scene = env.num_base_obs - 8                     # the code follows the numbers of the scene; the way numbers of pose steps come last
    code = obs["policy"][:, scene:scene + 8]
    assert torch.equal(code.argmax(dim=1), torch.full((env.num_envs,), ORDER.index("A"), device=env.device)) and bool((code.sum(dim=1) == 1).all())
    # put some worlds into the third part by hand and read the code again
    env.reward.owner[:5] = 2
    code = env._observation()["vector"][:, scene:scene + 8]
    assert code[:5].argmax(dim=1).tolist() == [ORDER.index("D")] * 5 and code[5:].argmax(dim=1).tolist() == [ORDER.index("A")] * (env.num_envs - 5)
    by_index = get_env("AGD", interface="joints", phase_input=8, reward_mode="handcrafted")
    by_index.reset()
    by_index.reward.owner[:5] = 2
    assert by_index._observation()["vector"][:5, scene:scene + 8].argmax(dim=1).tolist() == [2] * 5, "the default code is the place in the chain"
    assert obs["policy"].shape[1] == env.num_base_obs + WAY_NUMBERS


# ---- the driver --------------------------------------------------------------------------------------
def test_driver_runs_library_and_kept_network():
    """prepare, launch and report from the command line: three tasks, a few rollouts."""
    need_simulator()
    with tempfile.TemporaryDirectory() as folder:
        out = os.path.join(folder, "family")
        environment = dict(os.environ, OMP_NUM_THREADS="1", PYTHONPATH=os.pathsep.join([os.path.dirname(PACKAGE), os.environ.get("PYTHONPATH", "")]))

        def call(*words):
            result = subprocess.run([sys.executable, "-m", *words], cwd=PACKAGE, env=environment, capture_output=True, text=True)
            assert result.returncode == 0, (result.stdout + result.stderr)[-1500:]
            return result.stdout

        text = call("myGym.gpu.prag_family", "prepare", "--out", out, "--tasks", "A", "AW", "AG", "--methods", "prag_library", "classical_curriculum",
                    "--worlds", "64", "--evaluation-worlds", "32", "--check", "1536", "--fine-checks", "1", "--coarse-check", "1536", "--cap", "3072",
                    "--samples", "300", "--max-length", "3")
        assert "family: 3 tasks: A AG AW" in text, text[-400:]
        with open(os.path.join(out, "setup.json")) as file:
            setup = json.load(file)
        assert setup["gpu"]["steps"]["grid"] == [1536, 3072] and setup["gpu"]["targets"]["AW"] == ["place", "start"]
        assert setup["gpu"]["order"] == "tree" and setup["gpu"]["tasks"] == ["A", "AG", "AW"] and setup["gpu"]["evaluate_within"] == 15.0
        assert setup["generator"]["chains"] == FAMILY[:6] and len(setup["preregistration"]["expectations"]) >= 5
        call("myGym.gpu.prag_family", "launch", "--out", out, "--device", DEVICE)
        states = {}
        for method in ("prag_library", "classical_curriculum"):
            with open(os.path.join(out, "runs", method, "seed_1", "state.json")) as file:
                states[method] = json.load(file)
            assert states[method]["status"] == "done" and [entry["chain"] for entry in states[method]["tasks"]] == ["A", "AG", "AW"]
            assert set(states[method]["final_success"]) == {"A", "AG", "AW"}
        library = states["prag_library"]["tasks"]
        assert library[0]["trained"] == ["approach"] and library[1]["trained"] == ["grasp"] and library[1]["frozen"] == ["approach"]
        assert library[2]["trained"] == ["withdraw"] and library[2]["frozen"] == ["approach"], "only the new ProtoAction is trained"
        assert sorted(states["prag_library"]["network_steps"]) == ["approach", "grasp", "withdraw"]
        for name in ("approach", "grasp", "withdraw"):                  # the library is stored whole after every task
            assert os.path.exists(os.path.join(out, "runs", "prag_library", "seed_1", "task_03_AW", f"{name}.pt"))
        kept = states["classical_curriculum"]
        assert all(entry["networks"] == ["policy"] and entry["trained"] == ["policy"] for entry in kept["tasks"])
        assert kept["tasks"][1]["new"] == [] and kept["network_updates"]["policy"] > kept["tasks"][0]["steps"] // setup["gpu"]["steps"]["iteration"]
        assert "seed 1 is done" in call("myGym.gpu.prag_family", "launch", "--out", out, "--device", DEVICE), "finished runs are kept"
        call("myGym.gpu.prag_family_report", "--out", out)
        with open(os.path.join(out, "report", "report.md")) as file:
            text = file.read()
        assert "| `AW` |" in text and "tasks_solved.png" in text
        for name in ("tasks_solved.png", "success_map.png", "results.json"):
            assert os.path.getsize(os.path.join(out, "report", name)) > 500


def main() -> int:
    global DEVICE
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", default=None, help="run the tests whose name contains this text")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    DEVICE = args.device
    tests = [(name, function) for name, function in globals().items() if name.startswith("test_") and callable(function)]
    if args.only:
        tests = [(name, function) for name, function in tests if args.only in name]
    failed = skipped = 0
    for name, function in tests:
        try:
            function()
            print(f"PASS  {name}", flush=True)
        except Skip as reason:
            skipped += 1
            print(f"SKIP  {name}: {reason}", flush=True)
        except Exception as error:
            failed += 1
            print(f"FAIL  {name}: {type(error).__name__}: {error}", flush=True)
    if failed:
        print(f"\n{failed} of {len(tests)} tests failed")
        return 1
    print(f"\nAll tests passed! ({len(tests) - skipped} run, {skipped} skipped; device {DEVICE})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
