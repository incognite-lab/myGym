"""
Tests that the predicates are the same thing in all four places they live in:

    simulator    myGym/envs/predicates.py            (PyBullet, one world)
    generator    myGym/rddl/rddl/src/rddl/predicates.py
    translation  myGym/rddl/rddl_to_mygym.py         (generated task -> myGym config)
    GPU tasks    myGym/gpu/envs/predicates.py        (tensors, N worlds)

    names         every predicate of the simulator exists in the other three under the same name
    sides         LeftOf and RightOf need the boxes apart; overlapping boxes are neither
    new           ObjectAtPose, Lifted, AtRest and GripperAway on simple cases
    resolver      lists as written in a config: negation, the old name Reachable, errors, failed predicates
    same verdict  simulator and tensor versions agree on random scenes, predicate by predicate
    generator     the new classes can be used; a domain written before them still loads
    translation   Rotate tasks get a turned target and ObjectAtPose; the extra checks only when asked
    gpu task      a generated task's predicates gate the stages of the composition task

Usage (from myGym/myGym, in the mygym-gpu environment):
    python unittest/test_predicate_layers.py [--device cuda] [--only text]

The last test needs the GPU simulator (Bullet 4); it is skipped where that is not installed.
"""
import argparse
import os
import subprocess
import sys
import tempfile
import traceback

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
MYGYM = os.path.dirname(HERE)
sys.path.insert(0, MYGYM)
sys.path.insert(0, os.path.dirname(MYGYM))

from myGym.envs import predicates as sim
from myGym.gpu.envs import predicates as gpu
from myGym.rddl import rddl_to_mygym as translation

DEVICE = "cpu"
GENERATOR = os.path.join(MYGYM, "rddl", "rddl")
GENERATOR_ONLY = {"Exists"}          # says that the angle of a Rotate is defined; nothing to check in a scene


# ---------- stand-ins for PyBullet bodies ----------

def matrix_of(quat) -> np.ndarray:
    x, y, z, w = np.asarray(quat, dtype=float) / np.linalg.norm(quat)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def quat_about(axis, degrees) -> list:
    axis = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    half = np.radians(degrees) / 2.0
    return list(axis * np.sin(half)) + [float(np.cos(half))]


class FakeBullet:
    """The PyBullet calls the predicates make, answered from the stand-in bodies."""

    def __init__(self):
        self.bodies = {}

    def getMatrixFromQuaternion(self, quat):
        return matrix_of(quat).reshape(-1).tolist()

    def getBaseVelocity(self, uid):
        return self.bodies[uid].linear, self.bodies[uid].angular

    def getAABB(self, uid):
        return self.bodies[uid].box()

    def getOverlappingObjects(self, low, high):
        found = []
        for uid, body in self.bodies.items():
            body_low, body_high = body.box()
            if body.solid and all(body_low[i] <= high[i] and body_high[i] >= low[i] for i in range(3)):
                found.append((uid, -1))
        return found

    def getContactPoints(self, bodyA, bodyB):
        return []

    def getCollisionShapeData(self, uid, link):
        return [object()] if self.bodies[uid].solid else []


class StubBody:
    def __init__(self, bullet, name, position, orientation=(0, 0, 0, 1), half=(0.03, 0.03, 0.03), centre=(0, 0, 0),
                 start=None, linear=(0, 0, 0), angular=(0, 0, 0), solid=True):
        self.p, self.name, self.uid, self.solid = bullet, name, len(bullet.bodies) + 1, solid
        self.position, self.orientation = np.asarray(position, dtype=float), np.asarray(orientation, dtype=float)
        self.half = np.asarray(half, dtype=float) if solid else np.zeros(3)
        self.centre = np.asarray(centre, dtype=float) if solid else np.zeros(3)
        start = list(self.position) + list(self.orientation) if start is None else list(start)
        self.init_position, self.init_orientation = start[:3], start[3:7]
        self.linear, self.angular = linear, angular
        bullet.bodies[self.uid] = self

    def get_position(self):
        return self.position.tolist()

    def get_orientation(self):
        return self.orientation.tolist()

    def box(self):
        rotation = matrix_of(self.orientation)
        middle, extent = self.position + rotation @ self.centre, np.abs(rotation) @ self.half
        return (middle - extent).tolist(), (middle + extent).tolist()

    def get_bounding_box(self):
        low, high = self.box()
        return [low, None, None, None, high, None, None, None]


class StubGripper:
    name = "g1"

    def __init__(self, position, metric=1.0, carried=()):
        self.position, self.metric = list(position), float(metric)
        self.magnetized_objects = {body: 0 for body in carried}

    def get_position(self):
        return self.position

    def get_gjoints_states(self):
        return [self.metric]

    def check_gripper_status(self, states):
        metric = states[0]
        return ("close" if metric <= 0.15 else "open" if metric >= 0.85 else "neutral"), metric


class StubEnv:
    """What a PredicateResolver asks an environment for."""
    workspace = "table"

    def __init__(self, gripper, table, gripper_at_distance=None, goal_test=None):
        self.robot, self.static_scene_objects = gripper, {"table": table}
        self.gripper_at_distance, self.goal_test = gripper_at_distance, goal_test


def simulator_verdict(name, arguments, objects, gripper_at=None, tolerance=None) -> bool:
    call = sim.PredicateCall(name, list(arguments))
    return sim.PredicateResolver._check_predicate(call, objects, None, gripper_at, tolerance)


# ---------- tests ----------

def test_every_layer_has_the_same_predicates():
    simulator = set(sim.PREDICATE_NAMES)
    assert len(simulator) == 24, sorted(simulator)
    assert set(gpu.PREDICATE_NAMES) == simulator, simulator ^ set(gpu.PREDICATE_NAMES)
    assert set(translation.CHECKABLE_PREDICATES) == simulator, simulator ^ set(translation.CHECKABLE_PREDICATES)
    assert {name: arity for name, (arity, _check) in gpu.PREDICATES.items()} == \
           {name: arity for name, (arity, _check) in sim.PREDICATES.items()}, "a predicate takes other arguments in one layer"
    assert sim.PREDICATE_ALIASES == gpu.PREDICATE_ALIASES
    for constant in ("TOLERANCE", "TOLERANCE_DEG", "CLOSE", "FAR", "POSE_TOLERANCE_DEG", "LIFT_HEIGHT", "REST_SPEED", "REST_TURN", "AWAY"):
        assert getattr(sim, constant) == getattr(gpu, constant), f"{constant} differs between simulator and tensors"
    assert sim.IsHolding.DISTANCE_THRESHOLD == gpu.HOLDING_DISTANCE

    listed = subprocess.run([sys.executable, "generate.py", "--inspect"], cwd=GENERATOR, capture_output=True, text=True,
                            env={**os.environ, "PYTHONPATH": os.path.join(GENERATOR, "src")})
    assert listed.returncode == 0, listed.stderr[-400:]
    lines = listed.stdout.splitlines()
    generator = {name.strip() for name in lines[lines.index("Predicates:") + 1].split(",")}
    assert generator == simulator | GENERATOR_ONLY, generator ^ (simulator | GENERATOR_ONLY)
    assert GENERATOR_ONLY == set(translation.UNCHECKED_PREDICATES)
    print(f"      {len(simulator)} predicates in the simulator, the translation and as tensors; the generator has them and {', '.join(GENERATOR_ONLY)}")


def test_left_and_right_need_the_boxes_apart():
    bullet = FakeBullet()
    a = StubBody(bullet, "a", (0, 0, 0))
    same = StubBody(bullet, "same", (0, 0.02, 0))            # overlaps a along y
    left = StubBody(bullet, "left", (0, 0.3, 0))             # +y: the robot looks along +x
    front = StubBody(bullet, "front", (-0.3, 0, 0))
    objects = {body.name: body for body in (a, same, left, front)}
    verdict = lambda name, one, two: simulator_verdict(name, (one, two), objects)
    assert not verdict("LeftOf", "a", "same") and not verdict("RightOf", "a", "same"), "overlapping boxes are neither left nor right"
    assert verdict("LeftOf", "left", "a") and not verdict("RightOf", "left", "a")
    assert verdict("RightOf", "a", "left") and not verdict("LeftOf", "a", "left")
    assert verdict("InFrontOf", "front", "a") and verdict("Behind", "a", "front") and not verdict("Behind", "front", "a")
    # along the other axis the pairs say nothing: the boxes overlap there
    assert not verdict("LeftOf", "front", "a") and not verdict("RightOf", "front", "a")


def test_new_predicates_of_the_simulator():
    bullet = FakeBullet()
    target = StubBody(bullet, "target", (0.3, 0, 0.2), quat_about((0, 0, 1), 40), solid=False)
    turned = StubBody(bullet, "turned", (0, 0, 0.03), quat_about((0, 0, 1), 30))
    other_sign = StubBody(bullet, "other_sign", (0, 0, 0.03), [-v for v in quat_about((0, 0, 1), 40)])
    unturned = StubBody(bullet, "unturned", (0, 0, 0.03))
    pose = sim.ObjectAtPose()
    assert abs(pose.angle_deg(turned.get_orientation(), target.get_orientation()) - 10) < 1e-6
    assert pose.check(turned, target) and pose.check(other_sign, target), "10 degrees away, and the same orientation with the other sign"
    assert not pose.check(unturned, target) and pose.check(unturned, target, tolerance_deg=45)
    assert not pose.check(turned, target, tolerance_deg=5)

    lying = StubBody(bullet, "lying", (0, 0, 0.03))
    raised = StubBody(bullet, "raised", (0, 0, 0.10), start=(0, 0, 0.03, 0, 0, 0, 1))
    barely = StubBody(bullet, "barely", (0, 0, 0.05), start=(0, 0, 0.03, 0, 0, 0, 1))
    assert sim.Lifted().check(raised) and not sim.Lifted().check(lying) and not sim.Lifted().check(barely)

    falling = StubBody(bullet, "falling", (0, 0, 0.2), linear=(0, 0, -0.5))
    spinning = StubBody(bullet, "spinning", (0, 0, 0.03), angular=(0, 0, 2.0))
    gripper = StubGripper((0, 0, 0.03), metric=0.0, carried=[lying])
    rest = sim.AtRest()
    assert rest.check(lying) and not rest.check(falling) and not rest.check(spinning)
    assert not rest.check(lying, gripper), "an object in the gripper is not at rest"
    assert rest.check(raised, gripper)

    away = sim.GripperAway()
    assert not away.check(StubGripper((0, 0, 0.08)), lying), "5 cm is not away, although GripperAt (2 cm) is false there"
    assert away.check(StubGripper((0, 0, 0.20)), lying)


def test_lists_as_written_in_a_config():
    bullet = FakeBullet()
    table = StubBody(bullet, "desk", (0, 0, -0.5), half=(2, 2, 0.5))
    apple = StubBody(bullet, "apple", (0.1, 0, 0.03))
    can = StubBody(bullet, "can", (0.1, 0.3, 0.03))
    gripper = StubGripper((0.1, 0, 0.04), metric=1.0)
    env = StubEnv(gripper, table, gripper_at_distance=0.05)
    placed = {"actual_state": apple, "goal_state": can}
    lists = {"subgoal1": ["GripperAt(apple): True", "GripperOpen(): True", "GripperClosed(): False", "OnTop(apple,table): True",
                          "LeftOf(can,apple): True", "Near(apple,can): False", "Lifted(apple): False", "AtRest(apple): True",
                          "Reachable(apple)"],
             "goal": ["IsHolding(apple): True", "GripperAway(apple): True", "Above(apple,table)"]}
    first, goal = sim.SubgoalPredicateResolver(1), sim.GoalPredicateResolver()
    assert first.check(placed, env, lists), first.get_failed_predicates(placed, env, lists)
    assert not goal.check(placed, env, lists)
    assert goal.get_failed_predicates(placed, env, lists) == ["IsHolding(apple): True", "GripperAway(apple): True"]
    assert goal.get_failed_predicates(placed, env, lists, first_only=True) == ["IsHolding(apple): True"]
    assert sim.SubgoalPredicateResolver(7).check(placed, env, lists), "a list that is not there asks for nothing"

    for wrong, word in ((["Hovering(apple)"], "Unknown predicate"), (["Near(apple)"], "expects 2"),
                        (["Near(apple,pear)"], "no object named pear"), (["Near apple"], "Invalid predicate format")):
        try:
            goal.check(placed, env, {"goal": wrong})
        except ValueError as error:
            assert word in str(error), error
        else:
            raise AssertionError(f"{wrong} was accepted")

    # the tensor version reads the same lists; apple and can are its "object" and "target"
    checks = gpu.TensorPredicates([lists], names={"apple": "object", "can": "target"}, bodies=("object", "target", "table"))
    assert [call.name for call in checks.lists["subgoal1"]][:3] == ["GripperAt", "GripperOpen", "GripperOpen"]
    assert checks.lists["subgoal1"][-1].name == "IsReachable"
    for wrong, word in ((["Hovering(apple)"], "Unknown predicate"), (["Near(apple)"], "expects 2"), (["Near(apple,pear)"], "no body named pear")):
        try:
            gpu.TensorPredicates({"goal": wrong}, names={"apple": "object"}, bodies=("object", "target", "table"))
        except ValueError as error:
            assert word in str(error), error
        else:
            raise AssertionError(f"{wrong} was accepted")


def random_scenes(count, rng, first_solid=True):
    """Stand-in bodies of `count` worlds and the same worlds as a tensor Scene (float64, so thresholds fall the same way)."""
    from myGym.utils.helpers import get_robot_dict
    reachable = get_robot_dict()["g1"]["reachable"]
    turn = lambda: quat_about(rng.normal(size=3), rng.choice([0, 0, 8, 25, 90, 170]) * rng.uniform(0.5, 1.0))
    worlds, columns = [], {key: [] for key in ("a", "b", "gripper", "metric")}
    for _ in range(count):
        bullet = FakeBullet()
        half_a, half_b = rng.uniform(0.02, 0.06, size=3), rng.uniform(0.03, 0.12, size=3)
        position_a = rng.uniform((-0.9, -0.7, 0.0), (0.5, 0.4, 0.4))
        kind = rng.choice(["touch", "stacked", "under", "side", "apart", "far", "same"])
        shift = {"touch": rng.uniform(-0.12, 0.12, size=3), "stacked": np.array([rng.uniform(-0.03, 0.03), rng.uniform(-0.03, 0.03), -(half_a[2] + half_b[2]) + rng.uniform(-0.01, 0.03)]),
                 "under": np.array([0.0, 0.0, half_a[2] + half_b[2] + rng.uniform(0.0, 0.2)]),
                 "side": rng.choice([-1, 1]) * np.array([0.0, half_a[1] + half_b[1] + rng.uniform(0.0, 0.05), 0.0]) if rng.random() < 0.5
                 else rng.choice([-1, 1]) * np.array([half_a[0] + half_b[0] + rng.uniform(0.0, 0.05), 0.0, 0.0]),
                 "apart": rng.uniform(-0.6, 0.6, size=3), "far": rng.choice([-1, 1], size=3) * rng.uniform(1.5, 3.0, size=3),
                 "same": rng.uniform(-0.012, 0.012, size=3)}[kind]
        start = list(position_a + np.array([0.0, 0.0, -rng.choice([0.0, 0.02, 0.05, 0.2])])) + turn()
        a = StubBody(bullet, "a", position_a, turn(), half_a, rng.uniform(-0.01, 0.01, size=3), start=start,
                     linear=rng.choice([0.0, 0.03, 0.2]) * rng.normal(size=3) / 2, angular=rng.choice([0.0, 0.2, 2.0]) * rng.normal(size=3) / 2,
                     solid=first_solid)
        b = StubBody(bullet, "b", position_a + shift, turn() if kind not in ("stacked", "under") else (0, 0, 0, 1), half_b)
        grip = StubGripper(position_a + rng.choice([0.0, 0.015, 0.06, 0.12, 0.3]) * rng.normal(size=3) / 1.7,
                           metric=rng.choice([0.0, 0.1, 0.5, 0.9, 1.0]), carried=[a] if rng.random() < 0.3 else [])
        worlds.append({"a": a, "b": b, "gripper": grip, "robot": grip})
        columns["a"].append(a), columns["b"].append(b), columns["gripper"].append(grip.position), columns["metric"].append(grip.metric)
    tensor = lambda rows: torch.tensor(np.asarray(rows, dtype=float), dtype=torch.float64, device=DEVICE)

    def body(stubs, solid=True):
        return gpu.Body(tensor([s.position for s in stubs]), tensor([s.orientation for s in stubs]),
                        half=tensor([s.half for s in stubs]) if solid else None, centre=tensor([s.centre for s in stubs]) if solid else None,
                        velocity=tensor([list(s.linear) + list(s.angular) for s in stubs]),
                        start=tensor([s.init_position + s.init_orientation for s in stubs]), solid=solid)
    first = body(columns["a"], first_solid)
    first.held = torch.tensor([world["a"] in world["gripper"].magnetized_objects for world in worlds], device=DEVICE)
    scene = gpu.Scene({"a": first, "b": body(columns["b"])}, tensor(columns["gripper"]), tensor(columns["metric"]),
                      reachable=tensor(reachable), gripper_at_distance=0.05, pose_tolerance_deg=12.0)
    return worlds, scene


def test_simulator_and_tensors_give_the_same_verdict():
    rng = np.random.default_rng(5)
    arguments = {0: (), 1: ("a",), 2: ("a", "b")}
    one_sided = []
    for first_solid in (True, False):
        worlds, scene = random_scenes(600, rng, first_solid)
        for name, (arity, check) in gpu.PREDICATES.items():
            for order in ([arguments[arity]] if arity < 2 else [("a", "b"), ("b", "a")]):
                tensors = check(scene, *(scene.bodies[body] for body in order)).cpu().numpy()
                simulator = np.array([simulator_verdict(name, order, world, gripper_at=0.05, tolerance=12.0) for world in worlds])
                differing = np.nonzero(tensors != simulator)[0]
                assert differing.size == 0, (f"{name}{order}: {differing.size} of {len(worlds)} worlds differ, "
                                             f"first world {differing[0]}: simulator {simulator[differing[0]]}")
                if first_solid and (simulator.all() or not simulator.any()):
                    one_sided.append(f"{name}{order}")
    assert not one_sided, f"the random scenes never show both verdicts of: {', '.join(one_sided)}"
    print(f"      {len(gpu.PREDICATES)} predicates, 600 random scenes with a solid first body and 600 with a pose only: no difference")


def test_generator_knows_the_predicates_and_old_domains_still_load():
    # with the bundled domain: one of the new classes in an action, and symbolic values that can be set and read
    code = """
import testing_utils
from rddl.core import Operand
from rddl.operators import NotOp, ParallelAndOp
from rddl.predicates import AtRest, GripperAway, Lifted, LeftOf, IsHolding
from testing_utils import Apple, TiagoGripper
import numpy as np
gripper, apple, pear = TiagoGripper("g"), Apple("apple"), Apple("pear")
apple.set_position(np.array([0.0, 0.0, 0.5])); pear.set_position(np.array([0.0, 0.4, 0.0])); gripper.set_position(np.array([0.0, 0.0, 0.0]))
lifted = Lifted(); lifted.bind({"object": apple})
away = GripperAway(); away.bind({"gripper": gripper, "object": apple})
left = LeftOf(); left.bind({"object_A": pear, "object_B": apple})
assert lifted.decide() and away.decide() and left.decide()
assert ParallelAndOp(left=lifted, right=away).decide() and not NotOp(operand=lifted).decide()
print("VARIABLES", list(GripperAway._VARIABLES), list(LeftOf._VARIABLES), list(Lifted._VARIABLES))
"""
    result = subprocess.run([sys.executable, "-c", code], cwd=os.path.join(GENERATOR, "tests"), capture_output=True, text=True,
                            env={**os.environ, "PYTHONPATH": os.path.join(GENERATOR, "src") + os.pathsep + os.path.join(GENERATOR, "tests")})
    assert result.returncode == 0, result.stderr[-800:]
    assert "VARIABLES ['gripper', 'object'] ['object_A', 'object_B'] ['object']" in result.stdout

    # a domain that maps only what the generator needed before: the classes exist, and say what is missing when asked
    code = """
from rddl import Operand
Operand.set_mapping({key: (lambda *a: True) for key in ("is_holding", "euclidean_distance", "is_reachable", "gripper_at",
    "gripper_open", "object_at", "object_at_pose", "exists", "on_top", "distance_reward", "gripper_open_reward",
    "gripper_close_reward", "rotate_reward")} | {"near_threshold": 0.1})
import rddl.actions
from rddl.predicates import Lifted
try:
    Lifted._0_LIFTED_CHECK(None)
except NotImplementedError as error:
    print("MISSING", error)
"""
    result = subprocess.run([sys.executable, "-c", code], cwd=GENERATOR, capture_output=True, text=True,
                            env={**os.environ, "PYTHONPATH": os.path.join(GENERATOR, "src")})
    assert result.returncode == 0, result.stderr[-800:]
    assert "MISSING the domain maps no simulator function 'lifted'" in result.stdout, result.stdout[-300:]


_tasks = None


def generated_tasks():
    """One generated task per chain, from the real generator (lengths 3 to 6, with Rotate)."""
    global _tasks
    if _tasks is None:
        import yaml
        from myGym.rddl.rddl_filters import find_degeneracy
        from myGym.rddl.rddl_train import run_generator
        _tasks = {}
        for length in (3, 4, 5, 6):
            with tempfile.TemporaryDirectory() as folder:
                output = os.path.join(folder, "tasks.yaml")
                result = run_generator({"sequence_lengths": [length], "n_repeats": 300,
                                        "allowed_actions": ["Approach", "Grasp", "Move", "Rotate", "Drop", "Withdraw"],
                                        "allowed_entities": ["TiagoGripper", "apple", "tuna_can", "banana", "RandomRotation"]}, output, seed=1)
                assert result.returncode == 0, result.stderr[-400:]
                with open(output) as f:
                    tasks = yaml.safe_load(f)["tasks"][length]
            for task in tasks:
                if not find_degeneracy(task):
                    _tasks.setdefault("".join(translation.ACTION_TO_CODE[action.lower()] for action in task["action_list"]), task)
    return _tasks


def base_config():
    import commentjson
    with open(os.path.join(MYGYM, "rddl", "rddl_config.json")) as f:
        return commentjson.load(f)


def test_translation_of_rotate_and_of_the_extra_checks():
    tasks, base = generated_tasks(), base_config()
    expected = {"AGD", "AGM", "AGR", "AGMD", "AGMR", "AGRD", "AGRM", "AGMDW", "AGMRD", "AGRDW", "AGRMD", "AGMRDW", "AGRMDW"}
    assert set(tasks) == expected, set(tasks) ^ expected
    usual = ["GripperAt", "IsHolding", "Near"]
    for chain, task in tasks.items():
        config = translation.build_config_from_task(task, base_config=base, checked_predicates=usual)
        assert config["task_type"] == chain
        goal = config["task_objects"][0]["goal"]
        lists = config["predicates"][0]
        named = {text.split("(", 1)[0] for key, texts in lists.items() if key != "init" for text in texts}
        assert named <= set(usual), f"{chain}: predicates that were not asked for: {named - set(usual)}"
        assert (goal["rand_rot"] == 1) == ("R" in chain), f"{chain}: the target is turned exactly in tasks with a Rotate"
        if "R" in chain and "M" not in chain:
            # no other object to move to: the target is a pose in the air, a model without a collision shape
            assert goal["urdf_name"].endswith("_target") and goal["obj_name"] == "target1", goal
            assert "Above(target1,table): True" in lists["init"] and "IsReachable(target1): True" in lists["init"]

    every = ["GripperAt", "IsHolding", "Near", "ObjectAtPose", "GripperAway", "AtRest"]
    config = translation.build_config_from_task(tasks["AGRMDW"], base_config=base, checked_predicates=every)
    lists = config["predicates"][0]
    obj, target = (config["task_objects"][0][role]["obj_name"] for role in ("init", "goal"))
    pose, away, rest = f"ObjectAtPose({obj},{target}): True", f"GripperAway({obj}): True", f"AtRest({obj}): True"
    assert not any("Exists" in text for texts in lists.values() for text in texts)
    assert [pose in lists[key] for key in ("subgoal2", "subgoal3", "subgoal4", "subgoal5", "goal")] == [False, True, True, False, False], \
        "the turn is asked for from the Rotate until the object is dropped"
    assert [rest in lists[key] for key in ("subgoal4", "subgoal5", "goal")] == [False, True, True], "at rest from the Drop on"
    assert [away in lists[key] for key in ("subgoal5", "goal")] == [False, True], "away after the Withdraw"
    assert f"GripperAt({obj}): False" in lists["goal"]

    try:
        translation.build_config_from_task(tasks["AGM"], base_config=base, checked_predicates=["Hovering"])
    except ValueError as error:
        assert "unknown predicate" in str(error)
    else:
        raise AssertionError("an unknown predicate was accepted")


def test_generated_predicates_gate_the_gpu_task():
    try:
        from myGym.gpu.envs.composition_task import CompositionEnv
        from myGym.gpu.sim.bullet4 import Bullet4Backend  # noqa: F401
        from myGym.protoaction.common import load_setup
        setup = load_setup()
        setup["held_object_turns"] = "always"
        setup["simulator"]["protorewards"] = "compositionality.json"
        env = CompositionEnv(setup, "AGMDW", num_envs=48, device=DEVICE, seed=2, interface="pose")
    except ImportError as error:
        print(f"      SKIPPED: the GPU simulator is not installed ({error})")
        return

    def play():
        running = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        success, passed = torch.zeros(env.num_envs, device=env.device), torch.zeros(env.num_envs, device=env.device)
        for _ in range(env.max_episode_length):
            _obs, _rewards, dones, extras = env.step(env.scripted_actions())
            ended = dones & running
            success += extras["episode"]["success"] * ended
            passed += extras["episode"]["subgoals"] * ended
            running &= ~dones
            if not bool(running.any()):
                break
        return success, passed

    # what the predicates read, at the start of an episode (the spatula rocks for two steps after it is put down)
    env.reset()
    stay = torch.zeros(env.num_envs, env.num_pose_actions, device=env.device)
    stay[:, 6:] = torch.sign(env._grip_open - env._grip_close)       # no step of the arm, the gripper kept open
    for _ in range(5):
        env.step(stay)
    scene = env.predicate_scene()
    start = gpu.TensorPredicates({"init": ["OnTop(object,table): True", "AtRest(object): True", "Upright(object): True", "Lifted(object): False",
                                           "GripperOpen(): True", "GripperAt(object): False", "IsHolding(object): False",
                                           "Above(target,table): True", "Empty(object): True", "Far(object,target): False"]})
    wrong = {text: int(mask.sum()) for text, mask in start.failed("init", scene).items() if bool(mask.any())}
    assert not wrong, f"at the start of an episode these do not hold (worlds): {wrong}"
    raised = env.sim.object_pose("actual").clone()
    raised[:, 2] += 0.1
    env.sim.set_object_poses("actual", raised)
    assert bool(gpu.lifted(env.predicate_scene(), env.predicate_scene().bodies["object"]).all())

    env.set_chain("AGMDW")
    plain, _ = play()

    # the predicates of the generated task, as the translation writes them, with the checks that follow from Drop and Withdraw
    config = translation.build_config_from_task(generated_tasks()["AGMDW"], base_config=base_config(),
                                                checked_predicates=["GripperAt", "IsHolding", "Near", "GripperAway", "AtRest"])
    env.set_chain("AGMDW")
    env.set_predicates(config["predicates"], gpu.names_of(config))
    assert sorted(env.predicates.lists) == ["goal", "init", "subgoal1", "subgoal2", "subgoal3", "subgoal4"]
    checked, _ = play()
    assert float(plain.mean()) >= 0.6, f"the scripted controller solved {100 * float(plain.mean()):.0f} % without further predicates"
    assert float(checked.mean()) >= float(plain.mean()) - 0.15, \
        f"with the generated predicates {100 * float(checked.mean()):.0f} % are solved, {100 * float(plain.mean()):.0f} % without"

    # a predicate that cannot hold after Move stops every world there
    blocked = dict(config["predicates"][0])
    obj, target = (config["task_objects"][0][role]["obj_name"] for role in ("init", "goal"))
    blocked["subgoal3"] = blocked["subgoal3"] + [f"Far({obj},{target}): True"]
    env.set_chain("AGMDW")
    env.set_predicates(blocked, gpu.names_of(config))
    success, passed = play()
    assert float(success.sum()) == 0 and float(passed.max()) <= 2, "no world may get past the Move"
    assert float(passed.max()) == 2, "the worlds have to get as far as the Move"

    try:
        env.set_predicates({"subgoal7": ["Lifted(object): True"]})
    except ValueError as error:
        assert "no ProtoAction for: subgoal7" in str(error)
    else:
        raise AssertionError("a list for a ProtoAction the chain does not have was accepted")
    env.set_chain("AG")
    assert env.predicates is None, "the lists belong to the chain they were given for"
    print(f"      AGMDW with the scripted controller: {100 * float(plain.mean()):.0f} % solved, "
          f"{100 * float(checked.mean()):.0f} % with the generated predicates checked as well")


TESTS = [
    test_every_layer_has_the_same_predicates,
    test_left_and_right_need_the_boxes_apart,
    test_new_predicates_of_the_simulator,
    test_lists_as_written_in_a_config,
    test_simulator_and_tensors_give_the_same_verdict,
    test_generator_knows_the_predicates_and_old_domains_still_load,
    test_translation_of_rotate_and_of_the_extra_checks,
    test_generated_predicates_gate_the_gpu_task,
]


def main() -> int:
    global DEVICE
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cpu", help="torch device of the tensor predicates and of the GPU task")
    parser.add_argument("--only", default=None, help="run only the tests whose name contains this text")
    args = parser.parse_args()
    DEVICE = args.device
    failed = 0
    for test in TESTS:
        if args.only and args.only not in test.__name__:
            continue
        try:
            test()
            print(f"PASS  {test.__name__}")
        except Exception:
            failed += 1
            print(f"FAIL  {test.__name__}")
            traceback.print_exc()
    print("\nAll tests passed!" if not failed else f"\n{failed} test(s) failed.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
