"""
Shared pieces of the ProtoAction experiment: the setup file, the configuration of each chain,
environments, and quiet running of the simulator.
"""
import contextlib
import copy
import os
import random
import sys

import commentjson
import numpy as np

PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(PACKAGE_DIR)
DEFAULT_SETUP = os.path.join(PROJECT_ROOT, "configs", "protoaction_experiment.json")
# myGym imports some of its modules by their name inside this folder (stable_baselines_mygym...),
# which works only with the folder on the path, as it is when a script is started from it.
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

PRIMITIVES = {"A": "approach", "G": "grasp", "M": "move", "R": "rotate"}
TASKS = ("AGM", "AGR", "AGMR")
OBJECT, TARGET = "object1", "target1"


class SetupError(Exception):
    """The setup file is missing something or holds a value that cannot be used."""


def load_setup(path=None):
    """Read the setup file and check the parts every command needs."""
    path = path or DEFAULT_SETUP
    try:
        with open(path, "r") as f:
            setup = commentjson.load(f)
    except OSError as error:
        raise SetupError(f"The setup file cannot be read: {error}") from error
    except Exception as error:
        raise SetupError(f"The setup file {path} is not valid JSON: {error}") from error
    for key in ("simulator", "scene", "goal_test"):
        if key not in setup:
            raise SetupError(f'The setup file {path} has no "{key}" part.')
    scene = setup["scene"]
    if len(scene["objects"]) != len(scene["targets"]) or not scene["objects"]:
        raise SetupError('"objects" and "targets" of the scene must be lists of the same length, one target per object.')
    actions = setup.get("evaluation", {}).get("actions", "mean")
    if actions not in ("sampled", "mean"):
        raise SetupError(f'"actions" of the evaluation must be "sampled" or "mean" (or left out), got: {actions!r}')
    distance = setup.get("gripper_at_distance")
    if distance is not None and (isinstance(distance, bool) or not isinstance(distance, (int, float)) or distance <= 0):
        raise SetupError(f'"gripper_at_distance" must be a distance in metres above 0 (or left out), got: {distance!r}')
    setup["path"] = os.path.abspath(path)
    return setup


def primitive_names(chain):
    """Names of the ProtoAction networks of a chain, in order: "AGM" -> ["approach", "grasp", "move"]."""
    try:
        return [PRIMITIVES[letter] for letter in chain]
    except KeyError as error:
        raise SetupError(f"Chain {chain} holds a primitive other than {', '.join(PRIMITIVES)}.") from error


def chain_predicates(chain):
    """
    Symbolic state after each primitive of the chain. The Rewarder uses these, together with its
    own progress measure, to switch from one network to the next. Success is not decided here but
    by the goal test of the setup.
    """
    held = [f"GripperAt({OBJECT}): True", f"IsHolding({OBJECT}): True"]
    after = {
        "A": [f"GripperAt({OBJECT}): True"],
        "G": held,
        "M": held,
        "R": held,
    }
    predicates = {"init": [f"GripperAt({OBJECT}): False", "GripperOpen(): True",
                           f"OnTop({OBJECT},table): True"]}
    for index, letter in enumerate(chain[:-1], start=1):
        predicates[f"subgoal{index}"] = after[letter]
    predicates["goal"] = after[chain[-1]]
    return [predicates]


def chain_arguments(setup, chain, algo, reward_mode="protorewards", robot_action=None, seed=0):
    """
    Arguments for myGym.train.configure_env for one chain.

    The robot, its limits, the observation, the objects and the way scenes are drawn are the same
    for every chain, so that a network trained in one chain can be loaded into another.
    """
    primitive_names(chain)
    scene = setup["scene"]
    arguments = copy.deepcopy(setup["simulator"])
    arguments.update({
        "task_type": chain,
        "task_objects": [{
            "init": {"obj_name": OBJECT, "fixed": 0, "rand_rot": 0, "urdf_name": list(scene["objects"]),
                     "sampling_area": list(scene["object_area"])},
            "goal": {"obj_name": TARGET, "fixed": 1, "rand_rot": 1, "urdf_name": list(scene["targets"]),
                     "rot_range_deg": list(scene["target_rot_range_deg"]),
                     "sampling_area": list(scene["target_area"])},
        }],
        "predicates": chain_predicates(chain),
        "algo": algo,
        "reward_mode": reward_mode,
        "handcrafted_settings": copy.deepcopy(setup.get("handcrafted")) if reward_mode == "handcrafted" else None,
        # A, AG and other chains that are no task of the experiment end the old way, inside the reward.
        "goal_test": copy.deepcopy(setup["goal_test"]) if chain in TASKS else None,
        # how near the gripper must be for GripperAt, which lets a chain go on from Approach
        # (None: the simulator's own 2 cm)
        "gripper_at_distance": setup.get("gripper_at_distance"),
        "num_networks": len(chain),
        "reward": chain,
        "algo_steps": setup["simulator"]["max_episode_steps"],
        "seed": seed,
        "top_grasp": False,
        "logdir": None,
        "pretrained_model": None,
        "record": 0,
    })
    if robot_action:
        arguments["robot_action"] = robot_action
    return arguments


class _Silent:
    """Stands in for sys.stdout while the simulator runs; it prints several lines per episode."""

    def write(self, text):
        return len(text)

    def flush(self):
        pass


@contextlib.contextmanager
def quiet(enabled=True):
    """Drop what is printed inside the block (errors still go to stderr)."""
    if not enabled:
        yield
        return
    saved = sys.stdout
    sys.stdout = _Silent()
    try:
        yield
    finally:
        sys.stdout = saved


def make_env(arguments, monitor_dir=None):
    """
    Create the environment of a chain. With monitor_dir, training episodes are logged to
    monitor.csv there (appended when the file exists, so that a resumed run keeps its log).
    The monitor allows a reset in the middle of an episode, which evaluation needs.
    """
    import gymnasium as gym
    from stable_baselines3.common.monitor import Monitor
    from myGym.envs.gym_env import GymEnv
    from myGym.train import configure_env

    if "Gym-v0" not in gym.registry:
        gym.register("Gym-v0", GymEnv)
    with quiet():
        env = configure_env(arguments, model_logdir=None, for_train=False)
    if monitor_dir is not None:
        os.makedirs(monitor_dir, exist_ok=True)
        env = Monitor(env, filename=monitor_dir, info_keywords=("d",), allow_early_resets=True,
                      override_existing=not os.path.isfile(os.path.join(monitor_dir, "monitor.csv")))
    return env


def set_chain(env, setup, chain):
    """Switch a live environment to another chain of the setup (see GymEnv.set_task_chain)."""
    env.unwrapped.set_task_chain(chain, predicates=chain_predicates(chain),
                                 goal_test=copy.deepcopy(setup["goal_test"]) if chain in TASKS else None)


@contextlib.contextmanager
def scene_seed(seed):
    """
    Draw the next scene from the given seed and leave the random generators as they were.

    Scenes are drawn with Python's and NumPy's global generators. Seeding them here makes a stored
    scene come out the same for every method and seed; putting their state back afterwards keeps
    evaluation from changing the scenes a training run sees next.
    """
    python_state, numpy_state = random.getstate(), np.random.get_state()
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def scene_of(env):
    """What defines the scene of the running episode: the object model and the two poses."""
    env = env.unwrapped
    actual, goal = env.task_objects["actual_state"], env.task_objects["goal_state"]
    return {
        "object": os.path.splitext(os.path.basename(actual.urdf_path))[0] if hasattr(actual, "urdf_path") else actual.get_name(),
        "object_pose": [round(float(v), 6) for v in list(actual.get_position()) + list(actual.get_orientation())],
        "target_pose": [round(float(v), 6) for v in list(goal.get_position()) + list(goal.get_orientation())],
    }
