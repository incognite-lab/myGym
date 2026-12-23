"""
Translation layer between rddl task definitions (generated_tasks.yaml) and myGym
training configs (the "*_predicates.json" structure used by configs/AG_predicates.json).

A task that cannot be expressed as a myGym config raises TaskTranslationError instead of
producing a config that only fails later, inside the simulator.
"""

import json
import os
import re

RDDL_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(RDDL_DIR, "rddl_config.json")
TASKS_PATH = os.path.join(RDDL_DIR, "generated_tasks.yaml")

# Maps rddl action names to the single-letter codes used in myGym task_type strings
ACTION_TO_CODE = {
    "approach": "A",
    "withdraw": "W",
    "grasp": "G",
    "drop": "D",
    "move": "M",
    "rotate": "R",
    "transform": "T",
    "follow": "F",
}

_PREDICATE_RE = re.compile(r"^(\w+)\(([^)]*)\)\s*->\s*(True|False)$")

# Generator / pipeline keys not passed to train.py
_GENERATION_ONLY_KEYS = {
    "sequence_lengths", "n_repeats", "allowed_actions", "allowed_entities", "allowed_predicates",
    "method", "sample_single_object_per_class", "action_weights", "object_weights",
    "weight_mode", "add_robots", "retry_ad_infinitum",
    "dedupe", "filter_degenerate", "feasibility_trials", "feasibility_min_success_rate",
}

# Predicates that describe the scene the episode starts from and that no protoaction changes.
# The generator asserts them as preconditions (e.g. the target of a Move must be reachable)
# but only records them from the step that needs them on, see _initial_state_with_static_facts.
STATIC_PREDICATES = frozenset({"IsReachable"})

# rddl predicates that myGym checks with a different predicate of its own in subgoals and goals.
# ObjectAt(object, target): the target of a Move is another object and two bodies cannot share
# a position, so "the object is at the target" is checked with Near (their bounding boxes
# almost touch), as in the hand-written configs. myGym's own ObjectAt needs the two centres
# within 2 cm, and a dropped object rarely stays that close: with it the oraculum failed
# pick-and-place in about four episodes of ten, against fewer than one of ten with Near.
# Init predicates keep their names: there ObjectAt is a placement instruction ("put the
# object where the target is").
SUBGOAL_PREDICATE_NAMES = {"ObjectAt": "Near"}

# Action argument names the translation understands, and the role each one plays in myGym.
_SLOT_GRIPPER, _SLOT_OBJECT, _SLOT_TARGET = "gripper", "object", "location"


class TaskTranslationError(ValueError):
    """A generated task cannot be expressed as a myGym config."""


def parse_predicate(pred_str: str) -> tuple:
    """Split a 'Name(arg, ...) -> True/False' rddl predicate string into (name, args, value)."""
    match = _PREDICATE_RE.match(pred_str.strip())
    if not match:
        raise TaskTranslationError(f"Unrecognized predicate format: {pred_str}")
    name, raw_args, value = match.groups()
    args = tuple(a.strip() for a in raw_args.split(",") if a.strip())
    return name, args, value == "True"


def _convert_predicate(pred_str: str, name_map: dict, gripper: str = None, rename: dict = None) -> str:
    """Convert a single 'Name(args) -> True/False' rddl predicate string to myGym format.

    rename maps rddl predicate names to the myGym predicate that checks them, where the two
    differ (see SUBGOAL_PREDICATE_NAMES).

    myGym predicates leave the robot's own gripper implicit, so the task's gripper is dropped
    when it is the first argument: GripperAt(gripper, apple) becomes GripperAt(apple1).
    Every other argument has to be a known object. Anything else (a gripper used as an object
    or as a place, an entity the task does not list) is an error: dropping it silently used to
    produce predicates with too few arguments, which crashed the simulator much later.
    """
    name, args, value = parse_predicate(pred_str)
    mapped_args = []
    for position, arg in enumerate(args):
        if arg in name_map:
            mapped_args.append(name_map[arg])
        elif arg == gripper and position == 0:
            continue
        elif arg == gripper:
            raise TaskTranslationError(
                f"{pred_str}: the gripper is used as an object or a place, which myGym cannot express")
        else:
            raise TaskTranslationError(f"{pred_str}: '{arg}' is not one of the task's objects")
    suffix = ": True" if value else ": False"
    name = (rename or {}).get(name, name)
    return f"{name}({','.join(mapped_args)}){suffix}"


def _convert_predicate_list(predicates: list, name_map: dict, gripper: str = None,
                            exclude: set = frozenset(), rename: dict = None) -> list:
    """Convert a list of rddl predicate strings to myGym format, dropping excluded names."""
    converted = []
    for pred in predicates:
        result = _convert_predicate(pred, name_map, gripper, rename)
        predicate_name = result.split("(", 1)[0]
        if predicate_name in exclude:
            continue
        converted.append(result)
    return converted


def _pick_init_goal_objects(task: dict, name_map: dict, gripper) -> tuple:
    """
    Pick the init (manipulated) and goal (target) objects from what the actions act on:
    the manipulated object is the one bound to the actions' "object" argument, the target is
    the one a Move-like action is given as its "location". goal_urdf/goal_obj_name are None
    when the plan has no target.

    A myGym config holds one robot, one manipulated object and at most one target, so a plan
    with a second manipulated object, a second target, a gripper used as a target or an
    unsupported kind of argument (e.g. the angle of a Rotate) is rejected here rather than
    turned into a config that describes a different task.

    Returns (init_urdf, goal_urdf, init_obj_name, goal_obj_name).
    """
    manipulated = target = None
    for number, step in enumerate(task["sequence"], start=1):
        action = str(step.get("action", "")).split("(", 1)[0] or "action"
        for slot, entity in step["action_objects"].items():
            where = f"step {number} ({action}), argument '{slot}'"
            if slot == _SLOT_GRIPPER:
                if entity != gripper:
                    raise TaskTranslationError(f"{where}: '{entity}' is not the task's gripper")
            elif slot in (_SLOT_OBJECT, _SLOT_TARGET):
                if entity == gripper:
                    raise TaskTranslationError(f"{where}: the gripper is used as an object or a place")
                if entity not in name_map:
                    raise TaskTranslationError(f"{where}: '{entity}' is not one of the task's objects")
                if slot == _SLOT_OBJECT:
                    if manipulated not in (None, entity):
                        raise TaskTranslationError(
                            f"{where}: the plan manipulates {name_map[entity]} besides "
                            f"{name_map[manipulated]}; only one manipulated object per task is supported")
                    manipulated = entity
                else:
                    if target not in (None, entity):
                        raise TaskTranslationError(
                            f"{where}: the plan uses the target {name_map[entity]} besides "
                            f"{name_map[target]}; only one target per task is supported")
                    target = entity
            else:
                raise TaskTranslationError(f"{where}: this kind of argument is not supported yet")

    if manipulated is None:
        raise TaskTranslationError("no action of the task manipulates an object")
    if target == manipulated:
        raise TaskTranslationError(f"{name_map[manipulated]} is both the manipulated object and the target")
    unused = [name for entity, name in name_map.items() if entity not in (manipulated, target)]
    if unused:
        raise TaskTranslationError(
            f"the task lists objects that no action uses ({', '.join(unused)}); "
            "one manipulated object and one target are supported")

    def urdf_of(entity):
        return task["all_objects"][entity].lower()

    if target is None:
        return urdf_of(manipulated), None, name_map[manipulated], None
    return urdf_of(manipulated), urdf_of(target), name_map[manipulated], name_map[target]


def _pad_missing_goal_object(init_urdf: str, goal_urdf, init_obj_name: str, goal_obj_name) -> tuple:
    """
    TEMPORARY WORKAROUND for a myGym bug: task_objects currently always requires both an init
    and a goal object, even for tasks that genuinely have only one (e.g. Approach). Until myGym
    supports single-object tasks, fabricate a placeholder goal object by duplicating init_urdf
    (e.g. kostka1 + kostka2). Remove this once that's fixed.
    """
    if goal_urdf is not None:
        return init_urdf, goal_urdf, init_obj_name, goal_obj_name
    return init_urdf, init_urdf, init_obj_name, f"{init_urdf}2"


def _is_gripper(obj_type: str) -> bool:
    return "gripper" in obj_type.lower()


def _task_gripper(all_objects: dict):
    """Return the task's gripper entity (None if it has none); more than one is an error."""
    grippers = [entity for entity, obj_type in all_objects.items() if _is_gripper(obj_type)]
    if len(grippers) > 1:
        raise TaskTranslationError(
            f"the task uses {len(grippers)} grippers ({', '.join(grippers)}); a myGym config has one robot")
    return grippers[0] if grippers else None


def _build_name_map(all_objects: dict) -> tuple:
    """
    Map each non-gripper entity to a numbered myGym name (kostka1, kostka2, …).

    Returns (name_map, objects); objects is [(obj_name, urdf), ...], one entry per real
    entity in order.
    """
    type_counters: dict = {}
    name_map = {}
    objects = []
    for entity, obj_type in all_objects.items():
        if _is_gripper(obj_type):
            continue
        obj_type = obj_type.lower()
        type_counters[obj_type] = type_counters.get(obj_type, 0) + 1
        obj_name = f"{obj_type}{type_counters[obj_type]}"
        name_map[entity] = obj_name
        objects.append((obj_name, obj_type))
    return name_map, objects


def _initial_state_with_static_facts(task: dict) -> list:
    """
    The task's initial state plus the static facts the generator only recorded later.

    The generator snapshots the initial state right after the first action is bound. An object
    that enters the plan later (the target of a Move) gets its precondition facts asserted
    at that step, e.g. IsReachable(gripper, target), so they are listed from that step on but
    not in "initial_state". Nothing in between makes them true: they describe the scene the
    episode starts from, and belong to the init predicates like those of the first object.
    """
    initial = list(task["initial_state"])
    known = {}
    for pred in initial:
        name, args, value = parse_predicate(pred)
        known[(name, args)] = value
    for number, step in enumerate(task["sequence"], start=1):
        for pred in step["predicates"]:
            name, args, value = parse_predicate(pred)
            if name not in STATIC_PREDICATES:
                continue
            if (name, args) not in known:
                known[(name, args)] = value
                initial.append(pred)
            elif known[(name, args)] != value:
                raise TaskTranslationError(
                    f"{name}({', '.join(args)}) changes during the plan (step {number}), "
                    "but it is treated as a fixed property of the scene")
    return initial


def _inject_on_top_predicates(init_predicates: list) -> list:
    """
    Add OnTop(obj, table) for every reachable init object (mutates init_predicates in place).

    RDDL doesn't emit OnTop; it's derived here since a reachable object is assumed to start on the table.
    """
    for pred in list(init_predicates):
        if pred.startswith("IsReachable(") and pred.endswith(": True"):
            obj = pred[len("IsReachable("):pred.index(")")]
            on_top = f"OnTop({obj},table): True"
            if on_top not in init_predicates:
                init_predicates.append(on_top)
    return init_predicates


def _build_subgoal_predicates(sequence: list, name_map: dict, gripper: str = None) -> dict:
    """
    Convert the RDDL plan's step postconditions into myGym's subgoal/goal predicates.
    """
    predicates = {}
    for i, step in enumerate(sequence, start=1):
        key = "goal" if i == len(sequence) else f"subgoal{i}"
        predicates[key] = _convert_predicate_list(step["predicates"], name_map, gripper, exclude=set(),
                                                  rename=SUBGOAL_PREDICATE_NAMES)
    return predicates


def _assemble_config(config_path: str, task_type: str, init_obj: dict, goal_obj: dict, predicates: dict) -> dict:
    """Load the base config, strip generator-only keys, and stamp in task's computed fields."""
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    for key in _GENERATION_ONLY_KEYS:
        config.pop(key, None)

    config["task_type"] = task_type
    config["task_objects"] = [{"init": init_obj, "goal": goal_obj}]
    config["predicates"] = [predicates]
    config["color_dict"] = {init_obj["obj_name"]: ["green"], "target": ["gray"]}
    config["used_objects"] = {"num_range": [0, 0], "obj_list": []}

    return config


def _check_task_record(task: dict) -> None:
    """Fail early, with a readable message, on a task record the translation cannot use."""
    for key in ("action_list", "sequence", "all_objects", "initial_state"):
        if key not in task:
            raise TaskTranslationError(
                f"the task record has no '{key}' (tasks must be generated with detail level 'detailed')")
    if not task["sequence"]:
        raise TaskTranslationError("the task has no actions")
    for number, step in enumerate(task["sequence"], start=1):
        if "predicates" not in step or "action_objects" not in step:
            raise TaskTranslationError(
                f"step {number} lists no predicates or action objects "
                "(tasks must be generated with detail level 'detailed')")
    unknown = [a for a in task["action_list"] if a.lower() not in ACTION_TO_CODE]
    if unknown:
        raise TaskTranslationError(f"unknown action(s): {', '.join(unknown)}")


def build_config_from_task(task: dict, config_path: str = CONFIG_PATH) -> dict:
    """Build a myGym training config dict from a single task dict (as yielded by iter_tasks).

    Raises TaskTranslationError if the task cannot be expressed as a myGym config.
    """
    _check_task_record(task)
    task_type = "".join(ACTION_TO_CODE[action.lower()] for action in task["action_list"])

    gripper = _task_gripper(task["all_objects"])
    name_map, _objects = _build_name_map(task["all_objects"])
    init_urdf, goal_urdf, init_obj_name, goal_obj_name = _pad_missing_goal_object(
        *_pick_init_goal_objects(task, name_map, gripper)
    )

    # OnTop is excluded here; _inject_on_top_predicates derives it.
    predicates = {"init": _inject_on_top_predicates(
        _convert_predicate_list(_initial_state_with_static_facts(task), name_map, gripper, exclude={"OnTop"})
    )}
    predicates.update(_build_subgoal_predicates(task["sequence"], name_map, gripper))

    init_obj = {"obj_name": init_obj_name, "fixed": 0, "rand_rot": 0, "urdf_name": init_urdf}
    goal_obj = {"obj_name": goal_obj_name, "fixed": 1, "rand_rot": 0, "urdf_name": goal_urdf}

    return _assemble_config(config_path, task_type, init_obj, goal_obj, predicates)
