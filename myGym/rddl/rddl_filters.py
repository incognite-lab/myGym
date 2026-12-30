"""
Filters for generated task lists (the records of generated_tasks.yaml): find sequences that
go in circles and tasks that repeat one already in the list.

The generator samples each sequence independently and only requires every step to be
legal, so with a small action set a large share of its output is e.g. approach-withdraw
repeated, or the same pick with the same objects sampled again. Such tasks cost a
feasibility check and a training run each and teach nothing new.
"""

from myGym.rddl.rddl_to_mygym import STATIC_PREDICATES, parse_predicate

DEDUPE_LEVELS = ("task", "chain", "none")


def state_facts(predicates: list) -> frozenset:
    """The changeable facts that hold in a state: every true, non-static predicate.

    Static predicates (see STATIC_PREDICATES) are left out because the generator starts
    listing them only when an object enters the plan, although they hold all along; false
    facts are left out so that "not yet mentioned" and "false" compare equal.
    """
    facts = set()
    for pred in predicates:
        name, args, value = parse_predicate(pred)
        if value and name not in STATIC_PREDICATES:
            facts.add((name, args))
    return frozenset(facts)


def task_states(task: dict) -> list:
    """[state before the first action, state after action 1, ..., state after the last action]."""
    return [state_facts(task["initial_state"])] + [state_facts(step["predicates"]) for step in task["sequence"]]


def find_degeneracy(task: dict):
    """Return why the task's sequence is degenerate, or None if it is fine.

    A sequence is degenerate when
      - a step changes nothing (the same Move to the same target twice), or
      - it comes back to a state it has already been in and then carries on (approach,
        withdraw, approach, ...): cutting the loop out leaves a shorter task with the same
        remaining steps, so the long one adds nothing.
    A sequence may still end where it has been before if its last action is one it has not
    used yet. Approach-withdraw or approach-grasp-drop undo their own work, but they are the
    shortest tasks in which Withdraw and Drop can be practised at all; ending with an action
    the sequence already contains (..., drop, grasp) is just a loop at the end.
    """
    states = task_states(task)
    actions = task["action_list"]
    last = len(actions)
    for k in range(1, last + 1):
        if states[k] == states[k - 1]:
            return f"step {k} ({actions[k - 1]}) changes nothing"
        if k == last and actions[k - 1] not in actions[:k - 1]:
            break
        for i in range(k - 1):
            if states[k] == states[i]:
                loop = "-".join(actions[i:k])
                if k == last:
                    return f"steps {i + 1}-{k} ({loop}) only lead back to an earlier state, without a new action"
                return f"steps {i + 1}-{k} ({loop}) lead back to an earlier state and the sequence goes on"
    return None


def task_signature(task: dict, level: str = "task") -> tuple:
    """A key that is equal for tasks that are the same task.

    level "task":  same actions acting on objects of the same classes in the same pattern
                   (entity ids differ between samples and are ignored);
    level "chain": same action sequence, whatever the objects.
    """
    actions = tuple(task["action_list"])
    if level == "chain":
        return actions
    if level != "task":
        raise ValueError(f"unknown dedupe level '{level}', expected one of {DEDUPE_LEVELS}")

    labels, counters = {}, {}

    def label(entity):
        if entity not in labels:
            obj_type = task["all_objects"].get(entity, "?")
            counters[obj_type] = counters.get(obj_type, 0) + 1
            labels[entity] = f"{obj_type}#{counters[obj_type]}"
        return labels[entity]

    bindings = tuple(
        tuple((slot, label(entity)) for slot, entity in sorted(step["action_objects"].items()))
        for step in task["sequence"]
    )
    return actions, bindings


def filter_tasks(tasks_by_length: dict, dedupe: str = "task", drop_degenerate: bool = True,
                 validate=None) -> tuple:
    """Split generated tasks into those worth checking and training, and the rest.

    tasks_by_length: {length: [task, ...]} as stored under "tasks" in the generated YAML.
    dedupe: "task" | "chain" | "none", see task_signature.
    drop_degenerate: drop sequences for which find_degeneracy gives a reason.
    validate: optional callable(task) that raises ValueError for a task that cannot be used
              (e.g. the translation to a myGym config).

    Returns (kept, dropped): kept has the same shape as tasks_by_length (first occurrence of
    each task wins), dropped is a list of (length, index, kind, reason) with kind one of
    "invalid", "degenerate", "duplicate".
    """
    if dedupe not in DEDUPE_LEVELS:
        raise ValueError(f"unknown dedupe level '{dedupe}', expected one of {DEDUPE_LEVELS}")

    kept, dropped, seen = {}, [], set()
    for length, task_list in tasks_by_length.items():
        kept[length] = []
        for idx, task in enumerate(task_list):
            if validate is not None:
                try:
                    validate(task)
                except ValueError as error:
                    dropped.append((length, idx, "invalid", str(error)))
                    continue
            reason = find_degeneracy(task) if drop_degenerate else None
            if reason:
                dropped.append((length, idx, "degenerate", reason))
                continue
            if dedupe != "none":
                signature = task_signature(task, dedupe)
                if signature in seen:
                    dropped.append((length, idx, "duplicate", "same task as an earlier one"))
                    continue
                seen.add(signature)
            kept[length].append(task)
    return kept, dropped
