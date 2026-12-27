"""
Automatic curriculum of the ProtoAction method.

All chains over the given primitives up to a maximal length are generated. A chain is kept when it
chains symbolically (the state each primitive leaves satisfies what the next one needs) and when
the scripted controller solves it in simulation. The kept chains are ordered so that each stage adds
one new primitive; the withheld test chain comes last.
"""
import itertools

from myGym.protoaction.common import PRIMITIVES, SetupError, chain_arguments, make_env, quiet, scene_seed, set_chain
from myGym.protoaction.controller import CONTROL_MODE, run_episode

START = {"at_object": False, "holding": False, "at_position": False, "at_orientation": False}

# What a primitive needs before it starts (its Init state) and what holds when it ends (its Goal state).
RULES = {
    "A": {"needs": {"at_object": False, "holding": False}, "gives": {"at_object": True}},
    "G": {"needs": {"at_object": True, "holding": False}, "gives": {"holding": True}},
    "M": {"needs": {"holding": True, "at_position": False}, "gives": {"at_position": True}},
    # Rotate brings the held object to the target pose: its orientation and, in this simulator, its position
    "R": {"needs": {"holding": True, "at_orientation": False}, "gives": {"at_position": True, "at_orientation": True}},
}


def chains_symbolically(chain):
    """True when every primitive of the chain finds its Init state satisfied by what came before."""
    state = dict(START)
    for letter in chain:
        rule = RULES[letter]
        if any(state[key] != value for key, value in rule["needs"].items()):
            return False
        state.update(rule["gives"])
    return True


def enumerate_chains(primitives, max_length):
    """All sequences of the primitives up to max_length, shortest first."""
    for length in range(1, max_length + 1):
        for letters in itertools.product(primitives, repeat=length):
            yield "".join(letters)


def order_stages(chains):
    """
    Order chains so that each stage adds exactly one primitive to those already trained.
    Chains that would add none or more than one at their turn are left out.
    """
    stages, known, remaining = [], set(), sorted(chains, key=lambda chain: (len(chain), chains.index(chain)))
    progress = True
    while remaining and progress:
        progress = False
        for chain in list(remaining):
            if len(set(chain) - known) == 1:
                stages.append(chain)
                known |= set(chain)
                remaining.remove(chain)
                progress = True
                break
    return stages


def build_curriculum(setup, log=print):
    """
    Generate, filter and order the chains. Returns a record with every candidate that chains
    symbolically, its feasibility result, and the final list of stages (test chain last).
    """
    settings = setup["curriculum"]
    primitives, test_chain = settings["primitives"], settings["test_chain"]
    for letter in primitives:
        if letter not in RULES or letter not in PRIMITIVES:
            raise SetupError(f"No chaining rule is written for the primitive {letter}.")
    symbolic = [chain for chain in enumerate_chains(primitives, settings["max_length"]) if chains_symbolically(chain)]
    generated = sum(len(primitives) ** length for length in range(1, settings["max_length"] + 1))
    log(f"Curriculum: {generated} chains generated, {len(symbolic)} chain symbolically: {', '.join(symbolic)}")
    if not chains_symbolically(test_chain):
        raise SetupError(f"The test chain {test_chain} does not chain symbolically.")

    episodes, needed = settings["feasibility_episodes"], settings["feasibility_min_success"]
    env = make_env(chain_arguments(setup, test_chain, algo="multippo", robot_action=CONTROL_MODE))
    candidates, kept = [], []
    try:
        for index, chain in enumerate(symbolic + [test_chain]):
            set_chain(env, setup, chain)
            with scene_seed(settings.get("feasibility_seed", 0) + index):   # the same scenes every time it is built
                solved = sum(run_episode(env)["success"] for _ in range(episodes))
            feasible = solved >= needed * episodes
            candidates.append({"chain": chain, "solved": solved, "episodes": episodes, "feasible": feasible,
                               "role": "test chain" if chain == test_chain else "stage"})
            log(f"Curriculum: {chain:5s} scripted controller solved {solved}/{episodes} scenes -> "
                f"{'feasible' if feasible else 'not feasible'}")
            if feasible and chain != test_chain:
                kept.append(chain)
    finally:
        with quiet():
            env.close()
    stages = order_stages(kept)
    missing = set(test_chain) - set("".join(stages))
    if missing:
        raise SetupError(f"The stages {stages} do not train the primitive(s) {', '.join(sorted(missing))} "
                         f"that the test chain {test_chain} needs.")
    if not candidates[-1]["feasible"]:
        raise SetupError(f"The test chain {test_chain} is not feasible in simulation.")
    stages.append(test_chain)
    log(f"Curriculum: stages {' -> '.join(stages)}")
    return {"generated": generated, "symbolic": symbolic, "candidates": candidates, "stages": stages}
