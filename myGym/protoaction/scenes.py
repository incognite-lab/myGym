"""
Stored test scenes: one list per chain, the same for every method and seed.

A scene is the object model, where the object starts and the pose of the target. It is stored as
the seed it is drawn from, together with what came out, so that every later use can be checked
against the stored poses.
"""
import json
import os

import numpy as np

from myGym.protoaction.common import chain_arguments, make_env, quiet, scene_of, scene_seed

POSITION_TOLERANCE = 0.002     # metres: how much a redrawn scene may differ from the stored one
QUATERNION_TOLERANCE = 0.02


class SceneError(Exception):
    """A stored scene list is missing, or a scene did not come out as it was stored."""


def scene_file(folder, chain):
    return os.path.join(folder, f"scenes_{chain}.json")


def draw_scene(env, seed):
    """Reset the environment to the scene of this seed. Returns (observation, info)."""
    with scene_seed(seed), quiet():
        return env.reset()


def build_scene_list(setup, chain, count, first_seed, folder, env=None):
    """Draw `count` scenes of a chain and store them. Returns the stored record."""
    own_env = env is None
    if own_env:
        env = make_env(chain_arguments(setup, chain, algo="multippo"))
    try:
        scenes = []
        for index in range(count):
            draw_scene(env, first_seed + index)
            scenes.append(dict(seed=first_seed + index, **scene_of(env)))
    finally:
        if own_env:
            with quiet():
                env.close()
    record = {"chain": chain, "setup": setup.get("name"), "scenes": scenes}
    os.makedirs(folder, exist_ok=True)
    with open(scene_file(folder, chain), "w") as f:
        json.dump(record, f, indent=1)
    return record


def load_scene_list(folder, chain, count=None):
    """The stored scenes of a chain; the first `count` of them when given."""
    path = scene_file(folder, chain)
    try:
        with open(path, "r") as f:
            scenes = json.load(f)["scenes"]
    except OSError as error:
        raise SceneError(f"No stored scenes for {chain} at {path}. Create them first.") from error
    if count is not None:
        if count > len(scenes):
            raise SceneError(f"{count} scenes of {chain} are asked for, {len(scenes)} are stored at {path}.")
        scenes = scenes[:count]
    return scenes


def check_scene(env, stored):
    """Raise SceneError when the running episode is not the stored scene."""
    actual = scene_of(env)
    if actual["object"] != stored["object"]:
        raise SceneError(f"Scene {stored['seed']}: the object is {actual['object']}, stored is {stored['object']}.")
    for key in ("object_pose", "target_pose"):
        now, then = np.array(actual[key]), np.array(stored[key])
        position = np.linalg.norm(now[:3] - then[:3])
        # a quaternion and its negative are the same orientation
        orientation = min(np.linalg.norm(now[3:] - then[3:]), np.linalg.norm(now[3:] + then[3:]))
        if position > POSITION_TOLERANCE or orientation > QUATERNION_TOLERANCE:
            raise SceneError(f"Scene {stored['seed']}: {key} came out as {actual[key]}, stored is {stored[key]}.")
