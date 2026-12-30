"""
Episodes of the compositionality experiment as videos: for every method and stage one solved and one
unsolved episode (when there is one) of the networks the stage ended with.

    python -m myGym.gpu.compositionality_video --out <experiment folder> [--methods ...] [--stages ...] [--seed 1]
           [--format mp4 gif] [--most 300] [--fps 30] [--size 640 480] [--again]

The episodes are played in the GPU simulator, in the evaluation worlds on the stored scenes of the stage
with sampled actions: exactly the episodes of an evaluation. Every step of every world is recorded there
(joint angles, object pose, target shown, part of the chain); the first solved and the first unsolved
world are then drawn by PyBullet's renderer, with the robot and the object put to the recorded poses
picture by picture. PyBullet simulates nothing here.

Videos go to <run>/videos/, listed in <run>/videos/examples.json. Every picture carries a strip of text:
method, chain and scene, the part of the chain that is active, the step, and on the last picture how the
episode ended. A long episode keeps at most --most pictures (every second, third, ... step).
"""
import argparse
import copy
import json
import os
import time

import numpy as np
import torch

from myGym.gpu import checkpoint
from myGym.gpu.algos import MultiPolicy
from myGym.gpu.compositionality import METHODS, SINGLE, STAGES, load_experiment, make_env, rng_seed, run_folder
from myGym.gpu.envs.chain_reward import LETTERS

OPTIONS = {"format": ["mp4"], "most": 300, "fps": 30.0, "size": [640, 480], "gif_width": 480, "gif_pictures": 150, "hold": 1.5,
           "view": [50.0, -25.0, 1.15], "target": [0.16, -0.25, 0.14]}
SCENE = 42          # numbers of the scene in the observation: object pose 7, target pose 7, gripper pose 7 + 4, arm and gripper joints, ...
#: marks of the strip of text: the palette's four slots for the ProtoActions of the letter, greys for the two others
PART_COLORS = {"approach": (37, 125, 224), "grasp": (244, 114, 48), "move": (0, 184, 148), "rotate": (242, 166, 0),
               "drop": (60, 60, 60), "withdraw": (150, 150, 150)}


@torch.no_grad()
def record_episodes(env, policy, multi: bool, scene_seed: int) -> dict:
    """
    One evaluation (as compositionality.evaluate, sampled actions) with the scene numbers of every world
    kept for every step. Returns tensors on the CPU: "scene" (steps, worlds, 42), "stage" (steps, worlds),
    "length" (worlds) the steps of each episode, "success" (worlds).
    """
    device, n = env.device, env.num_envs
    torch.manual_seed(scene_seed)
    env.fixed_scenes(scene_seed)
    obs = env.reset()
    env.fixed_scenes(None)
    running = torch.ones(n, dtype=torch.bool, device=device)
    success = torch.zeros(n, dtype=torch.bool, device=device)
    length = torch.zeros(n, dtype=torch.long, device=device)
    scenes, stages = [obs["policy"][:, :SCENE].clone()], [obs["stage"].clone()]
    for step in range(1, env.max_episode_length + 1):
        action = policy.act(obs["policy"], obs["owner"] if multi else None)[0]
        obs, _, dones, extras = env.step(action)
        last = extras["final_obs"]                       # the state after the step, before a finished world is reset
        scenes.append(last["policy"][:, :SCENE].clone())
        stages.append(last["stage"].clone())
        ended = dones & running
        success |= ended & (extras["episode"]["success"] > 0)
        length = torch.where(ended, torch.full_like(length, step), length)
        running &= ~dones
        if not bool(running.any()):
            break
    return {"scene": torch.stack(scenes).cpu(), "stage": torch.stack(stages).cpu(), "length": length.cpu(), "success": success.cpu(),
            "variant": env.variant.cpu()}


class Renderer:
    """The PyBullet scene of myGym with one kind of object, drawn at given poses."""

    def __init__(self, setup: dict, kind: int, options: dict):
        from myGym.gpu.experiment_video import Camera, Layout, make_env_with_opengl
        from myGym.protoaction.common import chain_arguments, quiet
        from myGym.protoaction.scenes import draw_scene
        one = copy.deepcopy(setup)
        scene = one["scene"]
        scene["objects"], scene["targets"] = [scene["objects"][kind]], [scene["targets"][kind]]
        one["simulator"]["protorewards"] = "relative.json"
        os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))     # the PyBullet environment finds some of its files from here
        self.env, self.opengl = make_env_with_opengl(chain_arguments(one, "AGM", "multippo", seed=0))
        draw_scene(self.env, 0)
        unwrapped = self.env.unwrapped
        self.p, self.robot = unwrapped.p, unwrapped.robot
        self.actual, self.goal = unwrapped.task_objects["actual_state"].uid, unwrapped.task_objects["goal_state"].uid
        self.arm, self.gripper = list(self.robot.motor_indices), list(self.robot.gripper_indices)
        size = options["size"]
        self.camera = Camera(self.p, size, options["view"], options["target"], self.opengl)
        self.layouts = {"mp4": Layout(size, size[0]), "gif": Layout(size, options["gif_width"])}
        self._quiet = quiet

    def picture(self, numbers: np.ndarray) -> np.ndarray:
        """The scene with the 42 numbers of an observation: object pose, target pose, ..., joint angles from index 25."""
        p, uid = self.p, self.robot.robot_uid
        joints = numbers[25:25 + len(self.arm) + len(self.gripper)]
        for index, angle in zip(self.arm + self.gripper, joints):
            p.resetJointState(uid, index, float(angle))
        p.resetBasePositionAndOrientation(self.actual, numbers[0:3].tolist(), numbers[3:7].tolist())
        p.resetBasePositionAndOrientation(self.goal, numbers[7:10].tolist(), numbers[10:14].tolist())
        return self.camera.picture()

    def close(self) -> None:
        with self._quiet():
            self.env.close()


def frame(layout, shot: dict, title: str) -> np.ndarray:
    """A picture with the strip of text above it (as experiment_video.Layout.frame, with the parts of these chains)."""
    from PIL import Image, ImageDraw
    from myGym.gpu.experiment_video import QUIET, SURFACE, TEXT
    picture = Image.fromarray(shot["picture"])
    if picture.size != layout.size:
        picture = picture.resize(layout.size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (layout.size[0], layout.strip + layout.size[1]), SURFACE)
    canvas.paste(picture, (0, layout.strip))
    draw = ImageDraw.Draw(canvas)
    line, pad = layout.font.size, layout.pad
    draw.text((pad, pad), title, font=layout.font, fill=TEXT)
    row = 2 * pad + line
    draw.rectangle([pad, row + 2, pad + line - 4, row + line - 2], fill=PART_COLORS.get(shot["part"], QUIET))
    draw.text((pad + line + 2, row), shot["label"], font=layout.font, fill=TEXT)
    note = shot.get("outcome") or f"step {shot['step']}"
    draw.text((layout.size[0] - pad - draw.textlength(note, font=layout.font), row), note, font=layout.font,
              fill=TEXT if shot.get("outcome") else QUIET)
    return np.asarray(canvas)


def write_episode(renderer: Renderer, recorded: dict, world: int, chain: str, title: str, path: str, options: dict) -> dict:
    """One recorded episode as video files <path>.<format>."""
    from myGym.gpu.experiment_video import write_gif, write_mp4
    length, solved = int(recorded["length"][world]), bool(recorded["success"][world])
    skip = max(1, -(-length // options["most"]))
    steps = list(range(0, length, skip)) + [length]
    shots = []
    for step in steps:
        stage = min(int(recorded["stage"][step, world]), len(chain) - 1)
        name = LETTERS[chain[stage]]
        again = " (second)" if chain[:stage].count(chain[stage]) else ""
        shots.append({"picture": renderer.picture(recorded["scene"][step, world].numpy()), "part": name,
                      "label": f"{stage + 1}/{len(chain)} {name}{again}", "step": step})
    shots[-1]["outcome"] = f"solved in {length} steps" if solved else f"not solved in {length} steps"
    files = {}
    hold = round(options["hold"] * options["fps"])
    for kind in options["format"]:
        layout = renderer.layouts[kind]
        frames = [frame(layout, shot, title) for shot in shots]
        frames += [frames[-1]] * hold
        if kind == "mp4":
            write_mp4(f"{path}.mp4", frames, options["fps"], layout.frame_size)
        else:
            write_gif(f"{path}.gif", frames, options["fps"], options["gif_pictures"])
        files[kind] = os.path.basename(path) + "." + kind
    return files


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--methods", nargs="+", default=None, choices=list(METHODS))
    parser.add_argument("--stages", nargs="+", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--format", nargs="+", default=OPTIONS["format"], choices=["gif", "mp4"])
    parser.add_argument("--most", type=int, default=OPTIONS["most"], help="most pictures of one episode")
    parser.add_argument("--fps", type=float, default=OPTIONS["fps"])
    parser.add_argument("--size", type=int, nargs=2, default=OPTIONS["size"])
    parser.add_argument("--again", action="store_true", help="make again the videos that exist")
    args = parser.parse_args(argv)
    out = os.path.abspath(args.out)
    setup = load_experiment(out)
    gpu = setup["gpu"]
    options = dict(OPTIONS, format=args.format, most=args.most, fps=args.fps, size=list(args.size))
    seed = args.seed if args.seed is not None else gpu["seeds"][0]
    renderers = {}
    started = time.time()
    try:
        for method in (args.methods or gpu["methods"]):
            folder = run_folder(out, method, seed)
            path = os.path.join(folder, "state.json")
            if not os.path.exists(path):
                continue
            with open(path) as file:
                state = json.load(file)
            multi = METHODS[method]["kind"] != "single"
            videos = os.path.join(folder, "videos")
            os.makedirs(videos, exist_ok=True)
            listing_path = os.path.join(videos, "examples.json")
            listing = {}
            if os.path.exists(listing_path) and not args.again:
                with open(listing_path) as file:
                    listing = json.load(file)
            env = None
            for index, entry in enumerate(state["stages"]):
                chain = entry["chain"]
                if (args.stages and chain not in args.stages) or chain in listing:
                    continue
                if env is None:
                    env = make_env(setup, method, chain, gpu["evaluation_worlds"], args.device, rng_seed(seed, method) + 1)
                env.set_chain(chain)
                names = list(env.network_names) if multi else [SINGLE]
                networks = [checkpoint.load_network(os.path.join(folder, entry["networks_folder"], f"{name}.pt"), env.device)[0] for name in names]
                recorded = record_episodes(env, MultiPolicy(networks).to(env.device), multi, gpu["scene_seed"] + 1000 * STAGES.index(chain))
                solved = recorded["success"]
                examples = {"chain": chain, "stage": index + 1, "episodes": int(solved.numel()), "solved_episodes": int(solved.sum()),
                            "networks": entry["networks_folder"], "actions": "sampled"}
                for wanted, kind in ((True, "solved"), (False, "not_solved")):
                    worlds = (solved == wanted).nonzero(as_tuple=True)[0]
                    if worlds.numel() == 0:
                        examples[kind] = None
                        continue
                    world = int(worlds[0])
                    variant = int(recorded["variant"][world])
                    if variant not in renderers:
                        # one PyBullet scene at a time: with a second one alive, the first draws the objects of the second
                        for renderer in renderers.values():
                            renderer.close()
                        renderers.clear()
                        renderers[variant] = Renderer(setup, variant, options)
                    title = f"{METHODS[method]['label']} · {chain} · seed {seed} · scene {world}"
                    name = f"stage{index + 1}_{chain}_{kind}_scene{world:04d}"
                    files = write_episode(renderers[variant], recorded, world, chain, title, os.path.join(videos, name), options)
                    examples[kind] = {"scene": world, "steps": int(recorded["length"][world]), "object": setup["scene"]["objects"][variant], "files": files}
                listing[chain] = examples
                with open(listing_path, "w") as file:
                    json.dump(listing, file, indent=1)
                describe = lambda e: "none" if e is None else f"scene {e['scene']} ({e['steps']} steps)"
                print(f"{time.strftime('%H:%M:%S')} {method} {chain}: {examples['solved_episodes']} of {examples['episodes']} solved; "
                      f"videos: solved {describe(examples['solved'])}, not solved {describe(examples['not_solved'])}", flush=True)
            del env
    finally:
        for renderer in renderers.values():
            renderer.close()
    print(f"Done in {(time.time() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
