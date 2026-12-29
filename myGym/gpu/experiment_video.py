"""
Episodes of the GPU experiment's networks as videos (GIF, MP4), rendered in PyBullet on the stored scenes.

Chosen scenes of one run:

    python -m myGym.gpu.experiment_video --out <GPU experiment folder> --scenes <folder with scenes_AGM.json ...>
           --method protoaction_multippo --task AGMR --seed 1
           [--networks final] [--episodes 3] [--first 0] [--actions sampled] [--ik same]

One solved and one unsolved episode of every evaluated run and task (what the evaluation of
myGym/gpu/experiment_pybullet.py stores by itself; this fills in what is missing):

    python -m myGym.gpu.experiment_video --out <folder> --scenes <folder> --examples
           [--methods ...] [--tasks ...] [--seeds ...] [--jobs 3] [--again]

For both: [--format gif mp4] [--every 1] [--most 240] [--fps 30] [--size 640 480] [--gif-width 480]
          [--renderer opengl] [--view 50 -25 1.15]

The GPU simulator draws no pictures, so the networks act in PyBullet here, as in the evaluation of
experiment_pybullet.py: the same scenes, policies and episode code. --task is the chain shown; for a
single-task method it also names the run. --networks is the folder of the run the networks are read from:
"final", or a stage of the curriculum such as "stage_4_AGR" (the library when that stage ended).

The examples are the first solved and the first unsolved of the stored scenes in the run's PyBullet
evaluation with sampled actions (<run>/pybullet_<chain>.json), played again with a camera. When an episode
ends the other way this time, the next scene of that kind is tried. <run>/videos/examples_<chain>.json
lists what was stored; a run without an unsolved (or solved) episode has none of that kind.

Videos go to <run>/videos/. Every picture carries a strip of text: what is shown, the ProtoAction the chain
is at, the step, and on the last picture how the episode ended. MP4 is H.264 when the package imageio-ffmpeg
is installed, MPEG-4 from OpenCV otherwise. A GIF has at most --gif-pictures pictures: a longer episode
keeps every second (third, ...) one and plays as long.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

from myGym.gpu import checkpoint
from myGym.gpu.experiment import METHODS, SINGLE, TASKS, jobs_of, load_experiment, run_folder
from myGym.gpu.experiment_pybullet import JointPolicy, PosePolicy, apply_setup_rules

TEXT, QUIET, SURFACE = (25, 25, 25), (102, 102, 102), (255, 255, 255)
STAGE_COLORS = {"approach": (37, 125, 224), "grasp": (244, 114, 48), "move": (0, 184, 148), "rotate": (242, 166, 0)}
RESERVED = [TEXT, QUIET, SURFACE] + list(STAGE_COLORS.values())     # colours of the text strip, kept exact in a GIF
FONTS = ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "DejaVuSans.ttf")
ONE_NETWORK = "one network"
OPTIONS = {"format": ["gif", "mp4"], "every": 1, "most": 240, "fps": 30.0, "size": [640, 480], "gif_width": 480,
           "gif_pictures": 150, "hold": 1.5, "renderer": "opengl", "view": [50.0, -25.0, 1.15], "target": None}
TRIES = 5


def load_font(size: int):
    from PIL import ImageFont
    for name in FONTS:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def make_env_with_opengl(arguments):
    """
    The environment with PyBullet's off-screen OpenGL renderer (on the graphics card, many times faster than
    the software renderer). The renderer draws only what is loaded after it, so it is attached between the
    connection to the simulator and the loading of the scene. Returns (env, whether the renderer is there).
    """
    import pkgutil
    from myGym.envs.base_env import BaseEnv
    from myGym.protoaction.common import make_env
    plugin, attached = pkgutil.get_loader("eglRenderer"), []
    connect = BaseEnv._connect_to_physics_server

    def connect_and_attach(self):
        connect(self)
        attached.append(plugin is not None and self.p.loadPlugin(plugin.get_filename(), "_eglRendererPlugin") >= 0)

    BaseEnv._connect_to_physics_server = connect_and_attach
    try:
        env = make_env(arguments)
    finally:
        BaseEnv._connect_to_physics_server = connect
    return env, bool(attached) and all(attached)


class Camera:
    """A fixed camera on the scene, drawn by PyBullet's software renderer (works without a display) or by OpenGL."""

    def __init__(self, client, size, view, target, opengl: bool = False):
        self.p, (self.width, self.height) = client, size
        self.renderer = client.ER_BULLET_HARDWARE_OPENGL if opengl else client.ER_TINY_RENDERER
        yaw, pitch, distance = view
        self.view = client.computeViewMatrixFromYawPitchRoll(cameraTargetPosition=list(target), distance=distance, yaw=yaw,
                                                             pitch=pitch, roll=0.0, upAxisIndex=2)
        self.projection = client.computeProjectionMatrixFOV(fov=45.0, aspect=self.width / self.height, nearVal=0.05, farVal=8.0)

    def picture(self) -> np.ndarray:
        image = self.p.getCameraImage(self.width, self.height, viewMatrix=self.view, projectionMatrix=self.projection,
                                      renderer=self.renderer, shadow=1, lightDirection=[0.6, -0.8, 1.6],
                                      flags=self.p.ER_NO_SEGMENTATION_MASK)[2]
        return np.reshape(np.asarray(image, dtype=np.uint8), (self.height, self.width, 4))[:, :, :3].copy()


class Layout:
    """Pictures of one width with the strip of text above them. Width and height of a frame are even."""

    def __init__(self, picture_size, width: int):
        width -= width % 2
        height = round(picture_size[1] * width / picture_size[0])
        self.size = (width, height - height % 2)
        self.font = load_font(max(13, width // 36))
        self.pad = max(5, width // 100)
        strip = 2 * self.font.size + 3 * self.pad
        self.strip = strip + strip % 2

    @property
    def frame_size(self):
        return self.size[0], self.strip + self.size[1]

    def frames(self, shots: list, title: str, hold: int):
        """The frames of an episode one by one; the last one `hold` more times."""
        for shot in shots:
            frame = self.frame(shot, title)
            yield frame
        for _ in range(hold):
            yield frame

    def frame(self, shot: dict, title: str) -> np.ndarray:
        from PIL import Image, ImageDraw
        picture = Image.fromarray(shot["picture"])
        if picture.size != self.size:
            picture = picture.resize(self.size, Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (self.size[0], self.strip + self.size[1]), SURFACE)
        canvas.paste(picture, (0, self.strip))
        draw = ImageDraw.Draw(canvas)
        line, pad = self.font.size, self.pad
        draw.text((pad, pad), title, font=self.font, fill=TEXT)
        row = 2 * pad + line
        draw.rectangle([pad, row + 2, pad + line - 4, row + line - 2], fill=STAGE_COLORS.get(shot["stage"], QUIET))
        draw.text((pad + line + 2, row), shot["stage"], font=self.font, fill=TEXT)
        note = shot.get("outcome") or f"step {shot['step']}"
        draw.text((self.size[0] - pad - draw.textlength(note, font=self.font), row), note, font=self.font,
                  fill=TEXT if shot.get("outcome") else QUIET)
        return np.asarray(canvas)


def write_gif(path: str, frames: list, fps: float, most: int) -> None:
    """One palette for the whole GIF: the colours of a sample of its pictures and those of the text strip."""
    from PIL import Image
    skip = max(1, -(-len(frames) // most))
    chosen = frames[::skip] + ([frames[-1]] if (len(frames) - 1) % skip else [])
    pictures = [Image.fromarray(frame) for frame in chosen]
    sample = pictures[::max(1, len(pictures) // 8)][:8]
    sheet = Image.new("RGB", (pictures[0].width, pictures[0].height * len(sample)))
    for index, picture in enumerate(sample):
        sheet.paste(picture, (0, index * picture.height))
    free = 256 - len(RESERVED)
    colours = sheet.quantize(colors=free, method=Image.Quantize.MEDIANCUT).getpalette()[:3 * free]
    palette = Image.new("P", (1, 1))
    palette.putpalette(colours + [0] * (3 * free - len(colours)) + [value for colour in RESERVED for value in colour])
    pictures = [picture.quantize(palette=palette, dither=Image.Dither.NONE) for picture in pictures]
    pictures[0].save(path, save_all=True, append_images=pictures[1:], duration=round(1000.0 * skip / fps), loop=0, optimize=False)


def write_mp4(path: str, frames, fps: float, size) -> str:
    """Writes the frames (any iterable, size = width and height) and returns the name of the codec used."""
    try:
        import imageio.v2 as imageio
        import imageio_ffmpeg  # noqa: F401  (the encoder imageio uses for H.264)
        with imageio.get_writer(path, fps=fps, codec="libx264", quality=8, pixelformat="yuv420p", macro_block_size=2) as writer:
            for frame in frames:
                writer.append_data(frame)
        return "H.264"
    except ImportError:
        import cv2
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, tuple(size))
        if not writer.isOpened():
            raise RuntimeError("No MP4 encoder: install the package imageio-ffmpeg")
        for frame in frames:
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        writer.release()
        return "MPEG-4"


class Studio:
    """The PyBullet environment of one run and chain with a camera on it, and the writing of its episodes as videos."""

    def __init__(self, out: str, scenes_dir: str, job, chain: str, options: dict = None):
        from myGym.protoaction.common import chain_arguments, make_env
        from myGym.protoaction.rotate_pose import PoseSteps
        from myGym.protoaction.scenes import load_scene_list
        self.options = dict(OPTIONS, **(options or {}))
        self.out, self.job, self.chain = out, job, chain
        self.folder = os.path.join(run_folder(out, *job), "videos")
        self.label = METHODS[job[0]]["label"]
        self.scenes = load_scene_list(scenes_dir, chain)
        target = self.options["target"]
        if target is None:      # between the objects' places and their goals, over all stored scenes: one view per chain
            places = np.array([scene[key][:3] for scene in self.scenes for key in ("object_pose", "target_pose")])
            target = places.mean(axis=0) + np.array([0.0, 0.0, 0.12])
        torch.set_num_threads(1)
        os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))    # the PyBullet environment finds some of its files from here
        setup = load_experiment(out)
        arguments = chain_arguments(setup, chain, "multippo", seed=job[2])
        self.opengl = False
        if self.options["renderer"] == "opengl":
            self.env, self.opengl = make_env_with_opengl(arguments)
        else:
            self.env = make_env(arguments)
        apply_setup_rules(self.env, setup)
        size = self.options["size"]
        self.camera = Camera(self.env.unwrapped.p, size, self.options["view"], target, self.opengl)
        self.layouts = {"mp4": Layout(size, size[0]), "gif": Layout(size, self.options["gif_width"])}
        self.pose_steps = PoseSteps(self.env, errors=True)

    def policies(self, networks_folder: str = "final", ik: str = "same") -> dict:
        """The run's networks as policies for the episode code of myGym/protoaction/evaluate.py."""
        from myGym.gpu.envs.chain_reward import LETTERS
        from myGym.protoaction.models import PPO_NETWORK
        folder = os.path.join(run_folder(self.out, *self.job), networks_folder)
        multi = METHODS[self.job[0]]["kind"] != "single"
        policies = {}
        for name in ([LETTERS[letter] for letter in self.chain] if multi else [SINGLE]):
            path = os.path.join(folder, f"{name}.pt")
            if not os.path.exists(path):
                raise FileNotFoundError(f"No network {name} in {folder}")
            network = checkpoint.load_network(path)[0]
            pose = network.num_actions == self.pose_steps.numbers
            policy = (PosePolicy(network, self.pose_steps, ik == "same") if pose
                      else JointPolicy(network, self.env.action_space.low, self.env.action_space.high))
            policies[PPO_NETWORK if name == SINGLE else name] = policy
        return policies

    def record(self, policies: dict, scene: dict, actions: str):
        """
        One episode on a stored scene. Returns (its record, the shots: picture, ProtoAction the chain is at, step).
        An episode with more than `most` pictures keeps every second one and goes on with half as many per step,
        so that a long episode costs a bounded time and memory.
        """
        from myGym.protoaction.common import primitive_names
        from myGym.protoaction.evaluate import run_episode
        from myGym.protoaction.models import PPO_NETWORK
        env, unwrapped, camera, most = self.env, self.env.unwrapped, self.camera, self.options["most"]
        names = None if PPO_NETWORK in policies else primitive_names(self.chain)
        shots, count, interval = [], [0], [self.options["every"]]
        step_of_env = env.step

        def shoot():
            stage = ONE_NETWORK if names is None else names[min(unwrapped.reward.current_network, len(names) - 1)]
            shots.append({"picture": camera.picture(), "stage": stage, "step": count[0]})

        def step(action):
            if count[0] == 0:
                shoot()
            result = step_of_env(action)
            count[0] += 1
            if result[2] or result[3]:
                shoot()
            elif count[0] % interval[0] == 0:
                shoot()
                if len(shots) > most:
                    del shots[1::2]
                    interval[0] *= 2
            return result

        env.step = step
        try:
            record = run_episode(policies, self.chain, env, scene, actions)
        finally:
            del env.step
        shots[-1]["outcome"] = f"solved in {record['steps']} steps" if record["success"] else f"not solved in {record['steps']} steps"
        return record, shots

    def write(self, name: str, shots: list, index: int) -> dict:
        """The episode as <run>/videos/<name>.gif and .mp4. Returns {format: file name}."""
        os.makedirs(self.folder, exist_ok=True)
        options, files = self.options, {}
        title = f"{self.label} · {self.chain} · seed {self.job[2]} · scene {index}"
        hold = round(options["hold"] * options["fps"])
        for kind in options["format"]:
            path, layout = os.path.join(self.folder, f"{name}.{kind}"), self.layouts[kind]
            frames = layout.frames(shots, title, hold)
            if kind == "mp4":
                write_mp4(path, frames, options["fps"], layout.frame_size)
            else:
                write_gif(path, list(frames), options["fps"], options["gif_pictures"])
            files[kind] = os.path.basename(path)
        return files

    def close(self) -> None:
        from myGym.protoaction.common import quiet
        with quiet():
            self.env.close()


def examples_file(out: str, job, chain: str) -> str:
    return os.path.join(run_folder(out, *job), "videos", f"examples_{chain}.json")


def record_examples(out: str, scenes_dir: str, job, chain: str, options: dict = None) -> dict:
    """
    One solved and one unsolved episode of a run's final networks on a chain, as videos: the first of each
    kind among the stored scenes in the run's PyBullet evaluation with sampled actions, played again.
    Returns what <run>/videos/examples_<chain>.json holds.
    """
    folder = run_folder(out, *job)
    with open(os.path.join(folder, f"pybullet_{chain}.json")) as file:
        stored = json.load(file)
    evaluations = stored["evaluations"]
    evaluation = next((e for e in evaluations if e["actions"] == "sampled" and e["ik"] != "pybullet"), evaluations[0])
    outcomes = [bool(record["success"]) for record in evaluation["episodes_records"]]
    studio = Studio(out, scenes_dir, job, chain, options)
    examples = {"method": job[0], "task": job[1], "seed": job[2], "chain": chain, "networks": "final",
                "actions": evaluation["actions"], "ik": evaluation["ik"], "episodes": len(outcomes), "solved_episodes": sum(outcomes),
                "renderer": "opengl" if studio.opengl else "tiny"}
    try:
        if [record["seed"] for record in evaluation["episodes_records"]] != [scene["seed"] for scene in studio.scenes[:len(outcomes)]]:
            raise ValueError(f"The stored scenes are not the scenes of {folder}/pybullet_{chain}.json")
        previous = examples_file(out, job, chain)
        if os.path.exists(previous):        # videos of an earlier evaluation of this run
            with open(previous) as file:
                old = json.load(file)
            for kind in ("solved", "not_solved"):
                for name in ((old.get(kind) or {}).get("files") or {}).values():
                    if os.path.exists(os.path.join(studio.folder, name)):
                        os.remove(os.path.join(studio.folder, name))
        policies = studio.policies("final", "pybullet" if evaluation["ik"] == "pybullet" else "same")
        for wanted, kind in ((True, "solved"), (False, "not_solved")):
            examples[kind] = None
            candidates = [index for index, outcome in enumerate(outcomes) if outcome == wanted][:TRIES]
            for index in candidates:
                record, shots = studio.record(policies, studio.scenes[index], evaluation["actions"])
                if record["success"] == wanted:
                    name = f"example_{chain}_{kind}_scene{index:03d}"
                    examples[kind] = {"scene": index, "steps": record["steps"], "files": studio.write(name, shots, index)}
                    break
            if candidates and examples[kind] is None:
                examples[kind + "_note"] = f"the first {len(candidates)} such episodes of the evaluation ended the other way when played again"
    finally:
        studio.close()
    os.makedirs(studio.folder, exist_ok=True)
    with open(examples_file(out, job, chain), "w") as file:
        json.dump(examples, file, indent=1)
    return examples


def describe(examples: dict) -> str:
    parts = []
    for kind, text in (("solved", "solved"), ("not_solved", "not solved")):
        example = examples.get(kind)
        if example:
            parts.append(f"{text}: scene {example['scene']} ({example['steps']} steps)")
        elif kind + "_note" in examples:
            parts.append(f"{text}: {examples[kind + '_note']}")
        else:
            parts.append(f"{text}: none in {examples['episodes']} episodes")
    return ", ".join(parts)


def _examples(arguments):
    sys.stdout = open(os.devnull, "w")      # the simulator prints several lines per episode
    out, scenes_dir, job, chain, options = arguments
    started = time.time()
    return job, chain, describe(record_examples(out, scenes_dir, job, chain, options)), time.time() - started


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="folder of the GPU experiment")
    parser.add_argument("--scenes", required=True, help="folder with the stored scenes of the PyBullet experiment")
    one = parser.add_argument_group("chosen scenes of one run")
    one.add_argument("--method", choices=list(METHODS))
    one.add_argument("--task", choices=list(TASKS), help="the chain shown")
    one.add_argument("--seed", type=int)
    one.add_argument("--networks", default="final", help='folder of the run with the networks: "final" or a stage folder')
    one.add_argument("--episodes", type=int, default=3)
    one.add_argument("--first", type=int, default=0, help="index of the first stored scene shown")
    one.add_argument("--actions", default="sampled", choices=["sampled", "mean"])
    one.add_argument("--ik", default="same", choices=["same", "pybullet"])
    every = parser.add_argument_group("one solved and one unsolved episode of every evaluated run")
    every.add_argument("--examples", action="store_true")
    every.add_argument("--methods", nargs="+", default=None, choices=list(METHODS))
    every.add_argument("--tasks", nargs="+", default=None, choices=list(TASKS))
    every.add_argument("--seeds", type=int, nargs="+", default=None)
    every.add_argument("--jobs", type=int, default=3, help="PyBullet processes at once")
    every.add_argument("--again", action="store_true", help="record again what has its examples")
    video = parser.add_argument_group("the videos")
    video.add_argument("--format", nargs="+", default=OPTIONS["format"], choices=["gif", "mp4"])
    video.add_argument("--every", type=int, default=OPTIONS["every"], help="a picture every this many simulator steps")
    video.add_argument("--most", type=int, default=OPTIONS["most"], help="most pictures of one episode; a longer episode keeps every second (fourth, ...) one")
    video.add_argument("--renderer", default=OPTIONS["renderer"], choices=["opengl", "tiny"],
                       help="opengl: off-screen on the graphics card (the software renderer when that is missing); tiny: PyBullet's software renderer, many times slower")
    video.add_argument("--fps", type=float, default=OPTIONS["fps"], help="pictures per second when played")
    video.add_argument("--size", type=int, nargs=2, default=OPTIONS["size"], metavar=("WIDTH", "HEIGHT"), help="of the rendered picture and the MP4")
    video.add_argument("--gif-width", type=int, default=OPTIONS["gif_width"])
    video.add_argument("--gif-pictures", type=int, default=OPTIONS["gif_pictures"], help="most pictures in a GIF")
    video.add_argument("--hold", type=float, default=OPTIONS["hold"], help="seconds the last picture stays")
    video.add_argument("--view", type=float, nargs=3, default=OPTIONS["view"], metavar=("YAW", "PITCH", "DISTANCE"))
    video.add_argument("--target", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
                       help="point the camera looks at; the middle of the chain's stored scenes when left out")
    args = parser.parse_args(argv)
    out, scenes_dir = os.path.abspath(args.out), os.path.abspath(args.scenes)
    options = {key: getattr(args, key) for key in OPTIONS}
    setup = load_experiment(out)

    if args.examples:
        work = []
        for job in jobs_of(setup, args.methods, args.tasks, args.seeds):
            for chain in ([job[1]] if job[1] else (args.tasks or setup["gpu"]["tasks"])):
                evaluated = os.path.exists(os.path.join(run_folder(out, *job), f"pybullet_{chain}.json"))
                if evaluated and (args.again or not os.path.exists(examples_file(out, job, chain))):
                    work.append((out, scenes_dir, job, chain, options))
        print(f"{len(work)} runs and tasks to record, {args.jobs} at once", flush=True)
        import multiprocessing
        started = time.time()
        with multiprocessing.get_context("spawn").Pool(args.jobs, maxtasksperchild=1) as pool:
            for done, (job, chain, text, seconds) in enumerate(pool.imap_unordered(_examples, work), start=1):
                print(f"\n{time.strftime('%H:%M:%S')} {done}/{len(work)} {job[0]} {job[1] or 'curriculum'} seed {job[2]}, {chain}: {text} ({seconds:.0f} s)", flush=True)
        print(f"\nDone in {(time.time() - started) / 60:.0f} min", flush=True)
        return

    if args.method is None or args.task is None or args.seed is None:
        parser.error("--method, --task and --seed are needed (or --examples)")
    from myGym.protoaction.scenes import load_scene_list
    job = (args.method, args.task if METHODS[args.method]["kind"] != "curriculum" else None, args.seed)
    if args.first + args.episodes > len(load_scene_list(scenes_dir, args.task)):
        raise SystemExit("There are not that many stored scenes")
    studio = Studio(out, scenes_dir, job, args.task, options)
    if args.renderer == "opengl" and not studio.opengl:
        print("No off-screen OpenGL here: the software renderer draws the pictures", flush=True)
    print(f"\n{studio.label}, {args.task}, seed {args.seed}, networks of {args.networks}, {args.actions} actions", flush=True)
    try:
        policies = studio.policies(args.networks, args.ik)
        for index in range(args.first, args.first + args.episodes):
            started = time.time()
            record, shots = studio.record(policies, studio.scenes[index], args.actions)
            name = f"{args.networks}_{args.task}_{args.actions}_scene{index:03d}_{'solved' if record['success'] else 'not_solved'}"
            files = studio.write(name, shots, index)
            sizes = ", ".join(f"{kind} {os.path.getsize(os.path.join(studio.folder, file)) / 1e6:.1f} MB" for kind, file in files.items())
            print(f"\nscene {index}: {'solved' if record['success'] else 'not solved'} in {record['steps']} steps, {sizes}, "
                  f"{time.time() - started:.0f} s: {os.path.join(studio.folder, name)}", flush=True)
    finally:
        studio.close()


if __name__ == "__main__":
    main()
