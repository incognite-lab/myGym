"""
Episodes of experiment 3 (myGym/gpu/prag_family.py) as videos: for every method and task one solved and
one unsolved episode (when there is one).

    python -m myGym.gpu.prag_family_video --out <experiment folder> [--methods ...] [--tasks ...] [--seed 1]
           [--networks task_end|final] [--format mp4 gif] [--again]

The episodes are played in the GPU simulator on the stored scenes of the task with sampled actions and
drawn by PyBullet's renderer, as in compositionality_video.py. --networks final (the default for the
library) plays the networks of the end of the run on every task: one library for the whole family.
--networks task_end plays the networks each task's training ended with.

Videos go to <run>/videos/, listed in <run>/videos/examples.json.
"""
import argparse
import json
import os
import time

from myGym.gpu import checkpoint
from myGym.gpu.algos import MultiPolicy
from myGym.gpu.compositionality_video import OPTIONS, Renderer, record_episodes, write_episode
from myGym.gpu.experiment import SINGLE
from myGym.gpu.prag_family import METHODS, load_experiment, make_env, rng_seed, run_folder, scene_seed


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--methods", nargs="+", default=None, choices=list(METHODS))
    parser.add_argument("--tasks", nargs="+", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--networks", default=None, choices=["task_end", "final"],
                        help="default: final for the methods that keep their networks, task_end for the others")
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
            if not state["tasks"]:
                continue
            kind = METHODS[method]["kind"]
            multi = not kind.startswith("single")
            which = args.networks or ("final" if kind in ("library", "single_kept") and state.get("status") == "done" else "task_end")
            videos = os.path.join(folder, "videos")
            os.makedirs(videos, exist_ok=True)
            listing_path = os.path.join(videos, "examples.json")
            listing = {}
            if os.path.exists(listing_path) and not args.again:
                with open(listing_path) as file:
                    listing = json.load(file)
            env = None
            for index, entry in enumerate(state["tasks"]):
                chain = entry["chain"]
                if (args.tasks and chain not in args.tasks) or chain in listing:
                    continue
                if env is None:
                    env = make_env(setup, method, chain, gpu["evaluation_worlds"], args.device, rng_seed(seed, method) + 1)
                env.set_chain(chain)
                names = list(env.network_names) if multi else [SINGLE]
                networks_folder = state["tasks"][-1]["networks_folder"] if which == "final" else entry["networks_folder"]
                networks = [checkpoint.load_network(os.path.join(folder, networks_folder, f"{name}.pt"), env.device)[0] for name in names]
                recorded = record_episodes(env, MultiPolicy(networks).to(env.device), multi, scene_seed(gpu, chain))
                solved = recorded["success"]
                examples = {"chain": chain, "task": index + 1, "episodes": int(solved.numel()), "solved_episodes": int(solved.sum()),
                            "networks": networks_folder, "actions": "sampled"}
                for wanted, word in ((True, "solved"), (False, "not_solved")):
                    worlds = (solved == wanted).nonzero(as_tuple=True)[0]
                    if worlds.numel() == 0:
                        examples[word] = None
                        continue
                    world = int(worlds[0])
                    variant = int(recorded["variant"][world])
                    if variant not in renderers:
                        # one PyBullet scene at a time: with a second one alive, the first draws the objects of the second
                        for renderer in renderers.values():
                            renderer.close()
                        renderers.clear()
                        renderers[variant] = Renderer(setup, variant, options)
                    title = f"{METHODS[method]['short']} · {chain} · seed {seed} · scene {world}"
                    name = f"task{index + 1:02d}_{chain}_{word}_scene{world:04d}"
                    files = write_episode(renderers[variant], recorded, world, chain, title, os.path.join(videos, name), options)
                    examples[word] = {"scene": world, "steps": int(recorded["length"][world]), "object": setup["scene"]["objects"][variant], "files": files}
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
