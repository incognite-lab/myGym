"""
Write the networks of a train_gpu.py run as a run folder of train.py, so that test.py can show them
in PyBullet and train.py can go on training them there:

    python -m myGym.gpu.export -l trained_models/gpu/<run>          writes <run>/pybullet
    python test.py -cfg trained_models/gpu/<run>/pybullet/train.json -g 1

The folder holds train.json and, per network, <network name>/best_model.zip (one network: best_model.zip),
as train.py writes them for multippo (ppo). Observation normalisation and action normalisation of the
GPU run are folded into the first and the last layer, so the exported networks take myGym's observation
and give myGym's action as they are.
"""
import argparse
import json
import os
import sys

MYGYM_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [MYGYM_DIR, os.path.dirname(MYGYM_DIR)]


def export_run(run: str, out: str = None, file: str = "model.pt") -> str:
    """
    :param run: folder of a train_gpu.py run on a myGym task (--env bullet4 or pybullet)
    :param out: folder to write (default <run>/pybullet)
    :param file: model.pt (end of the training) or best_model.pt
    :return: the folder written
    """
    import gymnasium as gym
    from myGym import train
    from myGym.envs.gym_env import GymEnv
    from myGym.gpu import checkpoint
    from myGym.gpu.envs.pybullet_vec import load_arguments

    with open(os.path.join(run, "train_gpu.json")) as stream:
        saved = json.load(stream)
    with open(os.path.join(run, "task.json")) as stream:
        task = json.load(stream)
    if task.get("config") is None:
        raise SystemExit(f"{run} was not trained on a myGym task (env {task.get('env')})")
    multi, names = bool(saved["multi"]), list(saved["network_names"])
    if tuple(saved["hidden"]) != (64, 64) or saved["activation"] != "tanh":
        raise SystemExit(f"train.py builds networks with two tanh layers of 64 units; this run has {saved['hidden']} {saved['activation']}")
    out = os.path.abspath(out or os.path.join(run, "pybullet"))
    os.makedirs(out, exist_ok=True)

    arg_dict = load_arguments(task["config"], task.get("override"))
    arg_dict["algo"] = "multippo" if multi else "ppo"  # the file layout of train.py for several networks, or for one
    arg_dict["num_networks"] = len(names)
    arg_dict["logdir"] = arg_dict["pretrained_model"] = out
    if "Gym-v0" not in gym.registry:
        gym.register("Gym-v0", GymEnv)
    env = train.configure_env(arg_dict, model_logdir=out, for_train=True)
    model_class, model_args, model_kwargs = train.configure_implemented_combos(env, out, arg_dict)[arg_dict["algo"]]["pytorch"]
    model = model_class(*model_args, **dict(model_kwargs, verbose=0))  # MultiPPO takes its folder from tensorboard_log
    bounds = (env.action_space.low, env.action_space.high) if task.get("normalize_actions") else ()
    steps = 0
    for name, target in zip(names, model.models if multi else [model]):
        network, _, extra = checkpoint.load_network(os.path.join(run, name, file))
        target.policy.load_state_dict(checkpoint.to_sb3_state_dict(network, *bounds))
        steps = int(extra.get("steps", 0))
    with open(os.path.join(out, "train.json"), "w") as stream:
        json.dump(arg_dict, stream, indent=4)
    with open(os.path.join(out, "trained_steps.txt"), "a+") as stream:
        stream.write(f"model exported from {os.path.abspath(run)} ({saved['algo']}, GPU run) has been saved at steps:\n")
    model.save(out, steps=steps, best=True)
    env.close()
    return out


def main():
    parser = argparse.ArgumentParser(description="Export a train_gpu.py run for test.py and train.py")
    parser.add_argument("-l", "--logdir", required=True, help="folder of the train_gpu.py run")
    parser.add_argument("-o", "--out", default=None, help="folder to write (default <logdir>/pybullet)")
    parser.add_argument("--file", default="model.pt", help="model.pt (end of the training) or best_model.pt")
    args = parser.parse_args()
    out = export_run(args.logdir, args.out, args.file)
    print(f"exported to {out}\ntest it with: python test.py -cfg {os.path.relpath(os.path.join(out, 'train.json'))}")


if __name__ == "__main__":
    main()
