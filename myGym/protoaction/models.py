"""
Models of the experiment: PPO and MultiPPO created the way train.py creates them, every network
stored at fixed step counts, and chosen stored networks loaded back, one ProtoAction at a time.
"""
import os

from myGym.protoaction.common import primitive_names, quiet

PPO_NETWORK = "policy"  # name of the single network of classical PPO


class NetworkError(Exception):
    """A stored network is missing or does not fit the environment."""


def new_model(algo, env, chain, seed, folder, rollout_steps):
    """
    A fresh model with the settings of train.py (configure_implemented_combos): the default
    MlpPolicy and PPO settings of Stable-Baselines3, one rollout of rollout_steps per update.
    "multippo" gets one network per ProtoAction of the chain, "ppo" a single network.
    """
    from stable_baselines3.common.logger import Logger
    from myGym.stable_baselines_mygym.multi_ppo_SB3 import MultiPPOSB3
    from myGym.stable_baselines_mygym.ppoSB3 import PPO

    os.makedirs(folder, exist_ok=True)
    settings = {"n_steps": rollout_steps, "verbose": 0, "tensorboard_log": folder, "device": "cpu", "seed": seed}
    with quiet():
        if algo == "multippo":
            model = MultiPPOSB3("MlpPolicy", env, n_models=len(chain), **settings)
        elif algo == "ppo":
            model = PPO("MlpPolicy", env, **settings)
        else:
            raise ValueError(f"Unknown algorithm: {algo}. Use 'ppo' or 'multippo'.")
    model.set_logger(Logger(folder=None, output_formats=[]))  # the experiment keeps its own records
    return model


def policies_of(model, chain):
    """Networks of a model by name: one per ProtoAction for MultiPPO, the single one for PPO."""
    if hasattr(model, "models"):
        return {name: submodel.policy for name, submodel in zip(primitive_names(chain), model.models)}
    return {PPO_NETWORK: model.policy}


def use_policies(model, chain, policies):
    """
    Assemble the chain of a MultiPPO model from given networks: the model then acts with and trains
    these very networks (weights and optimizer state), whichever chain they were trained in before.
    """
    for submodel, name in zip(model.models, primitive_names(chain)):
        submodel.policy = policies[name]


def save_networks(model, chain, folder, steps):
    """
    Store every network of the model as it is after `steps` steps, with the model's own save():
    <folder>/<protoaction>/steps_<steps>.zip for MultiPPO, <folder>/steps_<steps>.zip for PPO.
    Returns {network name: file}.
    """
    os.makedirs(folder, exist_ok=True)
    if hasattr(model, "models"):
        files = {name: os.path.join(folder, name, f"steps_{steps}.zip") for name in primitive_names(chain)}
    else:
        files = {PPO_NETWORK: os.path.join(folder, f"steps_{steps}.zip")}
    written = {path: os.path.getmtime(path) if os.path.isfile(path) else None for path in files.values()}
    with quiet():
        model.save(folder, steps=steps)
    # MultiPPO names the files after the chain its environment is in at this moment: make sure
    # that is the chain of the model, or a network would be stored under another one's name
    stale = [path for path, before in written.items() if not os.path.isfile(path) or os.path.getmtime(path) == before]
    if stale:
        raise NetworkError(f"The networks of the chain {chain} were not stored where they belong ({', '.join(stale)}). "
                           f"Is the environment switched to another chain?")
    return files


def load_network(policy, path):
    """
    Load one stored network (weights and optimizer state) into a policy. The file is one written by
    save_networks or by myGym training. Networks stored for other observation or action spaces
    are refused, as MultiPPO.load refuses them.
    """
    from stable_baselines3.common.save_util import load_from_zip_file

    if not os.path.isfile(path):
        raise NetworkError(f"No stored network at {path}")
    data, params, _ = load_from_zip_file(path, device="cpu")
    for space in ("observation_space", "action_space"):
        stored, wanted = data.get(space), getattr(policy, space)
        if stored is not None and stored != wanted:
            raise NetworkError(f"The network stored at {path} was trained with another {space.replace('_', ' ')}: "
                               f"{stored} instead of {wanted}")
    policy.load_state_dict(params["policy"], strict=True)
    policy.optimizer.load_state_dict(params["policy.optimizer"])
    return policy


def new_policy(like):
    """A new, randomly initialised network with the structure and optimizer settings of `like`."""
    policy = type(like)(like.observation_space, like.action_space, lambda _: like.optimizer.defaults["lr"],
                        **{k: v for k, v in like._get_constructor_parameters().items()
                           if k not in ("observation_space", "action_space", "lr_schedule")})
    return policy.to("cpu")


def export_for_mygym(model, folder, train_arguments):
    """
    Write the model so that myGym's own tools can load it (test.py -cfg <folder>/train.json -ptm <folder>).
    Their loaders read the file name best_model.zip; here it holds the networks as they are now,
    not a choice by training reward.
    """
    import json

    os.makedirs(folder, exist_ok=True)
    with quiet():
        model.save(folder, steps=model.num_timesteps, best=True)
    arguments = dict(train_arguments, logdir=folder, pretrained_model=folder)
    with open(os.path.join(folder, "train.json"), "w") as f:
        json.dump(arguments, f, indent=4)
