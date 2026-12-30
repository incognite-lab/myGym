"""
Checkpoints of the GPU runner and conversion from and to Stable-Baselines3 policies.

Own format: one file per network with its weights, optimizer state and settings.

Stable-Baselines3: the networks have the layout of SB3's MlpPolicy with separate actor and critic,
so the weights map one to one:

    actor.{0,2,..}          <->  mlp_extractor.policy_net.{0,2,..}   hidden layers
    actor.<last>            <->  action_net
    critic.{0,2,..}         <->  mlp_extractor.value_net.{0,2,..}
    critic.<last>           <->  value_net
    log_std                 <->  log_std

SB3 policies do not normalise observations; on export a running normaliser is folded into the
first layers, so the exported policy computes the same function of raw observations.
"""
import os
from collections import OrderedDict

import torch
from torch import nn

from myGym.gpu.networks import ActorCritic

FORMAT = "mygym-gpu-1"


def save_network(path: str, actor_critic: ActorCritic, optimizer=None, extra: dict = None) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save({"format": FORMAT, "settings": actor_critic.settings(), "model": actor_critic.state_dict(),
                "optimizer": None if optimizer is None else optimizer.state_dict(), "extra": extra or {}}, path)


def load_network(path: str, device="cpu", optimizer_factory=None):
    """
    :param optimizer_factory: function(actor_critic) -> optimizer, to restore the optimizer state too
    :return: (ActorCritic, optimizer or None, the "extra" dictionary of the file)
    """
    # Read on the CPU: load_state_dict moves weights and optimizer state to the parameters' device,
    # and Adam's step counter has to stay a CPU tensor (on the GPU it costs a synchronisation per step).
    data = torch.load(path, map_location="cpu", weights_only=False)
    if data.get("format") != FORMAT:
        raise ValueError(f"{path} is not a checkpoint of the GPU runner")
    actor_critic = ActorCritic(**data["settings"]).to(device)
    actor_critic.load_state_dict(data["model"])
    optimizer = None
    if optimizer_factory is not None:
        optimizer = optimizer_factory(actor_critic)
        if data["optimizer"] is not None:
            optimizer.load_state_dict(data["optimizer"])
    return actor_critic, optimizer, data["extra"]


def _linear_layers(net: nn.Sequential):
    return [(str(i), layer) for i, layer in enumerate(net) if isinstance(layer, nn.Linear)]


def to_sb3_state_dict(actor_critic: ActorCritic, action_low=None, action_high=None) -> "OrderedDict[str, torch.Tensor]":
    """
    State dict of an SB3 ActorCriticPolicy (MlpPolicy) that computes the same actions and values.

    :param action_low, action_high: for networks trained with normalised actions (outputs -1 ... 1 stretched
        to the action range by the environment): the range, so that the exported policy gives the actions
        themselves, as an environment without the normalisation expects them
    """
    log_std = actor_critic.log_std.detach().double().cpu().clone()
    action_offset = action_scale = None
    if action_low is not None:
        low = torch.as_tensor(action_low, dtype=torch.float64).expand(actor_critic.num_actions)
        high = torch.as_tensor(action_high, dtype=torch.float64).expand(actor_critic.num_actions)
        action_offset, action_scale = (high + low) / 2.0, (high - low) / 2.0
        log_std = log_std + action_scale.log()
    state = OrderedDict(log_std=log_std.float())
    for net, hidden_name, last_name in ((actor_critic.actor, "mlp_extractor.policy_net", "action_net"),
                                        (actor_critic.critic, "mlp_extractor.value_net", "value_net")):
        layers = _linear_layers(net)
        for position, (index, layer) in enumerate(layers):
            weight, bias = layer.weight.detach().double().cpu(), layer.bias.detach().double().cpu()
            if position == 0 and actor_critic.obs_norm is not None:
                # W ((x - mean) / s) + b  =  (W / s) x + (b - (W / s) mean)
                norm = actor_critic.obs_norm
                scale = (torch.sqrt(norm.var) + norm.eps).double().cpu()
                weight = weight / scale
                bias = bias - weight @ norm.mean.double().cpu()
            if position == len(layers) - 1 and last_name == "action_net" and action_scale is not None:
                # offset + scale (W h + b)  =  (scale W) h + (offset + scale b)
                weight, bias = weight * action_scale.unsqueeze(-1), action_offset + action_scale * bias
            name = last_name if position == len(layers) - 1 else f"{hidden_name}.{index}"
            state[f"{name}.weight"], state[f"{name}.bias"] = weight.float(), bias.float()
    return state


def from_sb3_state_dict(state: dict, activation: str = "tanh") -> ActorCritic:
    """An ActorCritic with the weights of an SB3 MlpPolicy that has separate actor and critic MLPs."""
    hidden = [state[key].shape[0] for key in sorted(state, key=lambda k: (len(k), k))
              if key.startswith("mlp_extractor.policy_net.") and key.endswith(".weight")]
    num_actions, last = state["action_net.weight"].shape
    num_obs = state["mlp_extractor.policy_net.0.weight"].shape[1] if hidden else last
    actor_critic = ActorCritic(num_obs, num_actions, hidden=hidden, activation=activation, ortho_init=False)
    own = {"log_std": state["log_std"]}
    for net_name, hidden_name, last_name in (("actor", "mlp_extractor.policy_net", "action_net"),
                                            ("critic", "mlp_extractor.value_net", "value_net")):
        layers = _linear_layers(getattr(actor_critic, net_name))
        for position, (index, _) in enumerate(layers):
            name = last_name if position == len(layers) - 1 else f"{hidden_name}.{index}"
            own[f"{net_name}.{index}.weight"], own[f"{net_name}.{index}.bias"] = state[f"{name}.weight"], state[f"{name}.bias"]
    actor_critic.load_state_dict(own)
    return actor_critic


def export_sb3_zip(actor_critic: ActorCritic, path: str, action_low=-1.0, action_high=1.0, obs_low=-10.0,
                   obs_high=10.0, model_class=None, normalized_actions: bool = False, **model_kwargs) -> str:
    """
    Write the network as a Stable-Baselines3 model file (PPO by default) that test.py can load.

    :param normalized_actions: the network was trained with normalised actions; the file's policy then
        gives actions in the range action_low ... action_high
    :param action_low, action_high, obs_low, obs_high: bounds of the spaces stored in the file
        (numbers or arrays; the policy itself does not depend on them)
    :param model_class: the SB3 algorithm class of the file (default stable_baselines3.PPO)
    """
    import gymnasium as gym
    import numpy as np
    from stable_baselines3 import PPO

    class _Spaces(gym.Env):
        observation_space = gym.spaces.Box(np.broadcast_to(np.float32(obs_low), (actor_critic.num_obs,)).copy(),
                                           np.broadcast_to(np.float32(obs_high), (actor_critic.num_obs,)).copy(),
                                           dtype=np.float32)
        action_space = gym.spaces.Box(np.broadcast_to(np.float32(action_low), (actor_critic.num_actions,)).copy(),
                                      np.broadcast_to(np.float32(action_high), (actor_critic.num_actions,)).copy(),
                                      dtype=np.float32)

        def reset(self, seed=None, options=None):
            return self.observation_space.sample(), {}

        def step(self, action):
            return self.observation_space.sample(), 0.0, True, False, {}

    activation = {"tanh": nn.Tanh, "relu": nn.ReLU, "elu": nn.ELU}[actor_critic.activation]
    policy_kwargs = dict(net_arch=dict(pi=list(actor_critic.hidden), vf=list(actor_critic.hidden)), activation_fn=activation)
    model = (model_class or PPO)("MlpPolicy", _Spaces(), device="cpu", policy_kwargs=policy_kwargs, **model_kwargs)
    model.policy.load_state_dict(to_sb3_state_dict(actor_critic, *((action_low, action_high) if normalized_actions else ())))
    model.save(path)
    return path
