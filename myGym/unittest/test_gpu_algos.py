#!/usr/bin/env python3
"""
Tests of the GPU runner (myGym/gpu): storage and GAE, PPO against Stable-Baselines3, the K-FAC
optimizer against the CPU implementation, routing of worlds and transitions to several networks,
checkpoints and their conversion from and to Stable-Baselines3, evaluation, and learning of the
pure-torch toy tasks. No simulator is started; the file runs in about a minute per device.

Usage (from myGym/myGym):
    python unittest/test_gpu_algos.py              on the CPU and, if there is one, on the GPU
    python unittest/test_gpu_algos.py --device cpu
"""

import argparse
import os
import sys
import tempfile
import traceback

import numpy as np
import torch
from torch import nn

# the repository root, so that myGym is this checkout, and myGym/myGym for stable_baselines_mygym
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

from myGym.gpu import checkpoint
from myGym.gpu.algos import ACKTR, PPO, PPO_PRESETS, MultiAlgorithm, MultiPolicy
from myGym.gpu.env import VecEnv
from myGym.gpu.envs.toy import ToyChainEnv
from myGym.gpu.evaluate import evaluate
from myGym.gpu.kfac import KFACOptimizer
from myGym.gpu.networks import ActorCritic, EmpiricalNormalization
from myGym.gpu.runner import OnPolicyRunner, make_config
from myGym.gpu.storage import RolloutStorage

DEVICE = "cpu"  # set by main() for every device in turn


def close(a, b, tolerance=1e-5):
    a, b = torch.as_tensor(a).double().cpu(), torch.as_tensor(b).double().cpu()
    return a.shape == b.shape and bool(torch.allclose(a, b, atol=tolerance, rtol=tolerance))


def parameters_of(module) -> torch.Tensor:
    return torch.cat([p.detach().flatten() for p in module.parameters()]).clone()


class CountingEnv(VecEnv):
    """
    World w has episodes of (w % 3) + 2 steps that end by the step limit, reward 1 per step, and
    counts as a success when w is even. The observation is [steps done in the episode, w].
    """

    def __init__(self, num_envs, device):
        self.num_envs, self.device = num_envs, torch.device(device)
        self.num_obs, self.num_actions, self.max_episode_length = 2, 1, 4
        self.world = torch.arange(num_envs, device=self.device)
        self.limit = self.world % 3 + 2
        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long, device=self.device)

    def get_observations(self):
        return {"policy": torch.stack([self.episode_length_buf, self.world], dim=1).float(),
                "owner": torch.zeros(self.num_envs, dtype=torch.long, device=self.device)}

    def reset(self):
        self.episode_length_buf.zero_()
        return self.get_observations()

    def step(self, actions):
        self.episode_length_buf = self.episode_length_buf + 1
        dones = self.episode_length_buf >= self.limit
        extras = {"time_outs": dones.clone(), "final_obs": self.get_observations(),
                  "episode": {"success": (self.world % 2 == 0).float()}}
        self.episode_length_buf = self.episode_length_buf * (~dones)
        return self.get_observations(), torch.ones(self.num_envs, device=self.device), dones, extras


# ---- storage -----------------------------------------------------------------------------------

def random_storage(steps=12, envs=5, seed=0):
    generator = torch.Generator().manual_seed(seed)
    storage = RolloutStorage(envs, steps, 3, 2, DEVICE)
    for _ in range(steps):
        storage.add(torch.randn(envs, 3, generator=generator), torch.randn(envs, 2, generator=generator),
                    torch.randn(envs, generator=generator), (torch.rand(envs, generator=generator) < 0.2).float(),
                    torch.randn(envs, generator=generator), torch.randn(envs, generator=generator),
                    torch.randn(envs, 2, generator=generator), torch.rand(envs, 2, generator=generator) + 0.5,
                    torch.randint(0, 3, (envs,), generator=generator))
    return storage, torch.randn(envs, generator=generator)


def test_gae_matches_a_reference_loop_and_sb3():
    from stable_baselines3.common.buffers import RolloutBuffer
    from gymnasium import spaces
    gamma, lam = 0.97, 0.9
    storage, last_values = random_storage()
    storage.compute_returns(last_values.to(DEVICE), gamma, lam)
    rewards, values, dones = (getattr(storage, name).cpu().double().numpy() for name in ("rewards", "values", "dones"))
    steps, envs = rewards.shape
    advantages = np.zeros_like(rewards)
    for n in range(envs):
        running = 0.0
        for t in reversed(range(steps)):
            following = last_values[n].item() if t == steps - 1 else values[t + 1, n]
            delta = rewards[t, n] + gamma * following * (1 - dones[t, n]) - values[t, n]
            running = delta + gamma * lam * (1 - dones[t, n]) * running
            advantages[t, n] = running
    assert close(storage.advantages, advantages, 1e-4)
    assert close(storage.returns, advantages + values, 1e-4)

    buffer = RolloutBuffer(steps, spaces.Box(-1, 1, (3,)), spaces.Box(-1, 1, (2,)), device="cpu", gamma=gamma,
                           gae_lambda=lam, n_envs=envs)
    for t in range(steps):
        starts = np.zeros(envs) if t == 0 else dones[t - 1]
        buffer.add(storage.obs[t].cpu().numpy(), storage.actions[t].cpu().numpy(), rewards[t], starts,
                   storage.values[t].cpu(), storage.log_probs[t].cpu())
    buffer.compute_returns_and_advantage(last_values, dones[-1])
    assert close(storage.advantages, buffer.advantages, 1e-4) and close(storage.returns, buffer.returns, 1e-4)


def test_storage_gives_each_network_its_own_transitions():
    storage, _ = random_storage(steps=6, envs=7)
    owners = storage.flat("owners")
    found = torch.cat([storage.indices_of(k) for k in range(3)])
    assert sorted(found.tolist()) == list(range(owners.numel())), "every transition belongs to exactly one network"
    for k in range(3):
        assert bool((owners[storage.indices_of(k)] == k).all())


def test_value_of_a_timed_out_episode_is_bootstrapped_from_its_last_observation():
    env = CountingEnv(6, DEVICE)
    cfg = make_config("ppo", num_steps=8, gamma=0.9, log_interval=0)
    runner = OnPolicyRunner(env, cfg, verbose=False)
    critic_output = runner.policy.networks[0].critic[-1]
    with torch.no_grad():  # the value is the first observation entry (steps done) for every input
        for layer in runner.policy.networks[0].critic:
            if isinstance(layer, nn.Linear):
                layer.weight.zero_(), layer.bias.zero_()
        critic_output.bias.fill_(7.0)
    runner.collect(env.get_observations())
    expected = 1.0 + 0.9 * 7.0 * runner.storage.dones
    assert close(runner.storage.rewards, expected), "reward 1, plus gamma * value where the step limit ended the episode"
    assert runner.storage.dones.sum() > 0


# ---- networks and PPO ----------------------------------------------------------------------------

def sb3_policy(num_obs=7, num_actions=3, seed=0):
    from gymnasium import spaces
    from stable_baselines3.common.policies import ActorCriticPolicy
    torch.manual_seed(seed)
    policy = ActorCriticPolicy(spaces.Box(-1, 1, (num_obs,), np.float32), spaces.Box(-1, 1, (num_actions,), np.float32),
                               lr_schedule=lambda _: 3e-4)
    with torch.no_grad():
        policy.log_std.copy_(torch.randn(num_actions) * 0.3)
        policy.action_net.weight.mul_(30)  # the initial action layer is almost zero
    return policy


def test_normaliser_tracks_mean_and_variance_also_with_a_mask():
    torch.manual_seed(0)
    data = (torch.randn(4000, 3) * torch.tensor([1.0, 2.0, 0.5]) + torch.tensor([3.0, -1.0, 0.0])).to(DEVICE)
    plain, masked = EmpiricalNormalization(3).to(DEVICE), EmpiricalNormalization(3).to(DEVICE)
    mask = (torch.arange(400, device=DEVICE) % 2 == 0)
    for chunk in data.split(400):
        plain.update(chunk)
        masked.update(chunk, mask)
    masked.update(data[:400], torch.zeros(400, dtype=torch.bool, device=DEVICE))  # an empty batch changes nothing
    assert close(plain.mean, data.mean(0), 1e-4) and close(plain.var, data.var(0, unbiased=False), 1e-3)
    kept = torch.cat([chunk[mask] for chunk in data.split(400)])
    assert close(masked.mean, kept.mean(0), 1e-4) and close(masked.var, kept.var(0, unbiased=False), 1e-3)
    assert close(plain(data).mean(0), torch.zeros(3), 1e-3)


def test_ppo_loss_and_step_equal_stable_baselines3():
    policy = sb3_policy()
    network = checkpoint.from_sb3_state_dict(policy.state_dict()).to(DEVICE)
    torch.manual_seed(1)
    obs, actions = torch.randn(64, 7), torch.randn(64, 3)
    old_log_prob, advantages, returns = torch.randn(64) - 4, torch.randn(64), torch.randn(64)
    clip, entropy_coef, value_coef = 0.2, 0.01, 0.5

    # Stable-Baselines3's PPO.train() for one mini-batch
    values, log_prob, entropy = policy.evaluate_actions(obs, actions)
    normalised = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    ratio = torch.exp(log_prob - old_log_prob)
    policy_loss = -torch.min(normalised * ratio, normalised * torch.clamp(ratio, 1 - clip, 1 + clip)).mean()
    value_loss = nn.functional.mse_loss(returns, values.flatten())
    reference = policy_loss + entropy_coef * -entropy.mean() + value_coef * value_loss
    policy.optimizer.zero_grad()
    reference.backward()
    nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
    policy.optimizer.step()

    settings = {k: v for k, v in PPO_PRESETS["sb3"].items() if k != "num_steps"}
    ppo = PPO(network, **{**settings, "entropy_coef": entropy_coef})
    batch = {"obs": obs, "actions": actions, "log_probs": old_log_prob, "returns": returns,
             "values": torch.zeros(64)}
    batch = {name: tensor.to(DEVICE) for name, tensor in batch.items()}
    loss, own_policy_loss, own_value_loss, _, _, _ = ppo.loss(batch, normalised.to(DEVICE))
    assert close(loss, reference, 1e-4) and close(own_policy_loss, policy_loss, 1e-4) and close(own_value_loss, value_loss, 1e-4)
    ppo.optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(network.parameters(), 0.5)
    ppo.optimizer.step()
    after = checkpoint.to_sb3_state_dict(network)
    assert all(close(after[name], value, 1e-4) for name, value in policy.state_dict().items()), "same weights after one Adam step"


def test_ppo_update_reduces_its_loss_and_adapts_the_learning_rate():
    torch.manual_seed(0)
    network = ActorCritic(4, 2).to(DEVICE)
    obs, actions = torch.randn(512, 4, device=DEVICE), torch.randn(512, 2, device=DEVICE)
    with torch.no_grad():
        value, log_prob, _, mean, std = network.evaluate(obs, actions)
    batch = {"obs": obs, "actions": actions, "log_probs": log_prob, "values": value, "means": mean, "stds": std,
             "returns": torch.randn(512, device=DEVICE), "advantages": torch.randn(512, device=DEVICE)}
    ppo = PPO(network, **{k: v for k, v in PPO_PRESETS["parallel"].items() if k != "num_steps"})
    before = ppo.loss(batch, batch["advantages"])[0].item()
    statistics = ppo.update(batch)
    assert ppo.loss(batch, batch["advantages"])[0].item() < before
    assert statistics["samples"] == 512 and float(statistics["kl"]) >= 0
    assert 1e-5 <= ppo.learning_rate <= 1e-2


# ---- K-FAC and ACKTR -----------------------------------------------------------------------------

def kfac_problem(cls, device, steps=3, **settings):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(5, 8), nn.Tanh(), nn.Linear(8, 3)).to(device)
    model.extra = nn.Parameter(torch.tensor([0.3, -0.2], device=device))
    optimizer = cls(model, param_fisher={model.extra: 2.0}, **settings)
    generator = torch.Generator().manual_seed(1)
    for _ in range(steps):
        x = torch.randn(32, 5, generator=generator).to(device)
        target = torch.randn(32, 3, generator=generator).to(device)
        noise = torch.randn(32, 3, generator=generator).to(device)
        with optimizer.capture():
            output = model(x)
        optimizer.update_stats(-0.5 * ((output - (output + noise).detach()) ** 2).sum(dim=1).mean())
        loss = ((output - target) ** 2).mean() + (model.extra ** 2).sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model, optimizer


def test_kfac_step_equals_the_cpu_implementation():
    from myGym.stable_baselines_mygym.kfac import KFACOptimizer as Reference
    reference, reference_optimizer = kfac_problem(Reference, "cpu")
    for eigh_device in ("cpu", None):
        model, optimizer = kfac_problem(KFACOptimizer, DEVICE, eigh_device=eigh_device)
        assert close(parameters_of(model), parameters_of(reference), 2e-4), f"eigh_device={eigh_device}"
        assert close(optimizer.last_scale, reference_optimizer.last_scale, 1e-3)
        weight, reference_weight = model[0].weight, reference[0].weight
        assert close(optimizer.state[weight]["A"], reference_optimizer.state[reference_weight]["A"], 1e-4)
        assert close(optimizer.state[weight]["G"], reference_optimizer.state[reference_weight]["G"], 1e-4)


def test_kfac_reuses_eigendecompositions_between_refreshes():
    model, optimizer = kfac_problem(KFACOptimizer, DEVICE, steps=1, kfac_update=3)
    weight = model[0].weight
    first = optimizer._eigen[weight]
    for expected_same in (True, True, False):  # steps 2 and 3 reuse, step 4 (steps counter 3) refreshes
        x = torch.randn(16, 5, device=DEVICE)
        with optimizer.capture():
            output = model(x)
        optimizer.update_stats(-(output ** 2).mean())
        optimizer.zero_grad()
        (output ** 2).mean().backward()
        optimizer.step()
        assert (optimizer._eigen[weight] is first) == expected_same


def test_kfac_leaves_the_network_alone_for_non_finite_gradients():
    model, optimizer = kfac_problem(KFACOptimizer, DEVICE, steps=2)
    before = parameters_of(model)
    buffers = [optimizer.state[p]["momentum_buffer"].clone() for p in model.parameters()]
    for parameter in model.parameters():
        parameter.grad = torch.full_like(parameter, float("nan"))
    optimizer.step()
    assert torch.equal(parameters_of(model), before) and float(optimizer.last_scale) == 0.0
    assert all(torch.equal(optimizer.state[p]["momentum_buffer"], b) for p, b in zip(model.parameters(), buffers))


def acktr_batch(network, n=256, seed=0):
    generator = torch.Generator().manual_seed(seed)
    obs = torch.randn(n, network.num_obs, generator=generator).to(DEVICE)
    with torch.no_grad():
        mean, std, value = network(obs)
        actions = mean + std * torch.randn(n, network.num_actions, generator=generator).to(DEVICE)
        value, log_prob, _, mean, std = network.evaluate(obs, actions)
    return {"obs": obs, "actions": actions, "log_probs": log_prob, "values": value, "means": mean, "stds": std,
            "returns": torch.randn(n, generator=generator).to(DEVICE),
            "advantages": torch.randn(n, generator=generator).to(DEVICE)}


def test_acktr_has_the_old_defaults_and_keeps_the_trust_region():
    torch.manual_seed(0)
    network = ActorCritic(6, 3).to(DEVICE)
    acktr = ACKTR(network)
    group = acktr.optimizer.param_groups[0]
    assert (group["lr"], group["momentum"], group["kl_clip"], group["damping"], group["stat_decay"]) == (0.25, 0.9, 0.001, 0.01, 0.99)
    assert (acktr.entropy_coef, acktr.value_coef, acktr.vf_fisher_coef) == (0.01, 0.25, 1.0)
    assert acktr.optimizer.param_fisher == {network.log_std: 2.0}
    assert len(acktr.optimizer.layers) == 6, "the two hidden layers and the output layer of actor and critic"
    batch = acktr_batch(network)
    before = parameters_of(network)
    statistics = acktr.update(batch, progress_remaining=0.5)
    assert acktr.learning_rate == 0.125 and group["lr"] == 0.125
    assert 0 < float(statistics["kl_scale"]) <= 1 and not torch.equal(parameters_of(network), before)
    with torch.no_grad():  # the policy moved by a small KL divergence only
        mean, std, _ = network(batch["obs"])
        kl = (torch.log(std / batch["stds"]) + (batch["stds"] ** 2 + (batch["means"] - mean) ** 2) / (2 * std ** 2) - 0.5).sum(-1).mean()
    assert float(kl) < 0.01


def test_acktr_fisher_from_a_subsample():
    torch.manual_seed(0)
    network = ActorCritic(6, 3).to(DEVICE)
    acktr = ACKTR(network, fisher_batch=64)
    before = parameters_of(network)
    statistics = acktr.update(acktr_batch(network, n=512))
    assert statistics["samples"] == 512 and not torch.equal(parameters_of(network), before)
    assert acktr.optimizer.state[network.actor[0].weight]["stat_steps"] == 1


# ---- several networks ----------------------------------------------------------------------------

def constant_network(value, num_obs=3, num_actions=2):
    """A network whose action mean and value are `value` for every observation."""
    network = ActorCritic(num_obs, num_actions).to(DEVICE)
    with torch.no_grad():
        for net in (network.actor, network.critic):
            net[-1].weight.zero_()
            net[-1].bias.fill_(float(value))
        network.log_std.fill_(-1.0 - value)
    return network


def test_each_world_is_served_by_its_owner():
    policy = MultiPolicy([constant_network(k) for k in range(3)])
    owner = torch.tensor([2, 0, 1, 1, 0, 2, 2], device=DEVICE)
    obs = torch.randn(7, 3, device=DEVICE)
    actions, log_prob, value, mean, std = policy.act(obs, owner, deterministic=True)
    assert close(mean, owner.float().unsqueeze(1).expand(7, 2)) and close(actions, mean) and close(value, owner.float())
    assert close(std, torch.exp(-1.0 - owner.float()).unsqueeze(1).expand(7, 2))
    assert close(policy.values(obs, owner), owner.float())
    sampled, sampled_log_prob, _, _, _ = policy.act(obs, owner)
    expected = (-0.5 * ((sampled - mean) / std) ** 2 - std.log() - 0.5 * np.log(2 * np.pi)).sum(-1)
    assert close(sampled_log_prob, expected, 1e-4)


class Spy:
    optimizer = None

    def __init__(self):
        self.batches = []

    def update(self, batch, progress_remaining):
        self.batches.append(batch)
        return {}


def test_every_transition_trains_only_its_owner():
    storage, _ = random_storage(steps=6, envs=7, seed=2)
    storage.owners[storage.owners == 2] = 0  # network 2 never acts
    storage.obs[..., 0] = storage.owners.float()
    storage.obs[..., 1] = torch.arange(42, device=DEVICE).float().view(6, 7)
    spies = [Spy(), Spy(), Spy()]
    statistics = MultiAlgorithm(spies).update(storage)
    assert sorted(statistics) == [0, 1] and not spies[2].batches, "a network without transitions is not updated"
    seen = []
    for k in (0, 1):
        batch = spies[k].batches[0]
        assert bool((batch["obs"][:, 0] == k).all())
        assert batch["obs"].shape[0] == int((storage.owners == k).sum())
        assert all(tensor.shape[0] == batch["obs"].shape[0] for tensor in batch.values())
        seen += batch["obs"][:, 1].tolist()
    assert sorted(seen) == list(range(42))
    frozen = [Spy(), Spy(), Spy()]
    assert sorted(MultiAlgorithm(frozen, frozen=[0]).update(storage)) == [1] and not frozen[0].batches


def test_networks_of_different_sizes_in_one_chain():
    """A network reads the first numbers of the observation and gives its own number of actions (algos/multi.py)."""
    torch.manual_seed(4)
    small = ActorCritic(5, 3, init_log_std=-0.5).to(DEVICE)
    large = ActorCritic(8, 2, init_log_std=-1.0).to(DEVICE)
    policy = MultiPolicy([small, large]).to(DEVICE)
    assert (policy.num_obs, policy.num_actions) == (8, 3) and not policy.uniform
    obs = torch.randn(40, 8, device=DEVICE)
    owner = (torch.arange(40, device=DEVICE) % 2)
    actions, log_prob, value, mean, std = policy.act(obs, owner)
    assert bool((actions[owner == 1, 2] == 0).all()), "numbers beyond a network's own actions are zero"
    for k, network in enumerate((small, large)):
        rows = owner == k
        own_value, own_log_prob, _, own_mean, _ = network.evaluate(obs[rows][:, :network.num_obs], actions[rows][:, :network.num_actions])
        assert torch.allclose(own_log_prob, log_prob[rows], atol=1e-5), "log-probability counts the network's own actions only"
        assert torch.allclose(own_value, value[rows], atol=1e-6) and torch.allclose(own_mean, mean[rows][:, :network.num_actions], atol=1e-6)
    assert torch.allclose(policy.values(obs, owner), value, atol=1e-6)
    storage = RolloutStorage(40, 4, 8, 3, DEVICE)
    for _ in range(4):
        actions, log_prob, value, mean, std = policy.act(obs, owner)
        storage.add(obs, actions, torch.randn(40, device=DEVICE), torch.zeros(40, device=DEVICE), value, log_prob, mean, std, owner)
    storage.compute_returns(policy.values(obs, owner), 0.99, 0.95)
    from myGym.gpu.algos import ALGORITHMS
    for algo in ("ppo", "acktr"):
        before = [network.actor[0].weight.clone() for network in (small, large)]
        statistics = MultiAlgorithm([ALGORITHMS[algo](network) for network in (small, large)], frozen=[0]).update(storage, [1.0, 0.5])
        assert sorted(statistics) == [1]
        assert torch.equal(before[0], small.actor[0].weight) and not torch.equal(before[1], large.actor[0].weight), algo


def train_toy(algo, steps, num_envs=512, log_dir=None, seed=1, env_settings=None, **settings):
    env = ToyChainEnv(num_envs, device=DEVICE, seed=seed, **(env_settings or {}))
    runner = OnPolicyRunner(env, make_config(algo, seed=seed, log_interval=0, **settings), log_dir=log_dir, verbose=False)
    runner.learn(steps)
    return runner


def test_one_network_multi_equals_single():
    for single, multi in (("ppo", "multippo"), ("acktr", "multiacktr")):
        a = train_toy(single, 64 * 24 * 4, num_envs=64)
        b = train_toy(multi, 64 * 24 * 4, num_envs=64)
        assert close(parameters_of(a.policy), parameters_of(b.policy), 1e-4), single


def test_frozen_networks_are_not_updated():
    env = ToyChainEnv(64, device=DEVICE, stages=2, dim=1, random=False)
    for algo in ("multippo", "multiacktr"):
        runner = OnPolicyRunner(env, make_config(algo, frozen=[0], log_interval=0), verbose=False)
        before = [parameters_of(network) for network in runner.policy.networks]
        runner.learn(64 * 24 * 3)
        after = [parameters_of(network) for network in runner.policy.networks]
        assert torch.equal(before[0], after[0]) and not torch.equal(before[1], after[1]), algo


# ---- checkpoints ---------------------------------------------------------------------------------

def test_sb3_round_trip_gives_the_same_actions_and_values():
    policy = sb3_policy()
    network = checkpoint.from_sb3_state_dict(policy.state_dict()).to(DEVICE)
    obs = torch.randn(50, 7)
    with torch.no_grad():
        reference_mean = policy.get_distribution(obs).distribution.mean
        reference_value = policy.predict_values(obs).flatten()
        mean, std, value = network(obs.to(DEVICE))
    assert close(mean, reference_mean) and close(value, reference_value) and close(std[0], policy.log_std.exp())
    back = checkpoint.to_sb3_state_dict(network)
    assert set(back) == set(policy.state_dict())
    assert all(close(back[name], tensor) for name, tensor in policy.state_dict().items())


def test_observation_normaliser_is_folded_into_the_exported_policy():
    torch.manual_seed(0)
    network = ActorCritic(7, 3, normalize_obs=True).to(DEVICE)
    with torch.no_grad():
        network.actor[-1].weight.mul_(30)
    obs = (torch.randn(500, 7) * 2 + 3).to(DEVICE)
    network.update_normalization(obs)
    policy = sb3_policy()
    policy.load_state_dict(checkpoint.to_sb3_state_dict(network))
    with torch.no_grad():
        mean, _, value = network(obs)
        assert close(policy.get_distribution(obs.cpu()).distribution.mean, mean, 1e-4)
        assert close(policy.predict_values(obs.cpu()).flatten(), value, 1e-4)


def test_action_normalisation_is_folded_into_the_exported_policy():
    torch.manual_seed(0)
    network = ActorCritic(7, 3, init_log_std=-0.5).to(DEVICE)
    low, high = np.array([-2.0, 0.0, 0.0], dtype=np.float32), np.array([2.0, 1.0, 300.0], dtype=np.float32)
    obs = torch.randn(50, 7)
    policy = sb3_policy()
    policy.load_state_dict(checkpoint.to_sb3_state_dict(network, low, high))
    with torch.no_grad():
        mean, std, value = network(obs.to(DEVICE))
        distribution = policy.get_distribution(obs).distribution
        assert close(policy.predict_values(obs).flatten(), value, 1e-4)
    offset, scale = (high + low) / 2, (high - low) / 2
    assert close(distribution.mean, offset + scale * mean.cpu().numpy(), 1e-4)
    assert close(distribution.stddev[0], scale * std[0].cpu().numpy(), 1e-4)


def test_episodes_start_at_random_steps_with_the_parallel_preset():
    """Worlds that start together would all run into the step limit in the same step."""
    env = ToyChainEnv(64, device=DEVICE, max_episode_length=50, seed=0)
    runner = OnPolicyRunner(env, make_config("ppo", "parallel", num_steps=4, log_interval=0), verbose=False)
    ends = []
    obs = env.get_observations()
    original = env.step

    def step(actions):
        result = original(actions)
        ends.append(int(result[3]["time_outs"].sum()))
        return result
    env.step = step
    runner.learn(64 * 48)
    assert max(ends) < 16 and sum(1 for count in ends if count) > 10, f"time-outs per step: {ends}"
    env.step = original
    env.reset()
    runner = OnPolicyRunner(env, make_config("ppo", "parallel", num_steps=4, log_interval=0, random_episode_start=False), verbose=False)
    assert int(env.episode_length_buf.max()) == 0


def test_exported_file_is_a_stable_baselines3_model():
    from stable_baselines3 import PPO as SB3PPO
    torch.manual_seed(0)
    network = ActorCritic(5, 2).to(DEVICE)
    with torch.no_grad():
        network.actor[-1].weight.mul_(30)
    obs = torch.rand(20, 5) * 2 - 1
    with tempfile.TemporaryDirectory() as folder:
        path = checkpoint.export_sb3_zip(network, os.path.join(folder, "model"), action_low=-0.5, action_high=0.5)
        model = SB3PPO.load(path, device="cpu")
        actions, _ = model.predict(obs.numpy(), deterministic=True)
    with torch.no_grad():
        mean = network(obs.to(DEVICE))[0].clamp(-0.5, 0.5)
    assert close(actions, mean, 1e-4), "predict() clips the mean action to the action space"


def test_run_folder_keeps_weights_and_optimizer_state():
    for algo in ("multippo", "multiacktr"):
        with tempfile.TemporaryDirectory() as folder:
            settings = dict(env_settings=dict(stages=2, dim=1, random=False), num_envs=64)
            runner = train_toy(algo, 64 * 24 * 3, log_dir=folder, **settings)
            assert sorted(os.listdir(folder)) == ["progress.jsonl", "stage0", "stage1", "train_gpu.json"] or \
                sorted(os.listdir(folder)) == ["stage0", "stage1", "train_gpu.json"]
            other = OnPolicyRunner(ToyChainEnv(64, device=DEVICE, stages=2, dim=1, random=False),
                                   make_config(algo, seed=99, log_interval=0), verbose=False)
            assert not close(parameters_of(other.policy), parameters_of(runner.policy))
            other.load(folder)
            assert torch.equal(parameters_of(other.policy), parameters_of(runner.policy)), algo
            for a, b in zip(runner.algorithm.algorithms, other.algorithm.algorithms):
                state_a, state_b = a.optimizer.state_dict()["state"], b.optimizer.state_dict()["state"]
                assert state_a.keys() == state_b.keys() and len(state_a) > 0
                for index in state_a:
                    for name, value in state_a[index].items():
                        if torch.is_tensor(value):
                            assert torch.equal(value, state_b[index][name]), (algo, name)
            network, _, extra = checkpoint.load_network(os.path.join(folder, "stage1", "model.pt"), device=DEVICE)
            assert torch.equal(parameters_of(network), parameters_of(runner.policy.networks[1]))
            assert extra["network"] == "stage1" and extra["steps"] == runner.total_steps


# ---- evaluation and learning ---------------------------------------------------------------------

def test_evaluation_counts_a_fixed_number_of_episodes_per_world():
    policy = MultiPolicy([ActorCritic(2, 1).to(DEVICE)])
    for num_envs, episodes in ((6, 6), (6, 4), (6, 15), (3, 10)):
        env = CountingEnv(num_envs, DEVICE)
        results = evaluate(env, policy, episodes)
        quota = [episodes // num_envs + (w < episodes % num_envs) for w in range(num_envs)]
        lengths = [w % 3 + 2 for w in range(num_envs)]
        assert results["n_eval_episodes"] == episodes
        assert abs(results["mean_steps_num"] - sum(q * l for q, l in zip(quota, lengths)) / episodes) < 1e-5
        assert abs(results["mean_reward"] - results["mean_steps_num"]) < 1e-5, "reward 1 per step"
        successes = sum(q for w, q in enumerate(quota) if w % 2 == 0)
        assert abs(results["success_rate"] - 100 * successes / episodes) < 1e-3
        assert int(env.episode_length_buf.sum()) == 0, "the environment is left reset"


def test_ppo_and_acktr_learn_the_reach_task():
    for algo, steps in (("ppo", 400_000), ("acktr", 500_000)):
        runner = train_toy(algo, steps)
        results = runner.evaluate(200)
        assert results["success_rate"] >= 95, (algo, results)


def test_multippo_and_multiacktr_learn_the_two_stage_task():
    for algo, steps in (("multippo", 400_000), ("multiacktr", 600_000)):
        runner = train_toy(algo, steps, env_settings=dict(stages=2, dim=1, random=False))
        results = runner.evaluate(200)
        assert results["mean_reward"] > 4.5 and results["mean subgoals finished"] >= 95, (algo, results)
        assert results["number of networks"] == 2


def main():
    global DEVICE
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="all", help="cpu, cuda or all (every available one)")
    parser.add_argument("--only", default=None, help="run only the tests whose name contains this text")
    args = parser.parse_args()
    devices = (["cpu"] + (["cuda"] if torch.cuda.is_available() else [])) if args.device == "all" else [args.device]
    tests = [(name, fn) for name, fn in globals().items() if name.startswith("test_") and callable(fn)
             and (args.only is None or args.only in name)]
    failed = 0
    for DEVICE in devices:
        print(f"---- device {DEVICE} ----")
        for name, fn in tests:
            try:
                fn()
                print(f"PASS  {name}")
            except Exception:
                failed += 1
                print(f"FAIL  {name}")
                traceback.print_exc()
    if failed:
        print(f"\n{failed} of {len(tests) * len(devices)} tests failed.")
        sys.exit(1)
    print(f"\nAll tests passed! (devices: {', '.join(devices)})")


if __name__ == "__main__":
    main()
