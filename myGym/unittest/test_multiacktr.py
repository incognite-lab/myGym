#!/usr/bin/env python3
"""
Tests of MultiACKTR (stable_baselines_mygym/multi_acktr_SB3.py) and of its K-FAC optimizer
(stable_baselines_mygym/kfac.py): the natural gradient against an explicit solve, the Fisher
statistics against per-sample gradients, the trust region, saving and loading, and learning of
a two-network chain on a small task. No simulator is started; the file runs in about a minute.

Usage (from myGym/myGym):
    python unittest/test_multiacktr.py
"""

import json
import os
import sys
import tempfile
import traceback
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import torch as th
from gymnasium import spaces
from torch import nn

# multi_ppo_SB3 imports stable_baselines_mygym as a top-level package: put myGym/myGym on the path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from myGym.stable_baselines_mygym.kfac import KFACOptimizer
from myGym.stable_baselines_mygym.multi_acktr_SB3 import LinearDecay, MultiACKTRSB3
from myGym.stable_baselines_mygym.multi_ppo_SB3 import MultiPPOSB3


# ---- K-FAC optimizer ---------------------------------------------------------------------------

def small_problem(seed=0, batch=64, inputs=3, outputs=2):
    """A linear layer with bias, a batch, a loss and a 'sampled log-likelihood' for the statistics."""
    th.manual_seed(seed)
    layer = nn.Linear(inputs, outputs)
    x = th.randn(batch, inputs) + 0.5
    target = th.randn(batch, outputs)
    return layer, x, target


def gather(optimizer, layer, x, target):
    """Forward pass, statistics from a Gaussian log-likelihood of sampled outputs, gradients of the loss."""
    with optimizer.capture():
        output = layer(x)
    sampled = (output + th.randn_like(output)).detach()
    optimizer.update_stats(-0.5 * (output - sampled).pow(2).sum(dim=1).mean())
    optimizer.zero_grad()
    (output - target).pow(2).sum(dim=1).mean().backward()
    return output


def test_statistics_are_second_moments_of_inputs_and_of_per_sample_gradients():
    layer, x, _ = small_problem()
    optimizer = KFACOptimizer(layer)
    with optimizer.capture():
        output = layer(x)
    sampled = (output + th.randn_like(output)).detach()
    log_likelihoods = -0.5 * (output - sampled).pow(2).sum(dim=1)
    optimizer.update_stats(log_likelihoods.mean())
    factor_a, factor_g = optimizer.factors(layer.weight)

    with_one = th.cat([x, th.ones(len(x), 1)], dim=1)
    assert th.allclose(factor_a, with_one.t() @ with_one / len(x), atol=1e-5), "A is not E[a a^T] with a 1 appended"
    per_sample = th.stack([th.autograd.grad(log_likelihoods[n], output, retain_graph=True)[0][n] for n in range(len(x))])
    assert th.allclose(factor_g, per_sample.t() @ per_sample / len(x), atol=1e-5), "G is not E[g g^T] of the samples"


def test_natural_gradient_equals_explicit_solve_with_the_kronecker_product():
    layer, x, target = small_problem(seed=1)
    damping = 0.01
    # lr 1, no momentum, a KL bound that is never reached: the step is minus the natural gradient
    optimizer = KFACOptimizer(layer, lr=1.0, momentum=0.0, kl_clip=1e9, damping=damping)
    gather(optimizer, layer, x, target)
    before = th.cat([layer.weight.detach().clone(), layer.bias.detach().clone().unsqueeze(1)], dim=1)
    gradient = th.cat([layer.weight.grad, layer.bias.grad.unsqueeze(1)], dim=1)
    factor_a, factor_g = optimizer.factors(layer.weight)
    assert optimizer.step()
    after = th.cat([layer.weight.detach(), layer.bias.detach().unsqueeze(1)], dim=1)

    # Row-major vec of an (outputs x inputs+1) matrix: the Fisher block is kron(G, A)
    fisher = th.kron(factor_g.double(), factor_a.double()) + damping * th.eye(gradient.numel(), dtype=th.float64)
    expected = th.linalg.solve(fisher, gradient.double().reshape(-1)).reshape(gradient.shape)
    assert optimizer.last_scale == 1.0
    assert th.allclose((before - after).double(), expected, rtol=1e-3, atol=1e-5), "step is not (kron(G, A) + damping)^-1 gradient"


def test_trust_region_bounds_the_step():
    layer, x, target = small_problem(seed=2)
    lr, kl_clip, damping = 0.25, 1e-3, 0.01
    optimizer = KFACOptimizer(layer, lr=lr, momentum=0.0, kl_clip=kl_clip, damping=damping)
    gather(optimizer, layer, x, target)
    before = th.cat([layer.weight.detach().clone(), layer.bias.detach().clone().unsqueeze(1)], dim=1)
    factor_a, factor_g = optimizer.factors(layer.weight)
    optimizer.step()
    change = (th.cat([layer.weight.detach(), layer.bias.detach().unsqueeze(1)], dim=1) - before).double().reshape(-1)
    fisher = th.kron(factor_g.double(), factor_a.double()) + damping * th.eye(len(change), dtype=th.float64)
    assert optimizer.last_scale < 1.0, "this problem should reach the KL bound"
    quadratic = float(change @ fisher @ change)
    assert abs(quadratic - kl_clip) < 0.02 * kl_clip, f"step has change^T F change = {quadratic}, expected {kl_clip}"


def test_parameters_outside_layers_use_the_given_fisher_value():
    class WithFreeParameter(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = nn.Linear(2, 1)
            self.free = nn.Parameter(th.tensor([0.3, -0.2]))

        def forward(self, x):
            return self.layer(x) + self.free.sum()

    th.manual_seed(3)
    model = WithFreeParameter()
    x, damping = th.randn(32, 2), 0.01
    optimizer = KFACOptimizer(model, lr=1.0, momentum=0.0, kl_clip=1e9, damping=damping, param_fisher={model.free: 2.0})
    assert [id(p) for p in optimizer.other_parameters] == [id(model.free)]
    with optimizer.capture():
        output = model(x)
    optimizer.update_stats(output.mean())
    optimizer.zero_grad()
    output.pow(2).mean().backward()
    before, gradient = model.free.detach().clone(), model.free.grad.clone()
    optimizer.step()
    assert th.allclose(before - model.free.detach(), gradient / (2.0 + damping), atol=1e-6)


def test_fisher_of_gaussian_log_std_is_two():
    """The value MultiACKTR gives to K-FAC for the log_std of a Stable-Baselines3 Gaussian policy."""
    from stable_baselines3.common.distributions import DiagGaussianDistribution
    th.manual_seed(4)
    distribution = DiagGaussianDistribution(3)
    log_std = th.tensor([-0.7, 0.0, 0.4], requires_grad=True)
    mean = th.randn(200_000, 3)
    distribution.proba_distribution(mean, log_std)
    actions = distribution.sample().detach()
    # d log p / d log_std of every sample: z^2 - 1; the same through autograd for the batch mean
    z = (actions - mean) / log_std.detach().exp()
    scores = z.pow(2) - 1
    automatic = th.autograd.grad(distribution.log_prob(actions).mean(), log_std)[0]
    assert th.allclose(automatic, scores.mean(dim=0), atol=1e-4)
    fisher = scores.t() @ scores / len(scores)
    assert th.allclose(fisher, 2 * th.eye(3), atol=0.05), f"Fisher of log_std is not 2*I:\n{fisher}"


def test_optimizer_state_survives_saving():
    def run(reload):
        layer, x, target = small_problem(seed=5)
        optimizer = KFACOptimizer(layer)
        for _ in range(3):
            th.manual_seed(10)
            gather(optimizer, layer, x, target)
            optimizer.step()
        if reload:
            with tempfile.TemporaryDirectory() as folder:
                th.save({"layer": layer.state_dict(), "optimizer": optimizer.state_dict()}, os.path.join(folder, "state.pt"))
                stored = th.load(os.path.join(folder, "state.pt"), weights_only=True)
            layer = nn.Linear(3, 2)
            optimizer = KFACOptimizer(layer)
            layer.load_state_dict(stored["layer"])
            optimizer.load_state_dict(stored["optimizer"])
            assert optimizer.param_groups[0]["steps"] == 3 and optimizer.state[layer.weight]["stat_steps"] == 3
        for _ in range(2):
            th.manual_seed(11)
            gather(optimizer, layer, x, target)
            optimizer.step()
        return layer.weight.detach().clone()

    assert th.allclose(run(reload=False), run(reload=True), atol=1e-6), "training continues differently after a reload"


def test_non_finite_gradients_change_nothing():
    layer, x, target = small_problem(seed=6)
    optimizer = KFACOptimizer(layer)
    gather(optimizer, layer, x, target)
    layer.weight.grad[0, 0] = float("nan")
    before = layer.weight.detach().clone()
    assert optimizer.step() is False
    assert th.equal(before, layer.weight.detach()) and optimizer.param_groups[0]["steps"] == 0


# ---- MultiACKTR --------------------------------------------------------------------------------

class TwoStageEnv(gym.Env):
    """
    A point on a line: network 0 ("go") must bring it from 0 to +1, then network 1 ("back") to -1.
    Reward: progress towards the current target and 1 for each finished stage (5 in the best case).
    It has the `reward` object with network_names and current_network that the multi-network
    algorithms read from a myGym environment.
    """

    def __init__(self, max_steps=100):
        self.observation_space = spaces.Box(-5, 5, (2,), np.float32)
        self.action_space = spaces.Box(-1, 1, (1,), np.float32)
        self.reward = SimpleNamespace(network_names=["go", "back"], num_networks=2, current_network=0)
        self.max_steps = max_steps

    def _observation(self):
        return np.array([self.x, self.target], dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.x, self.target, self.steps = float(self.np_random.uniform(-0.2, 0.2)), 1.0, 0
        self.reward.current_network = 0
        return self._observation(), {}

    def step(self, action):
        before = abs(self.x - self.target)
        self.x = float(np.clip(self.x + 0.1 * float(np.clip(action[0], -1, 1)), -5, 5))
        self.steps += 1
        reward, terminated = before - abs(self.x - self.target), False
        if abs(self.x - self.target) < 0.1:
            reward += 1.0
            if self.reward.current_network == 0:
                self.reward.current_network, self.target = 1, -1.0
            else:
                terminated = True
        return self._observation(), reward, terminated, self.steps >= self.max_steps, {}


def make_model(folder, cls=MultiACKTRSB3, seed=1, **settings):
    settings = {"n_steps": 128, "n_models": 2, "tensorboard_log": folder, "device": "cpu", "seed": seed, **settings}
    return cls("MlpPolicy", TwoStageEnv(), **settings)


def mean_return(model):
    return float(np.mean([episode["r"] for episode in model.ep_info_buffer]))


def weights(model):
    return [th.cat([p.detach().flatten() for p in sub.policy.parameters()]).clone() for sub in model.models]


def test_every_network_has_its_own_kfac_optimizer_and_the_old_defaults():
    with tempfile.TemporaryDirectory() as folder:
        model = make_model(folder)
        optimizers = [sub.policy.optimizer for sub in model.models]
        assert len(optimizers) == 2 and optimizers[0] is not optimizers[1]
        assert all(isinstance(optimizer, KFACOptimizer) for optimizer in optimizers)
        group = optimizers[0].param_groups[0]
        assert (group["lr"], group["momentum"], group["kl_clip"], group["damping"], group["stat_decay"]) == (0.25, 0.9, 0.001, 0.01, 0.99)
        assert (model.ent_coef, model.vf_coef, model.vf_fisher_coef, model.gamma, model.gae_lambda) == (0.01, 0.25, 1.0, 0.99, 0.95)
        policy = model.models[0].policy
        assert optimizers[0].param_fisher == {policy.log_std: 2.0}
        assert len(optimizers[0].layers) == 6, "the two hidden layers and the output layer of actor and critic"
        assert isinstance(model.learning_rate, LinearDecay) and model.lr_schedule(0.5) == 0.125


def test_multiacktr_learns_the_two_stage_task():
    with tempfile.TemporaryDirectory() as folder:
        model = make_model(folder)
        start = weights(model)
        model.learn(total_timesteps=2_560)
        early = mean_return(model)
        model.learn(total_timesteps=28_160, reset_num_timesteps=False)
        late = mean_return(model)
        assert all(not th.equal(a, b) for a, b in zip(start, weights(model))), "a network was never updated"
        assert late > 4.0 and late > early + 1.0, f"mean return went from {early:.2f} to {late:.2f} (best possible: 5)"


def test_frozen_networks_are_not_updated():
    with tempfile.TemporaryDirectory() as folder:
        model = make_model(folder)
        model.frozen_models = {0}
        start = weights(model)
        model.learn(total_timesteps=1_280)
        end = weights(model)
        assert th.equal(start[0], end[0]), "the frozen network changed"
        assert not th.equal(start[1], end[1]), "the free network did not change"


def test_saved_model_is_loaded_with_weights_statistics_and_settings():
    with tempfile.TemporaryDirectory() as folder:
        model = make_model(folder, kfac_clip=0.002)
        model.learn(total_timesteps=1_280)
        with open(os.path.join(folder, "train.json"), "w") as f:
            json.dump({"num_networks": 2}, f)
        model.save(folder, steps=model.num_timesteps, best=True)
        assert all(os.path.isfile(os.path.join(folder, name, "best_model.zip")) for name in ("go", "back"))

        loaded = MultiACKTRSB3.load(folder, env=TwoStageEnv(), device="cpu")
        assert loaded.kfac_clip == 0.002 and isinstance(loaded.learning_rate, LinearDecay)
        for old, new in zip(model.models, loaded.models):
            assert isinstance(new.policy.optimizer, KFACOptimizer)
            assert new.policy.optimizer.param_groups[0]["kl_clip"] == 0.002
            for (name, a), (_, b) in zip(old.policy.state_dict().items(), new.policy.state_dict().items()):
                assert th.equal(a, b), f"weights differ after loading: {name}"
            old_weight, new_weight = old.policy.action_net.weight, new.policy.action_net.weight
            old_state, new_state = old.policy.optimizer.state[old_weight], new.policy.optimizer.state[new_weight]
            assert new_state["stat_steps"] == old_state["stat_steps"] > 0
            assert th.equal(old_state["A"], new_state["A"]) and th.equal(old_state["G"], new_state["G"])
            # each network on its own: which one a model uses depends on the stage its environment is in
            observation = np.array([[0.1, 1.0]], dtype=np.float32)
            assert np.allclose(old.policy.predict(observation, deterministic=True)[0],
                               new.policy.predict(observation, deterministic=True)[0])
        loaded.learn(total_timesteps=256)  # training can go on


def test_multippo_still_works_with_the_submodel_hook():
    with tempfile.TemporaryDirectory() as folder:
        model = make_model(folder, cls=MultiPPOSB3)
        assert all(isinstance(sub.policy.optimizer, th.optim.Adam) for sub in model.models)
        start = weights(model)
        model.learn(total_timesteps=256)
        assert all(not th.equal(a, b) for a, b in zip(start, weights(model)))


def main():
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_") and callable(fn)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception:
            failed += 1
            print(f"FAIL  {name}")
            traceback.print_exc()
    if failed:
        print(f"\n{failed} of {len(tests)} tests failed.")
        sys.exit(1)
    print("\nAll tests passed!")


if __name__ == "__main__":
    main()
