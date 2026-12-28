"""
MultiACKTR: ACKTR (actor-critic with a Kronecker-factored trust region, https://arxiv.org/abs/1708.05144)
with one network per subtask, the counterpart of MultiPPO.

It returns the MultiACKTR of the TensorFlow versions of myGym (stable_baselines_mygym/multi_acktr.py,
removed with Stable-Baselines 2) on top of Stable-Baselines3. Everything that concerns the chain of
networks is MultiPPOSB3's: collecting rollouts, choosing the network of a step, the buffer that
sorts the steps by network, prediction, saving and loading. Only the update differs: every network
has its own K-FAC optimizer and gets one natural-gradient step per rollout from the steps it owned.

Train with:  python train.py -cfg configs/AGM.json -a multiacktr
"""
from typing import Any, Dict, Optional, Type, Union

import numpy as np
import torch as th
from gymnasium import spaces
from torch.nn import functional as F

from stable_baselines3.common.distributions import DiagGaussianDistribution
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.type_aliases import GymEnv, Schedule
from stable_baselines3.common.utils import explained_variance

from myGym.stable_baselines_mygym.kfac import KFACOptimizer
from myGym.stable_baselines_mygym.multi_ppo_SB3 import MultiPPOSB3, SubModel


class LinearDecay:
    """Learning rate that falls linearly from `initial` to 0 over the training (as lr_schedule='linear' did)."""

    def __init__(self, initial: float):
        self.initial = float(initial)

    def __call__(self, progress_remaining: float) -> float:
        return progress_remaining * self.initial


class MultiACKTRSB3(MultiPPOSB3):
    """
    :param policy: the policy model to use (MlpPolicy)
    :param env: the environment to learn from
    :param learning_rate: learning rate of the K-FAC optimizer, a number or a function of the
        remaining progress (from 1 to 0)
    :param lr_decay: "linear" lets a numeric learning rate fall to 0 over the training, "constant" keeps it
    :param n_steps: number of steps of each environment per update
    :param n_models: number of networks (subtasks)
    :param gamma: discount factor
    :param gae_lambda: trade-off of bias and variance of the Generalized Advantage Estimator
    :param ent_coef: entropy coefficient of the loss
    :param vf_coef: value function coefficient of the loss
    :param vf_fisher_coef: weight of the value function in the Fisher matrix
    :param kfac_clip: bound of the KL divergence of one update (the trust region)
    :param kfac_update: recompute the eigendecompositions of the Fisher factors every kfac_update updates
    :param kfac_momentum: momentum of the K-FAC optimizer
    :param kfac_damping: damping of the Fisher matrix
    :param kfac_stat_decay: decay of the running averages of the Fisher factors
    :param normalize_advantage: normalize the advantages of each network's batch
    The remaining parameters are those of MultiPPOSB3.
    """

    def __init__(
        self,
        policy: Union[str, Type[ActorCriticPolicy]],
        env: Union[GymEnv, str],
        learning_rate: Union[float, Schedule] = 0.25,
        lr_decay: str = "linear",
        n_steps: int = 1024,
        n_models: int = 1,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        ent_coef: float = 0.01,
        vf_coef: float = 0.25,
        vf_fisher_coef: float = 1.0,
        kfac_clip: float = 0.001,
        kfac_update: int = 1,
        kfac_momentum: float = 0.9,
        kfac_damping: float = 0.01,
        kfac_stat_decay: float = 0.99,
        normalize_advantage: bool = True,
        rollout_buffer_class=None,
        rollout_buffer_kwargs: Optional[Dict[str, Any]] = None,
        stats_window_size: int = 100,
        tensorboard_log: Optional[str] = None,
        policy_kwargs: Optional[Dict[str, Any]] = None,
        verbose: int = 0,
        seed: Optional[int] = None,
        device: Union[th.device, str] = "auto",
        _init_setup_model: bool = True,
    ):
        if lr_decay not in ("linear", "constant"):
            raise ValueError(f"lr_decay must be 'linear' or 'constant', not {lr_decay!r}")
        if lr_decay == "linear" and not callable(learning_rate):
            learning_rate = LinearDecay(learning_rate)
        super().__init__(
            policy,
            env,
            learning_rate=learning_rate,
            n_steps=n_steps,
            n_models=n_models,
            batch_size=n_steps,  # not used: a network's whole share of the rollout is one batch
            n_epochs=1,
            gamma=gamma,
            gae_lambda=gae_lambda,
            normalize_advantage=normalize_advantage,
            ent_coef=ent_coef,
            vf_coef=vf_coef,
            rollout_buffer_class=rollout_buffer_class,
            rollout_buffer_kwargs=rollout_buffer_kwargs,
            stats_window_size=stats_window_size,
            tensorboard_log=tensorboard_log,
            policy_kwargs=policy_kwargs,
            verbose=verbose,
            seed=seed,
            device=device,
            _init_setup_model=False,
        )
        self.lr_decay = lr_decay
        self.vf_fisher_coef = vf_fisher_coef
        self.kfac_clip = kfac_clip
        self.kfac_update = kfac_update
        self.kfac_momentum = kfac_momentum
        self.kfac_damping = kfac_damping
        self.kfac_stat_decay = kfac_stat_decay
        if _init_setup_model:
            self._setup_model()

    def _make_submodel(self, i):
        """A network of the chain with a K-FAC optimizer in place of the policy's Adam."""
        if self.use_sde:
            raise NotImplementedError("MultiACKTR does not support state dependent exploration (use_sde)")
        submodel = SubModel(self, i)
        policy = submodel.policy
        # The Fisher information of the log standard deviation of a Gaussian policy is exactly 2
        param_fisher = {}
        if isinstance(policy.action_dist, DiagGaussianDistribution) and isinstance(getattr(policy, "log_std", None), th.nn.Parameter):
            param_fisher[policy.log_std] = 2.0
        policy.optimizer = KFACOptimizer(
            policy,
            lr=self.lr_schedule(1),
            momentum=self.kfac_momentum,
            stat_decay=self.kfac_stat_decay,
            kl_clip=self.kfac_clip,
            damping=self.kfac_damping,
            kfac_update=self.kfac_update,
            param_fisher=param_fisher,
        )
        return submodel

    def train(self) -> None:
        """
        One K-FAC update of every network from the steps it owned in the gathered rollout.
        Networks without steps and networks listed in frozen_models are left as they are.
        """
        for model in self.models:
            model.policy.set_training_mode(True)
        self._update_learning_rate([model.policy.optimizer for model in self.models])

        entropy_losses, pg_losses, value_losses, scales, losses = [], [], [], [], []
        # The whole rollout at once: the buffer gives one batch per network
        for rollout_data, owner in self.rollout_buffer.get(None):
            batch = len(rollout_data.advantages)
            if batch == 0 or owner in self.frozen_models:
                continue
            policy = self.models[owner].policy
            optimizer = policy.optimizer

            actions = rollout_data.actions
            if isinstance(self.action_space, spaces.Discrete):
                actions = actions.long().flatten()
            with optimizer.capture():
                values, log_prob, entropy = policy.evaluate_actions(rollout_data.observations, actions)
            values = values.flatten()

            advantages = rollout_data.advantages
            if self.normalize_advantage and batch > 1:
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
            policy_loss = -(advantages * log_prob).mean()
            value_loss = F.mse_loss(rollout_data.returns, values)
            entropy_loss = -th.mean(-log_prob) if entropy is None else -th.mean(entropy)
            loss = policy_loss + self.ent_coef * entropy_loss + self.vf_coef * value_loss
            if not th.isfinite(loss):
                if self.verbose >= 1:
                    print(f"MultiACKTR: non-finite loss of network {owner}, update skipped")
                continue

            # Fisher statistics from sampled outputs: the actions were drawn from this policy, the
            # values get unit Gaussian noise (Martens & Grosse 2015; as in the TensorFlow version)
            sampled_values = (values + th.randn_like(values)).detach()
            fisher_loss = log_prob.mean() - self.vf_fisher_coef * (values - sampled_values).pow(2).mean()
            optimizer.update_stats(fisher_loss)

            optimizer.zero_grad()
            loss.backward()
            if optimizer.step():
                scales.append(optimizer.last_scale)
            pg_losses.append(policy_loss.item())
            value_losses.append(value_loss.item())
            entropy_losses.append(entropy_loss.item())
            losses.append(loss.item())
        self._n_updates += 1

        explained_vars = []
        owner_sizes = self.rollout_buffer.owner_sizes
        for i in range(self.models_num):
            first, last = sum(owner_sizes[:i]), sum(owner_sizes[:i + 1])
            if owner_sizes[i] > 1:
                explained_vars.append(explained_variance(self.rollout_buffer.values[first:last].flatten(),
                                                         self.rollout_buffer.returns[first:last].flatten()))
            else:
                explained_vars.append(np.nan)

        if losses:
            self.logger.record("train/entropy_loss", np.mean(entropy_losses))
            self.logger.record("train/policy_gradient_loss", np.mean(pg_losses))
            self.logger.record("train/value_loss", np.mean(value_losses))
            self.logger.record("train/loss", np.mean(losses))
        if scales:
            self.logger.record("train/kl_scale", np.mean(scales))  # below 1: the trust region limited the step
        self.logger.record("train/explained_variances", np.around(explained_vars, 5))
        for i in range(self.models_num):
            policy = self.models[i].policy
            if hasattr(policy, "log_std"):
                self.logger.record("train/std" + str(i), th.exp(policy.log_std).mean().item())
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")

    def learn(self, total_timesteps: int, callback=None, log_interval: int = 1, tb_log_name: str = "MultiACKTR",
              reset_num_timesteps: bool = True, progress_bar: bool = False):
        return super().learn(
            total_timesteps=total_timesteps,
            callback=callback,
            log_interval=log_interval,
            tb_log_name=tb_log_name,
            reset_num_timesteps=reset_num_timesteps,
            progress_bar=progress_bar,
        )
