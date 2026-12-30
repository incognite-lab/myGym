"""
ACKTR (actor-critic with a Kronecker-factored trust region, https://arxiv.org/abs/1708.05144) for
one network: one natural-gradient step per rollout on the whole batch. Losses and Fisher
statistics are those of stable_baselines_mygym/multi_acktr_SB3.py.
"""
import torch

from myGym.gpu.kfac import KFACOptimizer
from myGym.gpu.networks import ActorCritic

#: "sb3": the settings of train.py (one world, small batches). "parallel": thousands of worlds. There
#: the batch is so large that consecutive natural gradients point the same way; momentum then adds
#: them up to ten times the step that kl_clip allows, and the policy falls apart after about a
#: hundred updates (measured on the reach task: 0 % success with momentum 0.9, 98 % without).
ACKTR_PRESETS = {
    "sb3": dict(momentum=0.9),
    "parallel": dict(momentum=0.0),
}


class ACKTR:
    """
    :param actor_critic: the network to train
    :param learning_rate: learning rate of the K-FAC optimizer
    :param lr_decay: "linear" (falls to 0 over the training) or "constant"
    :param kl_clip: bound of the KL divergence of one update (the trust region)
    :param momentum, damping, stat_decay, kfac_update: settings of the K-FAC optimizer
    :param value_coef, entropy_coef: weights of the value loss and of the entropy bonus
    :param vf_fisher_coef: weight of the value function in the Fisher matrix
    :param normalize_advantage: standardise the advantages of the batch
    :param fisher_batch: number of transitions the Fisher statistics are taken from
        (None: the whole batch)
    """
    name = "acktr"

    def __init__(self, actor_critic: ActorCritic, learning_rate=0.25, lr_decay="linear", kl_clip=0.001,
                 momentum=0.9, damping=0.01, stat_decay=0.99, kfac_update=1, value_coef=0.25, entropy_coef=0.01,
                 vf_fisher_coef=1.0, normalize_advantage=True, fisher_batch=None, eigh_device="cpu", **unused):
        if lr_decay not in ("linear", "constant"):
            raise ValueError(f"lr_decay must be 'linear' or 'constant', not {lr_decay!r}")
        self.actor_critic = actor_critic
        self.initial_lr = self.learning_rate = learning_rate
        self.lr_decay = lr_decay
        self.value_coef, self.entropy_coef, self.vf_fisher_coef = value_coef, entropy_coef, vf_fisher_coef
        self.normalize_advantage, self.fisher_batch = normalize_advantage, fisher_batch
        # The Fisher information of the log standard deviation of a Gaussian policy is exactly 2
        self.optimizer = KFACOptimizer(actor_critic, lr=learning_rate, momentum=momentum, stat_decay=stat_decay,
                                       kl_clip=kl_clip, damping=damping, kfac_update=kfac_update,
                                       param_fisher={actor_critic.log_std: 2.0}, eigh_device=eigh_device)

    def losses(self, batch: dict):
        """Loss of the batch and the forward pass it is built on (value, log-probability)."""
        value, log_prob, entropy, _, _ = self.actor_critic.evaluate(batch["obs"], batch["actions"])
        advantages = batch["advantages"]
        if self.normalize_advantage and advantages.numel() > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        policy_loss = -(advantages * log_prob).mean()
        value_loss = ((batch["returns"] - value) ** 2).mean()
        entropy = entropy.mean()
        loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy
        return loss, policy_loss, value_loss, entropy, value, log_prob

    def fisher_loss(self, value: torch.Tensor, log_prob: torch.Tensor) -> torch.Tensor:
        """
        Log-likelihood of sampled outputs: the actions were drawn from this policy, the values get
        unit Gaussian noise (Martens & Grosse 2015).
        """
        sampled_value = (value + torch.randn_like(value)).detach()
        return log_prob.mean() - self.vf_fisher_coef * ((value - sampled_value) ** 2).mean()

    def update(self, batch: dict, progress_remaining: float = 1.0) -> dict:
        """One K-FAC step on a batch of this network's transitions (layout as for PPO.update)."""
        n = batch["obs"].shape[0]
        optimizer = self.optimizer
        if self.lr_decay == "linear":
            self.learning_rate = self.initial_lr * progress_remaining
            optimizer.param_groups[0]["lr"] = self.learning_rate

        if self.fisher_batch is not None and n > self.fisher_batch:
            index = torch.randperm(n, device=batch["obs"].device)[:self.fisher_batch]
            with optimizer.capture():
                value, log_prob, _, _, _ = self.actor_critic.evaluate(batch["obs"][index], batch["actions"][index])
            optimizer.update_stats(self.fisher_loss(value, log_prob))
            loss, policy_loss, value_loss, entropy, _, _ = self.losses(batch)
        else:
            with optimizer.capture():
                loss, policy_loss, value_loss, entropy, value, log_prob = self.losses(batch)
            optimizer.update_stats(self.fisher_loss(value, log_prob))

        optimizer.zero_grad()
        # a non-finite loss gives non-finite gradients, and the optimizer then leaves the network as it is
        loss.backward()
        optimizer.step()
        return {"policy_loss": policy_loss.detach(), "value_loss": value_loss.detach(), "entropy": entropy.detach(),
                "kl_scale": optimizer.last_scale, "learning_rate": self.learning_rate, "samples": n}
