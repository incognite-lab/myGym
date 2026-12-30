"""
PPO (clipped surrogate) for one network. The update follows Stable-Baselines3 and rsl_rl, which
differ only in settings; both sets are available as presets:

    "sb3"       the settings myGym trains with today (few worlds, long rollouts)
    "parallel"  rsl_rl's settings for thousands of worlds (short rollouts, learning rate adapted
                to keep the KL divergence of an update near a target)
"""
import torch
from torch import nn

from myGym.gpu.networks import ActorCritic

PPO_PRESETS = {
    "sb3": dict(num_steps=1024, num_epochs=10, batch_size=64, num_mini_batches=None, learning_rate=3e-4,
                schedule="fixed", clip_range=0.2, value_coef=0.5, entropy_coef=0.0, max_grad_norm=0.5,
                clip_value_loss=False, advantage_norm="minibatch", adam_eps=1e-5),
    "parallel": dict(num_steps=24, num_epochs=5, batch_size=None, num_mini_batches=4, learning_rate=1e-3,
                     schedule="adaptive", desired_kl=0.01, clip_range=0.2, value_coef=1.0, entropy_coef=0.01,
                     max_grad_norm=1.0, clip_value_loss=True, advantage_norm="batch", adam_eps=1e-8),
}


class PPO:
    """
    :param actor_critic: the network to train
    :param num_epochs: passes over the batch per update
    :param batch_size: size of a mini-batch; or
    :param num_mini_batches: number of mini-batches the batch is split into (used if batch_size is None)
    :param learning_rate: (initial) learning rate of Adam
    :param schedule: "fixed", "linear" (falls to 0 over the training) or "adaptive" (kept near desired_kl)
    :param desired_kl: target KL divergence between the policy before and after a mini-batch step
    :param clip_range: clipping of the probability ratio
    :param value_coef, entropy_coef: weights of the value loss and of the entropy bonus
    :param max_grad_norm: gradient clipping (None for none)
    :param clip_value_loss: clip the change of the value prediction to clip_range (rsl_rl)
    :param advantage_norm: "batch" (whole batch), "minibatch" (each mini-batch, as SB3) or "none"
    """
    name = "ppo"

    def __init__(self, actor_critic: ActorCritic, num_epochs=5, batch_size=None, num_mini_batches=4,
                 learning_rate=1e-3, schedule="adaptive", desired_kl=0.01, clip_range=0.2, value_coef=1.0,
                 entropy_coef=0.01, max_grad_norm=1.0, clip_value_loss=True, advantage_norm="batch",
                 adam_eps=1e-8, min_lr=1e-5, max_lr=1e-2, **unused):
        if schedule not in ("fixed", "linear", "adaptive") or advantage_norm not in ("batch", "minibatch", "none"):
            raise ValueError("PPO: unknown schedule or advantage_norm")
        self.actor_critic = actor_critic
        self.num_epochs, self.batch_size, self.num_mini_batches = num_epochs, batch_size, num_mini_batches
        self.initial_lr = self.learning_rate = learning_rate
        self.schedule, self.desired_kl, self.min_lr, self.max_lr = schedule, desired_kl, min_lr, max_lr
        self.clip_range, self.value_coef, self.entropy_coef = clip_range, value_coef, entropy_coef
        self.max_grad_norm, self.clip_value_loss, self.advantage_norm = max_grad_norm, clip_value_loss, advantage_norm
        self.optimizer = torch.optim.Adam(actor_critic.parameters(), lr=learning_rate, eps=adam_eps)

    def loss(self, batch: dict, advantages: torch.Tensor):
        """PPO loss of a mini-batch; also returns its parts and the new distribution."""
        value, log_prob, entropy, mean, std = self.actor_critic.evaluate(batch["obs"], batch["actions"])
        ratio = torch.exp(log_prob - batch["log_probs"])
        policy_loss = -torch.min(advantages * ratio,
                                 advantages * ratio.clamp(1 - self.clip_range, 1 + self.clip_range)).mean()
        if self.clip_value_loss:
            clipped = batch["values"] + (value - batch["values"]).clamp(-self.clip_range, self.clip_range)
            value_loss = torch.max((value - batch["returns"]) ** 2, (clipped - batch["returns"]) ** 2).mean()
        else:
            value_loss = ((batch["returns"] - value) ** 2).mean()
        entropy = entropy.mean()
        loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy
        return loss, policy_loss, value_loss, entropy, mean, std

    def _set_lr(self, lr: float) -> None:
        self.learning_rate = lr
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def update(self, batch: dict, progress_remaining: float = 1.0) -> dict:
        """
        Train on a batch of this network's transitions.

        :param batch: flat tensors "obs", "actions", "log_probs", "values", "returns", "advantages",
            "means", "stds" (the last two: the action distribution at collection time)
        :param progress_remaining: 1 at the start of the training, 0 at its end
        """
        n = batch["obs"].shape[0]
        if self.schedule == "linear":
            self._set_lr(self.initial_lr * progress_remaining)
        advantages_all = batch["advantages"]
        if self.advantage_norm == "batch" and n > 1:
            advantages_all = (advantages_all - advantages_all.mean()) / (advantages_all.std() + 1e-8)
        device = advantages_all.device
        totals = torch.zeros(4, device=device)  # policy loss, value loss, entropy, KL
        steps = 0
        for _ in range(self.num_epochs):
            permutation = torch.randperm(n, device=device)
            if self.batch_size is not None:
                chunks = permutation.split(self.batch_size)
            else:
                chunks = permutation.tensor_split(min(self.num_mini_batches, n))
            for index in chunks:
                if index.numel() < 2:
                    continue
                mini = {name: tensor[index] for name, tensor in batch.items()}
                advantages = advantages_all[index]
                if self.advantage_norm == "minibatch":
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
                loss, policy_loss, value_loss, entropy, mean, std = self.loss(mini, advantages)
                with torch.no_grad():
                    kl = (torch.log(std / mini["stds"] + 1e-5)
                          + (mini["stds"] ** 2 + (mini["means"] - mean) ** 2) / (2 * std ** 2) - 0.5).sum(-1).mean()
                if self.schedule == "adaptive":
                    kl_now = kl.item()
                    if kl_now > 2 * self.desired_kl:
                        self._set_lr(max(self.min_lr, self.learning_rate / 1.5))
                    elif 0 < kl_now < self.desired_kl / 2:
                        self._set_lr(min(self.max_lr, self.learning_rate * 1.5))
                self.optimizer.zero_grad()
                loss.backward()
                if self.max_grad_norm is not None:
                    nn.utils.clip_grad_norm_(self.actor_critic.parameters(), self.max_grad_norm)
                self.optimizer.step()
                totals += torch.stack([policy_loss.detach(), value_loss.detach(), entropy.detach(), kl])
                steps += 1
        totals = totals / max(steps, 1)
        return {"policy_loss": totals[0], "value_loss": totals[1], "entropy": totals[2], "kl": totals[3],
                "learning_rate": self.learning_rate, "samples": n}
