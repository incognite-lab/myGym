"""
K-FAC optimizer (Kronecker-factored approximate curvature) for PyTorch, the optimizer of ACKTR
(Wu et al. 2017, https://arxiv.org/abs/1708.05144).

Stable-Baselines3 has neither ACKTR nor K-FAC. This file replaces the TensorFlow optimizer
(stable_baselines.acktr.kfac) that myGym's MultiACKTR used before the move to Stable-Baselines3.
The update rule is the one of that optimizer and of its PyTorch port in
https://github.com/ikostrikov/pytorch-a2c-ppo-acktr-gail (MIT licence):

    natural gradient of every linear layer   V = G^-1 * dL/dW * A^-1
        A = E[a a^T]   second moment of the layer's inputs
        G = E[g g^T]   second moment of the gradient of a sampled log-likelihood w.r.t. the layer's outputs
    one common scale for all parameters      nu = min(1, sqrt(kl_clip / (lr^2 * sum(V * dL/dW))))
    momentum SGD                             buf = momentum * buf + nu * V;  w -= lr * (1 - momentum) * buf

What is done differently from the PyTorch port:
  * layers keep their bias: the input gets a constant 1 appended (homogeneous coordinates, as in the
    TensorFlow version), so the policies of Stable-Baselines3 can be used as they are;
  * parameters that belong to no linear layer (the log_std of a Gaussian policy) are divided by a
    Fisher value given in `param_fisher` (1 when not given, i.e. the plain gradient);
  * the layer outputs' gradients are taken with torch.autograd.grad from tensors recorded during one
    forward pass (see `capture`), so nothing is added to backward passes of the model;
  * the running averages of A and G are bias-corrected instead of initialised with the first batch;
  * all statistics live in the optimizer's state, so state_dict()/load_state_dict() keep them.

Use:
    optimizer = KFACOptimizer(model)
    with optimizer.capture():
        output = model(batch)                       # the forward pass that the losses below are built on
    optimizer.update_stats(sampled_log_likelihood)  # a mean over the batch
    optimizer.zero_grad(); loss.backward(); optimizer.step()
"""
import math
from contextlib import contextmanager

import torch
from torch import nn
from torch.optim import Optimizer


class KFACOptimizer(Optimizer):
    """
    :param model: the network; its nn.Linear layers get Kronecker-factored curvature
    :param lr: learning rate (0.25 in ACKTR; the KL clipping is what usually sets the step)
    :param momentum: momentum of the SGD step
    :param stat_decay: decay of the running averages of A and G
    :param kl_clip: bound of the (approximate) KL divergence of one update
    :param damping: added to the eigenvalues of the curvature before it is inverted
    :param kfac_update: recompute the eigendecompositions every kfac_update steps
    :param param_fisher: {parameter: Fisher value} for parameters outside linear layers
    """

    def __init__(self, model: nn.Module, lr: float = 0.25, momentum: float = 0.9, stat_decay: float = 0.99,
                 kl_clip: float = 0.001, damping: float = 1e-2, kfac_update: int = 1, param_fisher=None):
        if lr < 0 or not 0 <= momentum < 1 or not 0 <= stat_decay < 1 or kl_clip <= 0 or damping <= 0 or kfac_update < 1:
            raise ValueError("KFACOptimizer: invalid hyperparameters")
        parameters = [p for p in model.parameters() if p.requires_grad]
        defaults = dict(lr=lr, momentum=momentum, stat_decay=stat_decay, kl_clip=kl_clip, damping=damping,
                        kfac_update=kfac_update, steps=0)
        super().__init__(parameters, defaults)

        # Linear layers: (module, weight, bias or None). Their statistics are stored under the weight.
        self.layers = []
        layer_parameters = set()
        for module in model.modules():
            if isinstance(module, nn.Linear) and module.weight.requires_grad:
                bias = module.bias if module.bias is not None and module.bias.requires_grad else None
                self.layers.append((module, module.weight, bias))
                layer_parameters.add(id(module.weight))
                if bias is not None:
                    layer_parameters.add(id(bias))
                module.register_forward_hook(self._record)
        # Everything else is updated with its gradient divided by a given Fisher value
        self.other_parameters = [p for p in parameters if id(p) not in layer_parameters]
        self.param_fisher = {p: float(value) for p, value in (param_fisher or {}).items()}

        self._capturing = False
        self._captured = {}   # module -> (input, output) of the captured forward pass
        self._eigen = {}      # weight -> (d_A, Q_A, d_G, Q_G), recomputed from the statistics
        self.last_scale = float("nan")  # nu of the last step (1 = the KL bound was not reached)

    # ---- statistics ------------------------------------------------------------------------

    def _record(self, module, inputs, output):
        if self._capturing:
            self._captured[module] = (inputs[0], output)

    @contextmanager
    def capture(self):
        """Record the inputs and outputs of the linear layers during the forward pass made inside."""
        self._captured = {}
        self._capturing = True
        try:
            yield
        finally:
            self._capturing = False

    @torch.no_grad()
    def update_stats(self, sampled_loss: torch.Tensor) -> None:
        """
        Update the running averages of A and G from the captured forward pass.

        :param sampled_loss: mean over the batch of the log-likelihood of outputs sampled from the
            model's own predictive distribution (its gradient is used only for the statistics)
        """
        if not self._captured:
            raise RuntimeError("KFACOptimizer.update_stats: run the forward pass inside capture() first")
        layers = [layer for layer in self.layers if layer[0] in self._captured]
        outputs = [self._captured[module][1] for module, _, _ in layers]
        with torch.enable_grad():
            gradients = torch.autograd.grad(sampled_loss, outputs, retain_graph=True, allow_unused=True)
        decay = self.param_groups[0]["stat_decay"]
        for (module, weight, bias), gradient in zip(layers, gradients):
            if gradient is None:  # the loss does not depend on this layer
                continue
            inputs = self._captured[module][0].detach().reshape(-1, weight.shape[1])
            batch = inputs.shape[0]
            if bias is not None:
                inputs = torch.cat([inputs, inputs.new_ones(batch, 1)], dim=1)
            # the loss is a mean over the batch: times batch gives the gradient of each sample
            gradient = gradient.reshape(-1, weight.shape[0]) * batch
            state = self.state[weight]
            if "A" not in state:
                state["A"] = torch.zeros(inputs.shape[1], inputs.shape[1], dtype=weight.dtype, device=weight.device)
                state["G"] = torch.zeros(weight.shape[0], weight.shape[0], dtype=weight.dtype, device=weight.device)
                state["stat_steps"] = 0
            state["A"].mul_(decay).add_(inputs.t() @ inputs, alpha=(1 - decay) / batch)
            state["G"].mul_(decay).add_(gradient.t() @ gradient, alpha=(1 - decay) / batch)
            state["stat_steps"] += 1
        self._captured = {}

    def factors(self, weight):
        """Bias-corrected running averages (A, G) of the layer with this weight."""
        state = self.state[weight]
        correction = 1 - self.param_groups[0]["stat_decay"] ** state["stat_steps"]
        return state["A"] / correction, state["G"] / correction

    def _eigendecompose(self, weight):
        result = []
        for factor in self.factors(weight):
            factor = factor.double()
            values, vectors = torch.linalg.eigh((factor + factor.t()) / 2)
            values = values * (values > 1e-6)  # the factors are positive semi-definite
            result += [values.to(weight.dtype), vectors.to(weight.dtype)]
        self._eigen[weight] = tuple(result)

    # ---- update ----------------------------------------------------------------------------

    @torch.no_grad()
    def step(self, closure=None):
        """One update from the gradients in .grad. Returns False if it was skipped (non-finite gradients)."""
        group = self.param_groups[0]
        lr, momentum, damping = group["lr"], group["momentum"], group["damping"]

        updates = {}
        for module, weight, bias in self.layers:
            if weight.grad is None:
                continue
            if "A" not in self.state[weight]:
                raise RuntimeError("KFACOptimizer.step: no statistics yet, call update_stats() before the first step")
            if weight not in self._eigen or group["steps"] % group["kfac_update"] == 0:
                self._eigendecompose(weight)
            d_a, q_a, d_g, q_g = self._eigen[weight]
            gradient = weight.grad
            if bias is not None:
                gradient = torch.cat([gradient, bias.grad.unsqueeze(1)], dim=1)
            natural = q_g @ ((q_g.t() @ gradient @ q_a) / (d_g.unsqueeze(1) * d_a.unsqueeze(0) + damping)) @ q_a.t()
            if bias is not None:
                updates[weight], updates[bias] = natural[:, :-1], natural[:, -1]
            else:
                updates[weight] = natural
        for parameter in self.other_parameters:
            if parameter.grad is not None:
                updates[parameter] = parameter.grad / (self.param_fisher.get(parameter, 1.0) + damping)

        # Trust region: lr^2 * (update . gradient) approximates twice the KL divergence of the step
        vg_sum = sum(float((update * parameter.grad).sum()) for parameter, update in updates.items()) * lr * lr
        if not math.isfinite(vg_sum):
            self.last_scale = float("nan")
            return False
        scale = min(1.0, math.sqrt(group["kl_clip"] / vg_sum)) if vg_sum > 0 else 1.0
        self.last_scale = scale

        for parameter, update in updates.items():
            state = self.state[parameter]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(parameter)
            buffer = state["momentum_buffer"]
            buffer.mul_(momentum).add_(update, alpha=scale)
            parameter.add_(buffer, alpha=-lr * (1 - momentum))
        group["steps"] += 1
        return True

    def load_state_dict(self, state_dict) -> None:
        super().load_state_dict(state_dict)
        self._eigen = {}  # recomputed from the loaded statistics at the next step
