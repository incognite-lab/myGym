"""
K-FAC optimizer (Kronecker-factored approximate curvature), the optimizer of ACKTR
(Wu et al. 2017, https://arxiv.org/abs/1708.05144), for training on a GPU.

The update rule is the one of stable_baselines_mygym/kfac.py (see there for the derivation and
the differences from other implementations); unittest/test_gpu_algos.py checks that both give the
same step. What this version changes for large batches on a GPU:

  * step() never copies a number to the host: the trust-region scale stays a tensor and a
    non-finite update is skipped with torch.where;
  * the eigendecompositions of all layers run as a few batched calls, by default on the CPU in
    float64 (the factors are at most a few hundred rows wide; cuSOLVER is slower at that size);
  * `kfac_update` > 1 reuses the eigendecompositions for several steps.

    natural gradient of every linear layer   V = G^-1 * dL/dW * A^-1
        A = E[a a^T]   second moment of the layer's inputs (with a constant 1 for the bias)
        G = E[g g^T]   second moment of the gradient of a sampled log-likelihood w.r.t. the layer's outputs
    one common scale for all parameters      nu = min(1, sqrt(kl_clip / (lr^2 * sum(V * dL/dW))))
    momentum SGD                             buf = momentum * buf + nu * V;  w -= lr * (1 - momentum) * buf

Use:
    optimizer = KFACOptimizer(model)
    with optimizer.capture():
        output = model(batch)                       # the forward pass the Fisher statistics come from
    optimizer.update_stats(sampled_log_likelihood)  # a mean over that batch
    optimizer.zero_grad(); loss.backward(); optimizer.step()
"""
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
    :param eigh_device: where the eigendecompositions run ("cpu", or None for the model's device)
    """

    def __init__(self, model: nn.Module, lr: float = 0.25, momentum: float = 0.9, stat_decay: float = 0.99,
                 kl_clip: float = 0.001, damping: float = 1e-2, kfac_update: int = 1, param_fisher=None,
                 eigh_device="cpu"):
        if lr < 0 or not 0 <= momentum < 1 or not 0 <= stat_decay < 1 or kl_clip <= 0 or damping <= 0 or kfac_update < 1:
            raise ValueError("KFACOptimizer: invalid hyperparameters")
        parameters = [p for p in model.parameters() if p.requires_grad]
        defaults = dict(lr=lr, momentum=momentum, stat_decay=stat_decay, kl_clip=kl_clip, damping=damping,
                        kfac_update=kfac_update, steps=0)
        super().__init__(parameters, defaults)
        self.eigh_device = eigh_device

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
        self.last_scale = None  # nu of the last step as a tensor (1 = the KL bound was not reached, 0 = skipped)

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

    def _eigendecompose(self, weights) -> None:
        """Eigendecompositions of the factors of the given layers, batched by matrix size."""
        by_size = {}
        for weight in weights:
            for slot, factor in enumerate(self.factors(weight)):
                by_size.setdefault(factor.shape[0], []).append((weight, slot, factor))
        results = {weight: [None] * 4 for weight in weights}
        for entries in by_size.values():
            stack = torch.stack([factor for _, _, factor in entries]).double()
            if self.eigh_device is not None:
                stack = stack.to(self.eigh_device)
            values, vectors = torch.linalg.eigh((stack + stack.transpose(1, 2)) / 2)
            values = values * (values > 1e-6)  # the factors are positive semi-definite
            for i, (weight, slot, _) in enumerate(entries):
                results[weight][2 * slot] = values[i].to(device=weight.device, dtype=weight.dtype)
                results[weight][2 * slot + 1] = vectors[i].to(device=weight.device, dtype=weight.dtype)
        for weight in weights:
            self._eigen[weight] = tuple(results[weight])

    # ---- update ----------------------------------------------------------------------------

    @torch.no_grad()
    def step(self, closure=None):
        """
        One update from the gradients in .grad. With non-finite gradients nothing changes and
        last_scale is 0.
        """
        group = self.param_groups[0]
        lr, momentum, damping = group["lr"], group["momentum"], group["damping"]

        active = [layer for layer in self.layers if layer[1].grad is not None]
        for _, weight, _ in active:
            if "A" not in self.state[weight]:
                raise RuntimeError("KFACOptimizer.step: no statistics yet, call update_stats() before the first step")
        refresh = group["steps"] % group["kfac_update"] == 0
        stale = [weight for _, weight, _ in active if refresh or weight not in self._eigen]
        if stale:
            self._eigendecompose(stale)

        updates = []  # (parameter, natural gradient)
        for module, weight, bias in active:
            d_a, q_a, d_g, q_g = self._eigen[weight]
            gradient = weight.grad
            if bias is not None:
                gradient = torch.cat([gradient, bias.grad.unsqueeze(1)], dim=1)
            natural = q_g @ ((q_g.t() @ gradient @ q_a) / (d_g.unsqueeze(1) * d_a.unsqueeze(0) + damping)) @ q_a.t()
            if bias is not None:
                updates += [(weight, natural[:, :-1]), (bias, natural[:, -1])]
            else:
                updates.append((weight, natural))
        for parameter in self.other_parameters:
            if parameter.grad is not None:
                updates.append((parameter, parameter.grad / (self.param_fisher.get(parameter, 1.0) + damping)))
        if not updates:
            return

        # Trust region: lr^2 * (update . gradient) approximates twice the KL divergence of the step
        vg_sum = torch.stack([(update * parameter.grad).sum() for parameter, update in updates]).sum() * lr * lr
        finite = torch.isfinite(vg_sum)
        positive = finite & (vg_sum > 0)
        scale = torch.where(positive, torch.sqrt(group["kl_clip"] / vg_sum.clamp(min=1e-30)).clamp(max=1.0),
                            torch.ones_like(vg_sum))
        self.last_scale = torch.where(finite, scale, torch.zeros_like(scale))

        for parameter, update in updates:
            state = self.state[parameter]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(parameter)
            buffer = state["momentum_buffer"]
            new_buffer = torch.where(finite, momentum * buffer + scale * update, buffer)
            buffer.copy_(new_buffer)
            parameter.add_(torch.where(finite, new_buffer, torch.zeros_like(new_buffer)), alpha=-lr * (1 - momentum))
        group["steps"] += 1

    def load_state_dict(self, state_dict) -> None:
        super().load_state_dict(state_dict)
        self._eigen = {}  # recomputed from the loaded statistics at the next step
