import math
from collections import defaultdict

import torch
from torch import Tensor


class Muon(torch.optim.Muon):
    """torch.optim.Muon that orthogonalizes the updates of the parameters of one shape together, in one batched Newton-Schulz iteration, as the per-parameter loop of torch.optim.Muon costs a kernel launch per operation.

    The update of each parameter is the same as with torch.optim.Muon and adjust_lr_fn
    "match_rms_adamw", the only adjustment supported: Nesterov momentum, orthogonalized in
    bfloat16, scaled by 0.2 times the square root of the larger dimension to the RMS of
    an AdamW update, after decoupled weight decay at the learning rate.
    """

    @torch.no_grad()
    def step(self) -> None:
        """Update all parameters from their gradients."""
        for group in self.param_groups:
            batches = defaultdict(list)
            for parameter in group["params"]:
                state = self.state[parameter]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(parameter)
                batches[parameter.shape].append(
                    (parameter, parameter.grad, state["momentum_buffer"])
                )
            for entries in batches.values():
                parameters, gradients, buffers = map(list, zip(*entries, strict=True))
                torch._foreach_lerp_(buffers, gradients, 1 - group["momentum"])
                updates = torch._foreach_lerp(gradients, buffers, group["momentum"])
                orthogonal = orthogonalize(torch.stack(updates), group)
                rows, columns = parameters[0].shape
                scale = 0.2 * math.sqrt(max(rows, columns))
                torch._foreach_mul_(parameters, 1 - group["lr"] * group["weight_decay"])
                torch._foreach_add_(
                    parameters, list(orthogonal.unbind()), alpha=-group["lr"] * scale
                )


def orthogonalize(updates: Tensor, group: dict[str, object]) -> Tensor:
    """The nearest semi-orthogonal matrices of the `updates` (num_matrices, rows, columns), by the Newton-Schulz iteration of `group` (ns_coefficients, ns_steps, eps) in bfloat16, in the dtype of the updates."""
    x = updates.bfloat16()
    transpose = x.size(-2) > x.size(-1)
    if transpose:
        x = x.transpose(-2, -1)
    x = x / x.norm(dim=(-2, -1), keepdim=True).clamp(min=group["eps"])
    a, b, c = group["ns_coefficients"]
    for _ in range(group["ns_steps"]):
        gram = x @ x.transpose(-2, -1)
        polynomial = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.baddbmm(x, polynomial, x, beta=a)
    if transpose:
        x = x.transpose(-2, -1)
    return x.to(updates.dtype)
