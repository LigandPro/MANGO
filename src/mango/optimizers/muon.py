import torch
import torch.distributed as dist


# Import our local modules
from mango.train.modded_gpt import polar_express, polar_express_eager
from mango.train.triton_accelerators import HAS_TRITON



class SimplifiedNorMuon(torch.optim.Optimizer):
    """
    Simplified NorMuon optimizer for single-GPU training.
    Maintains the core orthogonalization logic without distributed complexity.
    """

    def __init__(
        self,
        params,
        lr: float = 0.03,
        weight_decay: float = 0.01,
        momentum: float = 0.95,
        beta2: float = 0.95,
        use_compiled_polar: bool = False,
    ):
        defaults = dict(
            lr=lr, weight_decay=weight_decay, momentum=momentum, beta2=beta2
        )
        super().__init__(params, defaults)
        self.use_compiled_polar = use_compiled_polar

    @torch.no_grad()
    def step(self, closure=None):
        """
        Performs a single optimization step.

        Args:
            closure: A closure that reevaluates the model and returns the loss (optional, unused)
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue

                grad = p.grad

                state = self.state[p]

                # Initialize state
                if len(state) == 0:
                    state["momentum_buffer"] = torch.zeros_like(grad)
                    if p.ndim >= 2:
                        if p.shape[-2] >= p.shape[-1]:
                            state["second_momentum_buffer"] = torch.zeros_like(
                                grad[..., :, :1]
                            )
                        else:
                            state["second_momentum_buffer"] = torch.zeros_like(
                                grad[..., :1, :]
                            )

                momentum_buffer = state["momentum_buffer"]

                # Apply momentum
                momentum_buffer.lerp_(grad, 1 - group["momentum"])
                updated_grad = grad.lerp_(momentum_buffer, group["momentum"])

                # For 2D parameters, apply polar express orthogonalization
                if p.ndim >= 2 and p.shape[-2] > 1 and p.shape[-1] > 1:
                    compiled = (
                        self.use_compiled_polar and updated_grad.is_cuda and HAS_TRITON
                        and not (dist.is_available() and dist.is_initialized())
                    )
                    polar_fn = polar_express if compiled else polar_express_eager
                    v = polar_fn(updated_grad.unsqueeze(0)).squeeze(0)

                    # Apply second momentum (variance estimator)
                    second_momentum_buffer = state["second_momentum_buffer"]
                    v_mean = v.square().mean(
                        dim=-1 if p.shape[-2] >= p.shape[-1] else -2, keepdim=True
                    )
                    second_momentum_buffer.lerp_(
                        v_mean.to(dtype=p.dtype), 1 - group["beta2"]
                    )
                    step_size = second_momentum_buffer.clamp_min(1e-10).rsqrt_()

                    v_norm = v.norm(dim=(-2, -1), keepdim=True)
                    v = v * step_size
                    v_norm_new = v.norm(dim=(-2, -1), keepdim=True)
                    v = v * (v_norm / v_norm_new.clamp_min_(1e-10))
                else:
                    # For 1D parameters, just use normalized gradient
                    v = updated_grad / (updated_grad.norm() + 1e-10)

                # Get learning rate and weight decay
                lr = group["lr"] * getattr(p, "lr_mul", 1.0)
                wd = group["weight_decay"] * getattr(p, "wd_mul", 1.0)

                # Apply weight decay and update
                p.mul_(1 - lr * wd)
                p.add_(v, alpha=-lr)
        return loss
