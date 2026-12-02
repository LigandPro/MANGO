"""
Modded NanoGPT Model Architecture
Extracted and simplified for single-GPU molecular generation tasks.
"""

import math
from dataclasses import dataclass

import torch
import torch._dynamo as dynamo
import torch.nn.functional as F
import torch.utils.checkpoint
from torch import Tensor, nn

try:  # pragma: no cover - import-time availability depends on environment
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - exercised on non-Triton environments
    triton = None
    tl = None

from mango.train.triton_accelerators import (
    HAS_TENSOR_DESCRIPTOR,
    HAS_TRITON,
    FusedLinearReLUSquareFunction,
    FusedSoftcappedCrossEntropy,
    supports_tensor_descriptor,
)

dynamo.config.recompile_limit = 64


# -----------------------------------------------------------------------------
# Custom operators: FP8 matmul by @YouJiacheng


@torch.library.custom_op("nanogpt::mm", mutates_args=())
def mm_op(
    x: Tensor, w: Tensor, x_s: float, w_s: float, grad_s: float
) -> tuple[Tensor, Tensor, Tensor]:
    """FP8 matrix multiplication operation."""

    @torch.compile
    def impl(x: Tensor, w: Tensor):
        assert x.is_contiguous() and w.is_contiguous()
        x_f8 = x.div(x_s).to(torch.float8_e4m3fn)
        w_f8 = w.div(w_s).to(torch.float8_e4m3fn)
        out = torch._scaled_mm(
            x_f8,
            w_f8.T,
            out_dtype=torch.bfloat16,
            scale_a=x.new_tensor(x_s, dtype=torch.float32),
            scale_b=x.new_tensor(w_s, dtype=torch.float32),
            use_fast_accum=True,
        )
        return out, x_f8, w_f8

    return impl(x, w)


@mm_op.register_fake
def _(x: Tensor, w: Tensor, *_):
    assert x.ndim == w.ndim == 2
    assert x.shape[1] == w.shape[1]
    assert x.device == w.device
    assert x.is_contiguous() and w.is_contiguous()
    return x @ w.T, x.to(torch.float8_e4m3fn), w.to(torch.float8_e4m3fn)


@torch.library.custom_op("nanogpt::mm_backward", mutates_args=())
def mm_backward_op(
    g: Tensor, x_f8: Tensor, w_f8: Tensor, x_s: float, w_s: float, grad_s: float
) -> tuple[Tensor, Tensor]:
    """Backward pass for FP8 matrix multiplication."""

    @torch.compile
    def impl(grad: Tensor, x_f8: Tensor, w_f8: Tensor):
        assert grad.is_contiguous()
        x_inv_s = grad.new_tensor(x_s, dtype=torch.float32)
        w_inv_s = grad.new_tensor(w_s, dtype=torch.float32)
        grad_inv_s = grad.new_tensor(grad_s, dtype=torch.float32)
        grad_f8 = grad.div(grad_s).to(torch.float8_e5m2)
        grad_x = torch._scaled_mm(
            grad_f8,
            w_f8.T.contiguous().T,
            out_dtype=torch.bfloat16,
            scale_a=grad_inv_s,
            scale_b=w_inv_s,
            use_fast_accum=False,
        )
        grad_w = torch._scaled_mm(
            x_f8.T.contiguous(),
            grad_f8.T.contiguous().T,
            out_dtype=torch.float32,
            scale_a=x_inv_s,
            scale_b=grad_inv_s,
            use_fast_accum=False,
        ).T
        return grad_x, grad_w

    return impl(g, x_f8, w_f8)


@mm_backward_op.register_fake
def _(g: Tensor, x_f8: Tensor, w_f8: Tensor, *_):
    return x_f8.to(torch.bfloat16), w_f8.T.contiguous().T.to(torch.float32)


def backward(ctx, grad_out: Tensor, *_):
    x_f8, w_f8 = ctx.saved_tensors
    x_s, w_s, grad_s = ctx.scales
    grad_x, grad_w = torch.ops.nanogpt.mm_backward(
        grad_out, x_f8, w_f8, x_s, w_s, grad_s
    )
    return grad_x, grad_w, None, None, None


def setup_context(ctx: torch.autograd.function.FunctionCtx, inputs, output):
    *_, x_s, w_s, grad_s = inputs
    _, x_f8, w_f8 = output
    ctx.save_for_backward(x_f8, w_f8)
    ctx.scales = x_s, w_s, grad_s
    ctx.set_materialize_grads(False)


mm_op.register_autograd(backward, setup_context=setup_context)


# -----------------------------------------------------------------------------
# Triton kernel for symmetric matrix multiplication by @byronxu99


def _XXT_torch(A: torch.Tensor, out: torch.Tensor):
    out.copy_(A @ A.mT)
    return out


def _ba_plus_cAA_torch(A: torch.Tensor, alpha: float, beta: float, out: torch.Tensor):
    out.copy_(alpha * (A @ A.mT) + beta * A)
    return out


if triton is not None:

    def _get_autotune_configs():
        """Generate autotune configurations for Triton kernels."""
        return [
            triton.Config(
                {
                    "BLOCK_SIZE_M": bm,
                    "BLOCK_SIZE_N": bn,
                    "BLOCK_SIZE_K": bk,
                    "GROUP_SIZE_M": 8,
                    "LOWER_UPPER": 1,
                },
                num_stages=stages,
                num_warps=warps,
            )
            for bm in [64, 128]
            for bn in [64, 128, 256]
            for bk in [64, 128]
            for stages, warps in [(3, 4), (3, 8), (4, 4)]
            if bm // bn <= 2 and bn // bm <= 2
        ]

    @triton.jit
    def _pid_to_block(
        pid,
        M,
        BLOCK_SIZE_M: tl.constexpr,
        BLOCK_SIZE_N: tl.constexpr,
        GROUP_SIZE_M: tl.constexpr,
    ):
        """Map program ID to block coordinates."""
        num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
        num_pid_n = tl.cdiv(M, BLOCK_SIZE_N)

        batch_idx = pid // (num_pid_m * num_pid_n)
        pid = pid % (num_pid_m * num_pid_n)

        pid_m = pid // num_pid_n
        pid_n = pid % num_pid_n
        pid_m, pid_n = tl.swizzle2d(pid_m, pid_n, num_pid_m, num_pid_n, GROUP_SIZE_M)

        m_idx = pid_m * BLOCK_SIZE_M
        n_idx = pid_n * BLOCK_SIZE_N
        return batch_idx, m_idx, n_idx

    @triton.autotune(
        configs=_get_autotune_configs(),
        key=["M", "K", "a_stride_r", "a_stride_c", "c_stride_r", "c_stride_c"],
    )
    @triton.jit
    def XXT_kernel(
        A_ptr,
        C_ptr,
        M,
        K,
        a_stride_b,
        a_stride_r,
        a_stride_c,
        c_stride_b,
        c_stride_r,
        c_stride_c,
        BLOCK_SIZE_M: tl.constexpr,
        BLOCK_SIZE_N: tl.constexpr,
        BLOCK_SIZE_K: tl.constexpr,
        GROUP_SIZE_M: tl.constexpr,
        LOWER_UPPER: tl.constexpr,
    ):
        """Triton kernel for computing C = A @ A.T."""
        pid = tl.program_id(axis=0)
        batch_idx, m_idx, n_idx = _pid_to_block(
            pid, M, BLOCK_SIZE_M, BLOCK_SIZE_N, GROUP_SIZE_M
        )

        skip_block_below_diag = (LOWER_UPPER == 0) and (n_idx + BLOCK_SIZE_N <= m_idx)
        skip_block_above_diag = (LOWER_UPPER != 0) and (m_idx + BLOCK_SIZE_M <= n_idx)
        if skip_block_below_diag or skip_block_above_diag:
            return

        A_ptr += batch_idx * a_stride_b
        C_ptr += batch_idx * c_stride_b

        offs_m = (m_idx + tl.arange(0, BLOCK_SIZE_M)) % M
        offs_n = (n_idx + tl.arange(0, BLOCK_SIZE_N)) % M
        offs_k = tl.arange(0, BLOCK_SIZE_K)
        a_ptrs = A_ptr + (offs_m[:, None] * a_stride_r + offs_k[None, :] * a_stride_c)
        at_ptrs = A_ptr + (offs_k[:, None] * a_stride_c + offs_n[None, :] * a_stride_r)

        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

        for k in tl.range(0, tl.cdiv(K, BLOCK_SIZE_K)):
            a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_SIZE_K, other=0.0)
            at = tl.load(
                at_ptrs, mask=offs_k[:, None] < K - k * BLOCK_SIZE_K, other=0.0
            )
            accumulator = tl.dot(a, at, accumulator)
            a_ptrs += BLOCK_SIZE_K * a_stride_c
            at_ptrs += BLOCK_SIZE_K * a_stride_c

        out_dtype = C_ptr.dtype.element_ty
        output = accumulator.to(out_dtype)

        offs_cm = m_idx + tl.arange(0, BLOCK_SIZE_M)
        offs_cn = n_idx + tl.arange(0, BLOCK_SIZE_N)
        c_ptrs = C_ptr + (offs_cm[:, None] * c_stride_r + offs_cn[None, :] * c_stride_c)
        c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < M)
        tl.store(c_ptrs, output, mask=c_mask)

        c_ptrs_t = C_ptr + (
            offs_cn[:, None] * c_stride_r + offs_cm[None, :] * c_stride_c
        )
        c_mask_t = (offs_cn[:, None] < M) & (offs_cm[None, :] < M)
        tl.store(c_ptrs_t, output.T, mask=c_mask_t)

    def XXT(A: torch.Tensor, out: torch.Tensor):
        """Launch Triton kernel to compute C = A @ A.T."""
        assert A.ndim == 2 or A.ndim == 3
        M, K = A.shape[-2:]
        assert out.size(-2) == M
        assert out.size(-1) == M

        batch_size = A.size(0) if A.ndim == 3 else 1
        input_batch_stride = A.stride(0) if A.ndim == 3 else 0
        output_batch_stride = out.stride(0) if out.ndim == 3 else 0

        grid = lambda meta: (
            batch_size
            * triton.cdiv(M, meta["BLOCK_SIZE_M"])
            * triton.cdiv(M, meta["BLOCK_SIZE_N"]),
        )
        XXT_kernel[grid](
            A_ptr=A,
            C_ptr=out,
            M=M,
            K=K,
            a_stride_b=input_batch_stride,
            a_stride_r=A.stride(-2),
            a_stride_c=A.stride(-1),
            c_stride_b=output_batch_stride,
            c_stride_r=out.stride(-2),
            c_stride_c=out.stride(-1),
        )
        return out

    @triton.autotune(
        configs=_get_autotune_configs(),
        key=["M", "a_stride_r", "a_stride_c", "c_stride_r", "c_stride_c"],
    )
    @triton.jit
    def ba_plus_cAA_kernel(
        A_ptr,
        C_ptr,
        M,
        a_stride_b,
        a_stride_r,
        a_stride_c,
        c_stride_b,
        c_stride_r,
        c_stride_c,
        alpha,
        beta,
        BLOCK_SIZE_M: tl.constexpr,
        BLOCK_SIZE_N: tl.constexpr,
        BLOCK_SIZE_K: tl.constexpr,
        GROUP_SIZE_M: tl.constexpr,
        LOWER_UPPER: tl.constexpr,
    ):
        """Triton kernel for computing C = alpha * A @ A.T + beta * A."""
        pid = tl.program_id(axis=0)
        batch_idx, m_idx, n_idx = _pid_to_block(
            pid, M, BLOCK_SIZE_M, BLOCK_SIZE_N, GROUP_SIZE_M
        )

        skip_block_below_diag = (LOWER_UPPER == 0) and (n_idx + BLOCK_SIZE_N <= m_idx)
        skip_block_above_diag = (LOWER_UPPER != 0) and (m_idx + BLOCK_SIZE_M <= n_idx)
        if skip_block_below_diag or skip_block_above_diag:
            return

        A_ptr += batch_idx * a_stride_b
        C_ptr += batch_idx * c_stride_b

        offs_m = (m_idx + tl.arange(0, BLOCK_SIZE_M)) % M
        offs_n = (n_idx + tl.arange(0, BLOCK_SIZE_N)) % M
        offs_k = tl.arange(0, BLOCK_SIZE_K)
        a_ptrs = A_ptr + (offs_m[:, None] * a_stride_r + offs_k[None, :] * a_stride_c)
        at_ptrs = A_ptr + (offs_k[:, None] * a_stride_c + offs_n[None, :] * a_stride_r)

        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

        for k in tl.range(0, tl.cdiv(M, BLOCK_SIZE_K)):
            a = tl.load(a_ptrs, mask=offs_k[None, :] < M - k * BLOCK_SIZE_K, other=0.0)
            at = tl.load(
                at_ptrs, mask=offs_k[:, None] < M - k * BLOCK_SIZE_K, other=0.0
            )
            accumulator = tl.dot(a, at, accumulator)
            a_ptrs += BLOCK_SIZE_K * a_stride_c
            at_ptrs += BLOCK_SIZE_K * a_stride_c

        offs_am = m_idx + tl.arange(0, BLOCK_SIZE_M)
        offs_an = n_idx + tl.arange(0, BLOCK_SIZE_N)
        a_add_ptrs = A_ptr + (
            offs_am[:, None] * a_stride_r + offs_an[None, :] * a_stride_c
        )
        a_add_mask = (offs_am[:, None] < M) & (offs_an[None, :] < M)
        a_add = tl.load(a_add_ptrs, mask=a_add_mask, other=0.0).to(tl.float32)

        accumulator *= alpha
        accumulator += a_add * beta

        out_dtype = C_ptr.dtype.element_ty
        output = accumulator.to(out_dtype)

        offs_cm = m_idx + tl.arange(0, BLOCK_SIZE_M)
        offs_cn = n_idx + tl.arange(0, BLOCK_SIZE_N)
        c_ptrs = C_ptr + (offs_cm[:, None] * c_stride_r + offs_cn[None, :] * c_stride_c)
        c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < M)
        tl.store(c_ptrs, output, mask=c_mask)

        c_ptrs_t = C_ptr + (
            offs_cn[:, None] * c_stride_r + offs_cm[None, :] * c_stride_c
        )
        c_mask_t = (offs_cn[:, None] < M) & (offs_cm[None, :] < M)
        tl.store(c_ptrs_t, output.T, mask=c_mask_t)

    def ba_plus_caa(A: torch.Tensor, alpha: float, beta: float, out: torch.Tensor):
        """Launch Triton kernel to compute C = alpha * A @ A.T + beta * A."""
        assert A.ndim == 2 or A.ndim == 3
        M, K = A.shape[-2:]
        assert M == K
        assert out.size(-2) == M
        assert out.size(-1) == M

        batch_size = A.size(0) if A.ndim == 3 else 1
        input_batch_stride = A.stride(0) if A.ndim == 3 else 0
        output_batch_stride = out.stride(0) if out.ndim == 3 else 0

        grid = lambda meta: (
            batch_size
            * triton.cdiv(M, meta["BLOCK_SIZE_M"])
            * triton.cdiv(M, meta["BLOCK_SIZE_N"]),
        )
        ba_plus_cAA_kernel[grid](
            A_ptr=A,
            C_ptr=out,
            M=M,
            a_stride_b=input_batch_stride,
            a_stride_r=A.stride(-2),
            a_stride_c=A.stride(-1),
            c_stride_b=output_batch_stride,
            c_stride_r=out.stride(-2),
            c_stride_c=out.stride(-1),
            alpha=alpha,
            beta=beta,
        )
        return out
else:
    XXT = _XXT_torch
    ba_plus_caa = _ba_plus_cAA_torch


# Computed for num_iters=5, safety_factor=2e-2, cushion=2
polar_express_coeffs = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
]


def _polar_express_impl(G: torch.Tensor, use_triton_kernels: bool):
    X = G.bfloat16()
    if G.size(-2) > G.size(-1):
        X = X.mT

    X = X / (X.norm(dim=(-2, -1), keepdim=True) * (1 + 2e-2) + 1e-6)

    X = X.contiguous()
    A = torch.empty((*X.shape[:-1], X.size(-2)), device=X.device, dtype=X.dtype)
    B = torch.empty_like(A)
    C = torch.empty_like(X)

    aX_plus_BX = torch.baddbmm if X.ndim > 2 else torch.addmm
    xxt_fn = XXT if use_triton_kernels else _XXT_torch
    ba_plus_caa_fn = ba_plus_caa if use_triton_kernels else _ba_plus_cAA_torch

    for a, b, c in polar_express_coeffs:
        xxt_fn(X, out=A)
        ba_plus_caa_fn(A, alpha=c, beta=b, out=B)
        aX_plus_BX(X, B, X, beta=a, out=C)
        X, C = C, X

    if G.size(-2) > G.size(-1):
        X = X.mT
    return X


def polar_express_eager(G: torch.Tensor):
    """
    Eager Polar Express path used when compiled execution is undesirable.
    """
    return _polar_express_impl(G, use_triton_kernels=False)


@torch.compile(dynamic=False, fullgraph=True)
def polar_express(G: torch.Tensor):
    """
    Polar Express Sign Method: https://arxiv.org/pdf/2505.16932
    by Noah Amsel, David Persson, Christopher Musco, Robert M. Gower.
    """
    return _polar_express_impl(G, use_triton_kernels=True)


# -----------------------------------------------------------------------------
# PyTorch nn.Module definitions for the model


def norm(x: Tensor):
    """RMS normalization."""
    return F.rms_norm(x, (x.size(-1),))


def supports_fp8_training(device: torch.device) -> bool:
    """Return True when the current CUDA device can run the FP8 path safely."""
    if device.type != "cuda":
        return False
    major, minor = torch.cuda.get_device_capability(device)
    return (major, minor) >= (9, 0)


def supports_triton_mlp(x: Tensor, c_fc_t: Tensor, c_proj_t: Tensor) -> bool:
    return supports_tensor_descriptor(x.view((-1, x.shape[-1])), c_fc_t, c_proj_t)


class CastedLinear(nn.Linear):
    """Linear layer with optional FP8 quantization support."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        use_fp8: bool = False,
        x_s: float = 1.0,
        w_s: float = 1.0,
        grad_s: float = 1.0,
    ):
        super().__init__(in_features, out_features, bias=False)
        self.use_fp8 = use_fp8
        self.x_s = x_s
        self.w_s = w_s
        self.grad_s = grad_s

    def reset_parameters(self) -> None:
        """Initialize parameters to zero."""
        with torch.no_grad():
            self.weight.zero_()

    def forward(self, x: Tensor):
        if self.use_fp8 and self.training and supports_fp8_training(x.device):
            _x = x.flatten(0, -2)
            out: Tensor = torch.ops.nanogpt.mm(
                _x, self.weight, x_s=self.x_s, w_s=self.w_s, grad_s=self.grad_s
            )[0]
            return out.reshape(*x.shape[:-1], -1)
        return F.linear(x, self.weight.type_as(x))


class Yarn(nn.Module):
    """YaRN: Yet another RoPE extensioN method for context length extension."""

    def __init__(self, head_dim: int, max_seq_len: int, device: torch.device):
        super().__init__()
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.device = device
        self.reset()

    def reset(self):
        """Reset rotary embeddings to initial state."""
        angular_freq = (1 / 1024) ** torch.linspace(
            0, 1, steps=self.head_dim // 4, dtype=torch.float32, device=self.device
        )
        angular_freq = torch.cat(
            [angular_freq, angular_freq.new_zeros(self.head_dim // 4)]
        )
        t = torch.arange(self.max_seq_len, dtype=torch.float32, device=self.device)
        theta = torch.outer(t, angular_freq)
        self.cos = nn.Buffer(theta.cos().to(torch.bfloat16), persistent=False)
        self.sin = nn.Buffer(theta.sin().to(torch.bfloat16), persistent=False)
        self.angular_freq = angular_freq
        self.attn_scale = 0.1

    def apply(
        self,
        old_window: int,
        new_window: int,
        block_size: int,
        alpha: int = 1,
        beta: int = 32,
    ):
        """Apply YaRN scaling for context extension."""
        rotations = block_size * old_window * self.angular_freq / (2 * torch.pi)
        scaling_factor = old_window / new_window
        interpolation_weight = torch.clamp((rotations - alpha) / (beta - alpha), 0, 1)
        self.angular_freq *= scaling_factor + interpolation_weight * (
            1 - scaling_factor
        )
        t = torch.arange(
            self.max_seq_len, dtype=torch.float32, device=self.angular_freq.device
        )
        theta = torch.outer(t, self.angular_freq)
        self.cos.copy_(theta.cos())
        self.sin.copy_(theta.sin())
        self.attn_scale *= 0.2 * math.log(new_window / old_window) + 1


def rotary(x_BTHD: Tensor, cos: Tensor, sin: Tensor):
    """Apply rotary position embeddings."""
    assert cos.size(0) >= x_BTHD.size(-3)
    cos, sin = (
        cos[None, : x_BTHD.size(-3), None, :],
        sin[None, : x_BTHD.size(-3), None, :],
    )
    x1, x2 = x_BTHD.chunk(2, dim=-1)
    y1 = x1 * cos + x2 * sin
    y2 = x1 * (-sin) + x2 * cos
    return torch.cat((y1, y2), 3)


@dataclass
class AttnArgs:
    """Arguments for attention computation."""

    ve: torch.Tensor | None
    sa_lambdas: torch.Tensor
    cos: torch.Tensor
    sin: torch.Tensor
    attn_scale: float


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with various optimizations."""

    def __init__(self, dim: int, head_dim: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.dim = dim
        self.hdim = num_heads * head_dim

        assert self.hdim == self.dim
        std = 0.5 * (self.dim**-0.5)
        bound = (3**0.5) * std

        self.qkvo_w = nn.Parameter(torch.empty(self.hdim, self.dim * 4))
        self.qkvo_w.label = "attn"

        with torch.no_grad():
            self.qkvo_w.view(4, self.hdim, self.dim)[:3].uniform_(-bound, bound)
            self.qkvo_w.view(4, self.hdim, self.dim)[3].zero_()

        self.attn_gate = CastedLinear(12, num_heads)
        self.attn_gate.weight.label = "attn_gate"

    def forward(self, x: Tensor, attn_args: AttnArgs):
        B, T = x.size(0), x.size(1)

        cos, sin = attn_args.cos, attn_args.sin
        ve, sa_lambdas = attn_args.ve, attn_args.sa_lambdas
        attn_scale = attn_args.attn_scale

        q, k, v = (
            F.linear(
                x,
                self.qkvo_w.view(4, self.hdim, self.dim)[:3]
                .flatten(end_dim=1)
                .type_as(x),
            )
            .view(B, T, 3 * self.num_heads, self.head_dim)
            .chunk(3, dim=-2)
        )
        q, k = norm(q), norm(k)
        q, k = rotary(q, cos, sin), rotary(k, cos, sin)

        if ve is not None:
            v = sa_lambdas[0] * v + sa_lambdas[1] * ve.view_as(v)
        else:
            v = sa_lambdas[0] * v

        # Simplified attention (using PyTorch built-in for single GPU)
        q = q.transpose(1, 2)  # (B, H, T, D)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=attn_scale)
        y = y.transpose(1, 2).contiguous()  # (B, T, H, D)

        y = y * torch.sigmoid(
            self.attn_gate(x[..., : self.attn_gate.weight.size(-1)])
        ).view(B, T, self.num_heads, 1)
        y = y.view(B, T, self.num_heads * self.head_dim)
        y = F.linear(y, self.qkvo_w.view(4, self.hdim, self.dim)[3].type_as(y))
        return y


class MLP(nn.Module):
    """Feed-forward network with ReSquared activation."""

    def __init__(self, dim: int):
        super().__init__()
        hdim = 4 * dim
        self.c_fc = nn.Parameter(torch.empty(dim, hdim))
        self.c_proj = nn.Parameter(torch.empty(dim, hdim))
        self.c_fc.label = "mlp"
        self.c_proj.label = "mlp"
        self.c_fc.lr_mul = 2.0

        std = 0.5 * (dim**-0.5)
        bound = (3**0.5) * std
        with torch.no_grad():
            self.c_fc.uniform_(-bound, bound)
            self.c_proj.zero_()

    def forward(self, x: Tensor):
        if (
            x.is_cuda
            and x.dtype == torch.bfloat16
            and HAS_TENSOR_DESCRIPTOR
            and supports_triton_mlp(x, self.c_fc.T, self.c_proj.T)
        ):
            return FusedLinearReLUSquareFunction.apply(x, self.c_fc.T, self.c_proj.T)
        x = F.linear(x, self.c_fc.T.type_as(x))
        x = F.relu(x).square()
        x = F.linear(x, self.c_proj.type_as(x))
        return x


class Block(nn.Module):
    """Transformer block with optional attention and MLP."""

    def __init__(self, dim: int, head_dim: int, num_heads: int, layer_idx: int):
        super().__init__()
        self.attn = (
            CausalSelfAttention(dim, head_dim, num_heads)
            if layer_idx not in [0, 7]
            else None
        )
        self.mlp = MLP(dim) if layer_idx != 0 else None

    def forward(self, x: Tensor, x0: Tensor, lambdas: Tensor, attn_args: AttnArgs):
        x = lambdas[0] * x + lambdas[1] * x0
        if self.attn is not None:
            x = x + self.attn(norm(x), attn_args)
        if self.mlp is not None:
            x = x + self.mlp(norm(x))
        return x


# -----------------------------------------------------------------------------
# The main model


def next_multiple_of_n(v: float | int, *, n: int):
    """Round up to next multiple of n."""
    return next(x for x in range(n, int(v) + 1 + n, n) if x >= v)


MODDED_GPT_NUM_LAYERS = 12


class GPT(nn.Module):
    """
    GPT model adapted for molecular generation.

    This is a modified version of NanoGPT with various optimizations including:
    - YaRN for context extension
    - Token value embeddings
    - U-Net skip connections
    - Sparse gated attention
    - Various architectural improvements
    """

    def __init__(
        self,
        vocab_size: int,
        num_heads: int = 6,
        head_dim: int = 128,
        model_dim: int = 768,
        max_seq_len: int = 2048,
        use_fp8: bool = False,
        device: torch.device = torch.device("cuda"),
        pad_token_id: int = 0,
        gradient_checkpointing: bool = False,
    ):
        super().__init__()
        vocab_size = next_multiple_of_n(vocab_size, n=128)
        self.vocab_size = vocab_size
        self.model_dim = model_dim
        self.max_seq_len = max_seq_len
        self.device = device
        self.pad_token_id = pad_token_id
        self.gradient_checkpointing = gradient_checkpointing

        self.embed = nn.Embedding(vocab_size, model_dim)
        self.smear_gate = CastedLinear(12, 1)
        self.smear_gate.weight.label = "smear_gate"

        self.value_embeds = nn.ModuleList(
            [nn.Embedding(vocab_size, model_dim) for _ in range(3)]
        )
        num_layers = MODDED_GPT_NUM_LAYERS
        self.blocks = nn.ModuleList(
            [Block(model_dim, head_dim, num_heads, i) for i in range(num_layers)]
        )
        self.yarn = Yarn(head_dim, max_seq_len, device)

        self.lm_head = CastedLinear(
            model_dim,
            vocab_size,
            use_fp8=use_fp8,
            x_s=(model_dim**0.5) / 448,
            w_s=2**-9,
            grad_s=1 / 448,
        )

        # Learnable skip connection weights for the fixed 12-layer Oct 2025
        # modded-nanogpt topology.
        self.scalars = nn.Parameter(
            torch.cat(
                [
                    -1.5 * torch.ones(num_layers),  # skip_weights
                    *[
                        torch.tensor([1.0, 0.0]) for _ in range(num_layers)
                    ],  # block lambdas
                    *[
                        torch.tensor([0.5, 0.5]) for _ in range(num_layers)
                    ],  # SA lambdas
                    torch.zeros(1),  # smear_lambda
                    0.5 * torch.ones(1),  # backout_lambda
                ]
            )
        )

        # Set learning rate multipliers
        for param in self.embed.parameters():
            param.lr_mul = 75.0
        for param in self.value_embeds.parameters():
            param.lr_mul = 75.0
        self.lm_head.weight.lr_mul = 1.0
        self.scalars.lr_mul = 5.0

    def forward(self, input_seq: Tensor, target_seq: Tensor | None = None):
        """
        Forward pass through the model.

        Args:
            input_seq: Input token IDs of shape (B, T)
            target_seq: Target token IDs of shape (B, T) for training

        Returns:
            If target_seq is provided: loss (scalar)
            Otherwise: logits of shape (B, T, vocab_size)
        """
        B, T = input_seq.shape

        ve = [value_embed(input_seq) for value_embed in self.value_embeds]
        # Token value embedding structure: .12 ... 012
        ve = (
            [None, ve[1], ve[2]]
            + [None] * (len(self.blocks) - 6)
            + [ve[0], ve[1], ve[2]]
        )
        assert len(ve) == len(self.blocks)

        x = self.embed(input_seq)

        skip_weights = self.scalars[: (len(self.blocks) // 2)]
        lambdas = self.scalars[1 * len(self.blocks) : 3 * len(self.blocks)].view(-1, 2)
        sa_lambdas = self.scalars[3 * len(self.blocks) : 5 * len(self.blocks)].view(
            -1, 2
        )
        smear_lambda = self.scalars[5 * len(self.blocks)]
        backout_lambda = self.scalars[5 * len(self.blocks) + 1]

        # Smear token embed forward 1 position
        if T > 1:
            smear_gate_out = smear_lambda * torch.sigmoid(
                self.smear_gate(x[:, 1:, : self.smear_gate.weight.size(-1)])
            )
            x = torch.cat([x[:, :1], x[:, 1:] + smear_gate_out * x[:, :-1]], dim=1)

        x = x0 = norm(x)

        # U-net design with skip connections
        skip_connections = []
        n = len(self.blocks) // 2

        x_backout = None
        backout_layer = 8

        # Skip layer zero
        for i in range(1, len(self.blocks)):
            attn_args = AttnArgs(
                ve=ve[i],
                sa_lambdas=sa_lambdas[i],
                cos=self.yarn.cos,
                sin=self.yarn.sin,
                attn_scale=self.yarn.attn_scale,
            )

            if i >= n and i < 11:
                gate = torch.sigmoid(skip_weights[i - n])
                x = x + gate * skip_connections.pop()

            if self.gradient_checkpointing and self.training:
                # use_reentrant=False is required: AttnArgs carries a non-tensor
                # field (attn_scale: float) that the reentrant path cannot handle.
                x = torch.utils.checkpoint.checkpoint(
                    self.blocks[i], x, x0, lambdas[i], attn_args, use_reentrant=False
                )
            else:
                x = self.blocks[i](x, x0, lambdas[i], attn_args)

            if i < n:
                skip_connections.append(x)
            if i == backout_layer:
                x_backout = x

        # Back out contributions from first 8 layers
        x -= backout_lambda * x_backout
        x = norm(x)

        if target_seq is not None:
            if (
                self.training
                and self.lm_head.use_fp8
                and HAS_TRITON
                and supports_fp8_training(x.device)
                and x.is_cuda
                and x.dtype == torch.bfloat16
            ):
                losses = FusedSoftcappedCrossEntropy.apply(
                    x.view(-1, x.size(-1)),
                    target_seq.reshape(-1),
                    self.lm_head.weight.T,
                    self.lm_head.x_s,
                    self.lm_head.w_s,
                    self.lm_head.grad_s,
                    30.0,
                    0.0,
                    7.5,
                )
                # FusedSoftcappedCrossEntropy has no ignore_index; mask PAD
                # positions manually before averaging.
                valid = target_seq.reshape(-1) != self.pad_token_id
                return losses[valid].mean()

            logits = self.lm_head(x)
            logits = 30 * torch.sigmoid(logits / 7.5)
            logits_for_loss = logits.float() if not self.training else logits
            loss = F.cross_entropy(
                logits_for_loss.view(-1, logits_for_loss.size(-1)),
                target_seq.reshape(-1),
                ignore_index=self.pad_token_id,
                reduction="mean",
            )
            return loss

        logits = self.lm_head(x)
        # Tanh softcapping
        logits = 30 * torch.sigmoid(logits / 7.5)
        return logits
