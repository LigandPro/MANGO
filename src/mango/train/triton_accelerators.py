"""Optional Triton accelerators adapted from modded-nanogpt for single-GPU use."""

from __future__ import annotations

import torch

try:  # pragma: no cover - depends on local environment
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - exercised on non-Triton environments
    triton = None
    tl = None

try:  # pragma: no cover - depends on Triton version
    from triton.tools.tensor_descriptor import TensorDescriptor
except ImportError:  # pragma: no cover - depends on Triton version
    TensorDescriptor = None


HAS_TRITON = triton is not None
HAS_TENSOR_DESCRIPTOR = HAS_TRITON and TensorDescriptor is not None


def supports_tensor_descriptor(*tensors: torch.Tensor) -> bool:
    """Return True when Triton TensorDescriptor can safely wrap all tensors."""
    if not HAS_TENSOR_DESCRIPTOR:
        return False

    for tensor in tensors:
        if not tensor.is_cuda:
            return False
        elem_bytes = tensor.element_size()
        if any((stride * elem_bytes) % 16 != 0 for stride in tensor.stride()):
            return False
    return True


if HAS_TRITON:

    @triton.jit
    def linear_relu_square_kernel(
        a_desc,
        b_desc,
        c_desc,
        aux_desc,
        M,
        N,
        K,
        BLOCK_SIZE_M: tl.constexpr,
        BLOCK_SIZE_N: tl.constexpr,
        BLOCK_SIZE_K: tl.constexpr,
        GROUP_SIZE_M: tl.constexpr,
        NUM_SMS: tl.constexpr,
        FORWARD: tl.constexpr,
    ):
        dtype = tl.bfloat16
        start_pid = tl.program_id(axis=0)
        num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
        num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
        k_tiles = tl.cdiv(K, BLOCK_SIZE_K)
        num_tiles = num_pid_m * num_pid_n

        tile_id_c = start_pid - NUM_SMS

        for tile_id in tl.range(start_pid, num_tiles, NUM_SMS, flatten=True):
            pid_m = tile_id // num_pid_n
            pid_n = tile_id % num_pid_n
            offs_am = pid_m * BLOCK_SIZE_M
            offs_bn = pid_n * BLOCK_SIZE_N

            accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
            for ki in range(k_tiles):
                offs_k = ki * BLOCK_SIZE_K
                a = a_desc.load([offs_am, offs_k])
                b = b_desc.load([offs_bn, offs_k])
                accumulator = tl.dot(a, b.T, accumulator)

            tile_id_c += NUM_SMS
            pid_m = tile_id // num_pid_n
            pid_n = tile_id % num_pid_n
            offs_am_c = pid_m * BLOCK_SIZE_M
            offs_bn_c = pid_n * BLOCK_SIZE_N

            acc = tl.reshape(accumulator, (BLOCK_SIZE_M, 2, BLOCK_SIZE_N // 2))
            acc = tl.permute(acc, (0, 2, 1))
            acc0, acc1 = tl.split(acc)

            c0 = acc0.to(dtype)
            if not FORWARD:
                c0_pre = aux_desc.load([offs_am_c, offs_bn_c])
                c0 = 2 * c0 * tl.where(c0_pre > 0, c0_pre, 0)

            c_desc.store([offs_am_c, offs_bn_c], c0)

            if FORWARD:
                c0_post = tl.maximum(c0, 0)
                c0_post = c0_post * c0_post
                aux_desc.store([offs_am_c, offs_bn_c], c0_post)

            c1 = acc1.to(dtype)
            if not FORWARD:
                c1_pre = aux_desc.load([offs_am_c, offs_bn_c + BLOCK_SIZE_N // 2])
                c1 = 2 * c1 * tl.where(c1_pre > 0, c1_pre, 0)

            c_desc.store([offs_am_c, offs_bn_c + BLOCK_SIZE_N // 2], c1)

            if FORWARD:
                c1_post = tl.maximum(c1, 0)
                c1_post = c1_post * c1_post
                aux_desc.store([offs_am_c, offs_bn_c + BLOCK_SIZE_N // 2], c1_post)

    def linear_relu_square(
        a: torch.Tensor,
        b: torch.Tensor,
        aux: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        if not HAS_TENSOR_DESCRIPTOR:  # pragma: no cover - guarded by caller
            raise RuntimeError("TensorDescriptor is unavailable")

        m, k = a.shape
        n, k_b = b.shape
        if k != k_b:
            raise ValueError(
                f"Incompatible shapes for linear_relu_square: {a.shape} and {b.shape}"
            )

        dtype = a.dtype
        c = torch.empty((m, n), device=a.device, dtype=dtype)

        forward = aux is None
        if forward:
            aux = torch.empty((m, n), device=a.device, dtype=dtype)

        num_sms = torch.cuda.get_device_properties(a.device).multi_processor_count
        block_size_m = 128
        block_size_n = 256
        block_size_k = 64
        num_stages = 4 if forward else 3
        num_warps = 8

        a_desc = TensorDescriptor.from_tensor(a, [block_size_m, block_size_k])
        b_desc = TensorDescriptor.from_tensor(b, [block_size_n, block_size_k])
        c_desc = TensorDescriptor.from_tensor(c, [block_size_m, block_size_n // 2])
        aux_desc = TensorDescriptor.from_tensor(aux, [block_size_m, block_size_n // 2])

        def grid(_meta):
            return (
                min(
                    num_sms,
                    triton.cdiv(m, block_size_m) * triton.cdiv(n, block_size_n),
                ),
            )

        linear_relu_square_kernel[grid](
            a_desc,
            b_desc,
            c_desc,
            aux_desc,
            m,
            n,
            k,
            BLOCK_SIZE_M=block_size_m,
            BLOCK_SIZE_N=block_size_n,
            BLOCK_SIZE_K=block_size_k,
            GROUP_SIZE_M=1,
            NUM_SMS=num_sms,
            FORWARD=forward,
            num_stages=num_stages,
            num_warps=num_warps,
        )

        if forward:
            return c, aux
        return c

    class FusedLinearReLUSquareFunction(torch.autograd.Function):
        """Fused relu(x @ W1.T)^2 @ W2 kernel."""

        @staticmethod
        def forward(ctx, x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor):
            pre, post = linear_relu_square(x.view((-1, x.shape[-1])), w1)
            x3 = post @ w2
            ctx.save_for_backward(x, w1, w2, pre, post)
            return x3.view(x.shape)

        @staticmethod
        def backward(ctx, grad_output: torch.Tensor):
            x, w1, w2, pre, post = ctx.saved_tensors
            grad_output_2d = grad_output.view((-1, grad_output.shape[-1]))
            d_w2 = post.T @ grad_output_2d
            d_pre = linear_relu_square(grad_output_2d, w2, aux=pre)
            d_w1 = d_pre.T @ x.view((-1, x.shape[-1]))
            d_x = d_pre @ w1
            return d_x.view(x.shape), d_w1, d_w2

    @triton.jit
    def fused_softcapped_entropy_fwd_kernel(
        logits_ptr,
        losses_ptr,
        lse_ptr,
        targets_ptr,
        stride_logits_n,
        stride_logits_v,
        n_rows,
        n_cols,
        A,
        B,
        C,
        BLOCK_SIZE: tl.constexpr,
    ):
        row_idx = tl.program_id(0).to(tl.int64)
        logits_row_ptr = logits_ptr + row_idx * stride_logits_n

        max_val = -float("inf")
        sum_exp = 0.0
        inv_c = 1.0 / C
        b_div_c = B * inv_c

        for off in range(0, n_cols, BLOCK_SIZE):
            cols = off + tl.arange(0, BLOCK_SIZE)
            mask = cols < n_cols
            val = tl.load(logits_row_ptr + cols, mask=mask, other=-float("inf")).to(
                tl.float32
            )
            z = A * tl.sigmoid(val * inv_c + b_div_c)
            z = tl.where(mask, z, -float("inf"))
            curr_max = tl.max(z, axis=0)
            new_max = tl.maximum(max_val, curr_max)
            sum_exp = sum_exp * tl.exp(max_val - new_max) + tl.sum(
                tl.exp(z - new_max), axis=0
            )
            max_val = new_max

        lse = max_val + tl.log(sum_exp)
        tl.store(lse_ptr + row_idx, lse)

        target = tl.load(targets_ptr + row_idx).to(tl.int32)
        val_target = tl.load(logits_row_ptr + target).to(tl.float32)
        z_target = A * tl.sigmoid(val_target * inv_c + b_div_c)
        tl.store(losses_ptr + row_idx, lse - z_target)

    @triton.jit
    def fused_softcapped_entropy_bwd_kernel(
        grad_input_ptr,
        grad_output_ptr,
        lse_ptr,
        logits_ptr,
        targets_ptr,
        stride_logits_n,
        stride_logits_v,
        stride_grad_n,
        stride_grad_v,
        n_rows,
        n_cols,
        A,
        B,
        C,
        grad_s,
        BLOCK_SIZE: tl.constexpr,
    ):
        row_idx = tl.program_id(0).to(tl.int64)

        logits_row_ptr = logits_ptr + row_idx * stride_logits_n
        grad_row_ptr = grad_input_ptr + row_idx * stride_grad_n

        lse = tl.load(lse_ptr + row_idx)
        grad_loss = tl.load(grad_output_ptr + row_idx)
        target = tl.load(targets_ptr + row_idx).to(tl.int32)

        inv_c = 1.0 / C
        b_div_c = B * inv_c
        inv_c_a = inv_c * A
        inv_grad_s = 1.0 / grad_s

        grad_scale = grad_loss * inv_grad_s
        grad_scale_ic_a = grad_scale * inv_c_a

        for off in range(0, n_cols, BLOCK_SIZE):
            cols = off + tl.arange(0, BLOCK_SIZE)
            mask = cols < n_cols
            val = tl.load(logits_row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            u = val * inv_c + b_div_c
            sigmoid_u = tl.sigmoid(u)
            z = A * sigmoid_u
            p = tl.exp(z - lse)

            grad_z = p - tl.where(cols == target, 1.0, 0.0)
            grad_x = grad_scale_ic_a * grad_z * sigmoid_u * (1.0 - sigmoid_u)
            grad_x = grad_x.to(tl.float8e5)
            tl.store(grad_row_ptr + cols, grad_x, mask=mask)

    @triton.jit
    def _transpose_copy_kernel(
        src_ptr,
        dst_ptr,
        M,
        N,
        src_stride_m,
        src_stride_n,
        dst_stride_0,
        dst_stride_1,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)

        offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)

        tile = tl.load(
            src_ptr + offs_m[:, None] * src_stride_m + offs_n[None, :] * src_stride_n,
            mask=mask,
            other=0.0,
        )

        mask_t = (offs_n[:, None] < N) & (offs_m[None, :] < M)
        tl.store(
            dst_ptr + offs_n[:, None] * dst_stride_0 + offs_m[None, :] * dst_stride_1,
            tl.trans(tile),
            mask=mask_t,
        )

    def transpose_copy(src: torch.Tensor, dst: torch.Tensor) -> None:
        block_m, block_n = 64, 128
        grid = (triton.cdiv(src.shape[0], block_m), triton.cdiv(src.shape[1], block_n))

        _transpose_copy_kernel[grid](
            src,
            dst,
            src.shape[0],
            src.shape[1],
            src.stride(0),
            src.stride(1),
            dst.stride(0),
            dst.stride(1),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            num_warps=8,
            num_stages=2,
        )

    class FusedSoftcappedCrossEntropy(torch.autograd.Function):
        """Fused FP8 lm-head matmul + softcapped cross-entropy."""

        @staticmethod
        def forward(
            ctx,
            x: torch.Tensor,
            targets: torch.Tensor,
            lm_head_weight_t: torch.Tensor,
            x_s: float,
            w_s: float,
            grad_s: float,
            A: float = 30.0,
            B: float = 0.0,
            C: float = 7.5,
        ):
            x_f8 = x.div(x_s).to(torch.float8_e4m3fn)
            w_f8 = lm_head_weight_t.div(w_s).to(torch.float8_e4m3fn)
            w_f8_col_major = w_f8.T.contiguous().T

            logits = torch._scaled_mm(
                x_f8,
                w_f8_col_major,
                out_dtype=torch.bfloat16,
                scale_a=x.new_tensor(x_s, dtype=torch.float32),
                scale_b=x.new_tensor(w_s, dtype=torch.float32),
                use_fast_accum=True,
            )

            n_rows, n_cols = logits.shape
            losses = torch.empty(n_rows, dtype=torch.float32, device=logits.device)
            lse = torch.empty(n_rows, dtype=torch.float32, device=logits.device)

            logits = logits.contiguous()
            targets = targets.contiguous()

            fused_softcapped_entropy_fwd_kernel[(n_rows,)](
                logits,
                losses,
                lse,
                targets,
                logits.stride(0),
                logits.stride(1),
                n_rows,
                n_cols,
                A,
                B,
                C,
                BLOCK_SIZE=2048,
                num_warps=2,
            )

            ctx.save_for_backward(logits, targets, lse, x, lm_head_weight_t, x_f8, w_f8)
            ctx.params = (A, B, C, x_s, w_s, grad_s)
            return losses

        @staticmethod
        def backward(ctx, grad_output: torch.Tensor):
            logits, targets, lse, x, lm_head_weight_t, x_f8, w_f8 = ctx.saved_tensors
            A, B, C, x_s, w_s, grad_s = ctx.params
            n_rows, n_cols = logits.shape

            grad_input = torch.empty(
                (n_rows, n_cols), dtype=torch.float8_e5m2, device=logits.device
            )
            grad_output = grad_output.contiguous()

            fused_softcapped_entropy_bwd_kernel[(n_rows,)](
                grad_input,
                grad_output,
                lse,
                logits,
                targets,
                logits.stride(0),
                logits.stride(1),
                grad_input.stride(0),
                grad_input.stride(1),
                n_rows,
                n_cols,
                A,
                B,
                C,
                grad_s,
                BLOCK_SIZE=1024,
                num_warps=4,
            )

            x_scale = grad_input.new_tensor(x_s, dtype=torch.float32)
            w_scale = grad_input.new_tensor(w_s, dtype=torch.float32)
            grad_scale = grad_input.new_tensor(grad_s, dtype=torch.float32)

            grad_x = torch._scaled_mm(
                grad_input,
                w_f8.T,
                out_dtype=torch.bfloat16,
                scale_a=grad_scale,
                scale_b=w_scale,
                use_fast_accum=False,
            )

            x_f8_t = torch.empty(
                (x_f8.shape[1], x_f8.shape[0]), dtype=x_f8.dtype, device=x_f8.device
            )
            transpose_copy(x_f8, x_f8_t)

            grad_input_t = torch.empty(
                (grad_input.shape[1], grad_input.shape[0]),
                dtype=grad_input.dtype,
                device=grad_input.device,
            )
            transpose_copy(grad_input, grad_input_t)

            grad_w = torch._scaled_mm(
                x_f8_t,
                grad_input_t.T,
                out_dtype=torch.float32,
                scale_a=x_scale,
                scale_b=grad_scale,
                use_fast_accum=False,
            )

            return grad_x, None, grad_w, None, None, None, None, None, None

else:

    def _raise_triton_unavailable() -> None:
        raise RuntimeError("Triton is unavailable")

    def linear_relu_square(*_args, **_kwargs):
        _raise_triton_unavailable()

    class FusedLinearReLUSquareFunction(torch.autograd.Function):
        """Stub used when Triton is unavailable."""

        @staticmethod
        def forward(ctx, *_args, **_kwargs):
            _raise_triton_unavailable()

        @staticmethod
        def backward(ctx, *_args, **_kwargs):
            _raise_triton_unavailable()

    def transpose_copy(src: torch.Tensor, dst: torch.Tensor) -> None:
        _raise_triton_unavailable()

    class FusedSoftcappedCrossEntropy(torch.autograd.Function):
        """Stub used when Triton is unavailable."""

        @staticmethod
        def forward(ctx, *_args, **_kwargs):
            _raise_triton_unavailable()

        @staticmethod
        def backward(ctx, *_args, **_kwargs):
            _raise_triton_unavailable()
