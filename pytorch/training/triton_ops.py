"""High-performance fused Triton forward & backward kernels for MUDDFormer training.

Supports full dense (`1x1`, default) as well as sparse `MUDDFormer-k×p` (`dense_dilation=k`, `dense_period=p`,
Paper Section 3.5) with zero overhead on the default `1x1` path:
  1. Single contiguous `h_buf: [num_slots, N, D]` forward buffer & `grad_h_buf: [num_slots, N, D]` backward buffer
     carried via an SSA autograd chain (`mudd_init_chain` -> `mudd_persist_slot` / `mudd_step_chain`):
       - Eliminates ALL per-layer `h_ptrs` CPU->GPU syncs (`0` H2D copies)
       - Eliminates ALL `O(L^2)` `dh_l` temporary allocations and `O(L^2)` PyTorch `aten::add_` kernels
       - Fuses writing `h_cur -> h_buf[idx]` into the forward kernel and `dh_cur` extraction into backward
  2. Single-CTA row-wide Triton kernels (`grid=(N,)` fwd & bwd, persistent CTA grid for Q/K/V RMSNorm bwd):
       - Eliminates `pddw` partial reduction buffer & secondary `.sum(dim=1)` kernel
  3. Fused Q/K/V `RMSNorm` (`attention_norms[0..2]`) inside `mudd_step` forward & backward when
     `C == 4` and `sepln=True` and `not mudd_postnorm`:
       - Zero intermediate `xq, xk, xv` HBM writes/reads in forward and backward
       - Returns `(nqkv: [3, N, D], xr: [N, D])` directly for `1x bmm` QKV projection and zero `select_backward`
  4. All custom ops registered via `@torch.library.custom_op` + explicit Inductor `make_fallback` (0 graph breaks).
"""
from typing import Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


def _next_pow2(n: int) -> int:
    return 1 << (n - 1).bit_length()


def _select_warps(block_d: int) -> int:
    if block_d <= 1024:
        return 4
    return 8


# ==============================================================================
# 1. Causal SDPA (FlashAttention-2 / cuDNN preferred)
# ==============================================================================

def causal_attention_train(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Causal SDPA expecting `[B, H, T, D]` tensors; prefers FlashAttention-2 / cuDNN on CUDA BF16/FP16."""
    if q.is_cuda and q.dtype in (torch.bfloat16, torch.float16) and q.shape[-1] == v.shape[-1]:
        try:
            with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.CUDNN_ATTENTION]):
                return F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale)
        except RuntimeError:
            pass
    return F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale)


# ==============================================================================
# 2. Contiguous-Buffer Fused Triton Kernels (Plain & Fused-QKV-RMSNorm)
# ==============================================================================

if HAS_TRITON:

    @triton.jit
    def _mudd_step_fwd_kernel(
        h_buf_ptr,
        h_cur_ptr,
        y_res_ptr,
        dw_ptr,
        out_ptr,
        out_r_ptr,
        xhat3_ptr,
        gamma_ptr,
        rstd_ptr,
        N,
        D,
        eps,
        L_CUR,
        C: tl.constexpr,
        BLOCK_D: tl.constexpr,
        IS_BF16: tl.constexpr,
        FUSE_NORM: tl.constexpr,
        POSTNORM: tl.constexpr,
        PERSIST: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < D

        row_off = pid_n * D
        plane_stride = tl.cast(N, tl.int64) * D
        dw_base = pid_n * (C * L_CUR)
        out_dtype = tl.bfloat16 if IS_BF16 else tl.float32
        last_l = L_CUR - 1

        if C == 4:
            acc0 = tl.zeros((BLOCK_D,), dtype=tl.float32)
            acc1 = tl.zeros((BLOCK_D,), dtype=tl.float32)
            acc2 = tl.zeros((BLOCK_D,), dtype=tl.float32)
            acc3 = tl.zeros((BLOCK_D,), dtype=tl.float32)

            for l in range(last_l):
                h_val = tl.load(h_buf_ptr + l * plane_stride + row_off + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                w0 = tl.load(dw_ptr + dw_base + 0 * L_CUR + l).to(tl.float32)
                w1 = tl.load(dw_ptr + dw_base + 1 * L_CUR + l).to(tl.float32)
                w2 = tl.load(dw_ptr + dw_base + 2 * L_CUR + l).to(tl.float32)
                w3 = tl.load(dw_ptr + dw_base + 3 * L_CUR + l).to(tl.float32)
                acc0 += w0 * h_val
                acc1 += w1 * h_val
                acc2 += w2 * h_val
                acc3 += w3 * h_val

            # Last slice: read `h_cur` once, optionally persist into `h_buf[last_l]`, and accumulate
            h_cur_raw = tl.load(h_cur_ptr + row_off + d_offs, mask=d_mask, other=0.0)
            if PERSIST:
                tl.store(h_buf_ptr + last_l * plane_stride + row_off + d_offs, h_cur_raw, mask=d_mask)
            h_cur_f = h_cur_raw.to(tl.float32)
            w0 = tl.load(dw_ptr + dw_base + 0 * L_CUR + last_l).to(tl.float32)
            w1 = tl.load(dw_ptr + dw_base + 1 * L_CUR + last_l).to(tl.float32)
            w2 = tl.load(dw_ptr + dw_base + 2 * L_CUR + last_l).to(tl.float32)
            w3 = tl.load(dw_ptr + dw_base + 3 * L_CUR + last_l).to(tl.float32)
            acc0 += w0 * h_cur_f
            acc1 += w1 * h_cur_f
            acc2 += w2 * h_cur_f
            acc3 += w3 * h_cur_f

            if FUSE_NORM:
                inv_D = 1.0 / D
                g0 = tl.load(gamma_ptr + 0 * D + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                g1 = tl.load(gamma_ptr + 1 * D + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                g2 = tl.load(gamma_ptr + 2 * D + d_offs, mask=d_mask, other=0.0).to(tl.float32)

                if POSTNORM:
                    y_val = tl.load(y_res_ptr + row_off + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                    acc0 = acc0 + y_val
                    acc1 = acc1 + y_val
                    acc2 = acc2 + y_val

                rstd0 = tl.rsqrt(tl.sum(acc0 * acc0, axis=0) * inv_D + eps)
                rstd1 = tl.rsqrt(tl.sum(acc1 * acc1, axis=0) * inv_D + eps)
                rstd2 = tl.rsqrt(tl.sum(acc2 * acc2, axis=0) * inv_D + eps)

                tl.store(rstd_ptr + 0 * N + pid_n, rstd0)
                tl.store(rstd_ptr + 1 * N + pid_n, rstd1)
                tl.store(rstd_ptr + 2 * N + pid_n, rstd2)

                tl.store(out_ptr + 0 * plane_stride + row_off + d_offs, (acc0 * rstd0 * g0).to(out_dtype), mask=d_mask)
                tl.store(out_ptr + 1 * plane_stride + row_off + d_offs, (acc1 * rstd1 * g1).to(out_dtype), mask=d_mask)
                tl.store(out_ptr + 2 * plane_stride + row_off + d_offs, (acc2 * rstd2 * g2).to(out_dtype), mask=d_mask)

                if POSTNORM:
                    g3 = tl.load(gamma_ptr + 3 * D + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                    rstd3 = tl.rsqrt(tl.sum(acc3 * acc3, axis=0) * inv_D + eps)
                    tl.store(rstd_ptr + 3 * N + pid_n, rstd3)
                    xhat3 = acc3 * rstd3
                    tl.store(xhat3_ptr + row_off + d_offs, xhat3.to(out_dtype), mask=d_mask)
                    tl.store(out_r_ptr + row_off + d_offs, (y_val + xhat3 * g3).to(out_dtype), mask=d_mask)
                else:
                    tl.store(out_r_ptr + row_off + d_offs, acc3.to(out_dtype), mask=d_mask)
            else:
                tl.store(out_ptr + 0 * plane_stride + row_off + d_offs, acc0.to(out_dtype), mask=d_mask)
                tl.store(out_ptr + 1 * plane_stride + row_off + d_offs, acc1.to(out_dtype), mask=d_mask)
                tl.store(out_ptr + 2 * plane_stride + row_off + d_offs, acc2.to(out_dtype), mask=d_mask)
                tl.store(out_ptr + 3 * plane_stride + row_off + d_offs, acc3.to(out_dtype), mask=d_mask)
        else:
            acc0 = tl.zeros((BLOCK_D,), dtype=tl.float32)
            for l in range(last_l):
                h_val = tl.load(h_buf_ptr + l * plane_stride + row_off + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                w0 = tl.load(dw_ptr + dw_base + l).to(tl.float32)
                acc0 += w0 * h_val

            h_cur_raw = tl.load(h_cur_ptr + row_off + d_offs, mask=d_mask, other=0.0)
            if PERSIST:
                tl.store(h_buf_ptr + last_l * plane_stride + row_off + d_offs, h_cur_raw, mask=d_mask)
            w0 = tl.load(dw_ptr + dw_base + last_l).to(tl.float32)
            acc0 += w0 * h_cur_raw.to(tl.float32)
            tl.store(out_ptr + row_off + d_offs, acc0.to(out_dtype), mask=d_mask)

    @triton.jit
    def _qkv_rmsnorm_bwd_kernel(
        dout_ptr,
        d_r_ptr,
        out_ptr,
        xhat3_ptr,
        rstd_ptr,
        gamma_ptr,
        dx_ptr,
        partial_dg_ptr,
        N,
        D,
        BLOCK_D: tl.constexpr,
        IS_BF16: tl.constexpr,
        HAS_POSTNORM: tl.constexpr,
    ):
        """Zero-spill persistent RMSNorm backward for Q/K/V (+ optional PostDANorm stream 3): grid=(num_ctas, 3 or 4)."""
        bid = tl.program_id(0).to(tl.int64)
        c = tl.program_id(1).to(tl.int64)
        grid_n = tl.num_programs(0).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < D

        plane_stride = tl.cast(N, tl.int64) * D
        out_dtype = tl.bfloat16 if IS_BF16 else tl.float32
        inv_D = 1.0 / D

        g = tl.load(gamma_ptr + c * D + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        dg_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

        if HAS_POSTNORM and c == 3:
            pid_n = bid
            while pid_n < N:
                row = pid_n * D + d_offs
                do = tl.load(d_r_ptr + row, mask=d_mask, other=0.0).to(tl.float32)
                xhat = tl.load(xhat3_ptr + row, mask=d_mask, other=0.0).to(tl.float32)
                rstd = tl.load(rstd_ptr + 3 * N + pid_n)
                dg_acc += do * xhat
                do_g = do * g
                dot = tl.sum(do_g * xhat, axis=0) * inv_D
                dx = rstd * (do_g - xhat * dot)
                tl.store(dx_ptr + 3 * plane_stride + row, dx.to(out_dtype), mask=d_mask)
                pid_n += grid_n
        else:
            inv_g = tl.where(tl.abs(g) > 1e-12, 1.0 / g, 0.0)
            pid_n = bid
            while pid_n < N:
                off = c * plane_stride + pid_n * D + d_offs
                do = tl.load(dout_ptr + off, mask=d_mask, other=0.0).to(tl.float32)
                y = tl.load(out_ptr + off, mask=d_mask, other=0.0).to(tl.float32)
                rstd = tl.load(rstd_ptr + c * N + pid_n)
                xhat = y * inv_g
                dg_acc += do * xhat
                dot = tl.sum(do * y, axis=0) * inv_D
                dx = rstd * (do * g - xhat * dot)
                tl.store(dx_ptr + off, dx.to(out_dtype), mask=d_mask)
                pid_n += grid_n

        tl.store(partial_dg_ptr + (c * grid_n + bid) * D + d_offs, dg_acc, mask=d_mask)

    @triton.jit
    def _mudd_step_bwd_inplace_kernel(
        dx_qkv_ptr,
        do3_ptr,
        d_r_skip_ptr,
        dw_ptr,
        h_buf_ptr,
        h_cur_ptr,
        grad_h_buf_ptr,
        ddw_ptr,
        dh_cur_ptr,
        dy_res_ptr,
        N,
        D,
        L_CUR,
        C: tl.constexpr,
        BLOCK_D: tl.constexpr,
        IS_BF16: tl.constexpr,
        IS_LAST: tl.constexpr,
        PERSIST: tl.constexpr,
        WRITE_DY_RES: tl.constexpr,
    ):
        """Zero-spill in-place MUDD backward (only 4 live FP32 vectors -> 100% SM occupancy)."""
        pid_n = tl.program_id(0).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < D

        row_off = pid_n * D
        plane_stride = tl.cast(N, tl.int64) * D
        dw_base = pid_n * (C * L_CUR)
        out_dtype = tl.bfloat16 if IS_BF16 else tl.float32
        last_l = L_CUR - 1

        if C == 4:
            dx0 = tl.load(dx_qkv_ptr + 0 * plane_stride + row_off + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            dx1 = tl.load(dx_qkv_ptr + 1 * plane_stride + row_off + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            dx2 = tl.load(dx_qkv_ptr + 2 * plane_stride + row_off + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            dx3 = tl.load(do3_ptr + row_off + d_offs, mask=d_mask, other=0.0).to(tl.float32)

            if WRITE_DY_RES:
                d_r_skip = tl.load(d_r_skip_ptr + row_off + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                tl.store(dy_res_ptr + row_off + d_offs, (dx0 + dx1 + dx2 + d_r_skip).to(out_dtype), mask=d_mask)

            for l in range(last_l):
                h_val = tl.load(h_buf_ptr + l * plane_stride + row_off + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                w0 = tl.load(dw_ptr + dw_base + 0 * L_CUR + l).to(tl.float32)
                w1 = tl.load(dw_ptr + dw_base + 1 * L_CUR + l).to(tl.float32)
                w2 = tl.load(dw_ptr + dw_base + 2 * L_CUR + l).to(tl.float32)
                w3 = tl.load(dw_ptr + dw_base + 3 * L_CUR + l).to(tl.float32)

                tl.store(ddw_ptr + dw_base + 0 * L_CUR + l, tl.sum(dx0 * h_val, axis=0))
                tl.store(ddw_ptr + dw_base + 1 * L_CUR + l, tl.sum(dx1 * h_val, axis=0))
                tl.store(ddw_ptr + dw_base + 2 * L_CUR + l, tl.sum(dx2 * h_val, axis=0))
                tl.store(ddw_ptr + dw_base + 3 * L_CUR + l, tl.sum(dx3 * h_val, axis=0))

                dh = dx0 * w0 + dx1 * w1 + dx2 * w2 + dx3 * w3
                gh_addr = grad_h_buf_ptr + l * plane_stride + row_off + d_offs
                if IS_LAST:
                    tl.store(gh_addr, dh.to(out_dtype), mask=d_mask)
                else:
                    prev = tl.load(gh_addr, mask=d_mask, other=0.0).to(tl.float32)
                    tl.store(gh_addr, (prev + dh).to(out_dtype), mask=d_mask)

            # Last slice `l = last_l`: read persisted `h_buf[last_l]` or non-persisted `h_cur_ptr`
            if PERSIST:
                h_val = tl.load(h_buf_ptr + last_l * plane_stride + row_off + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            else:
                h_val = tl.load(h_cur_ptr + row_off + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            w0 = tl.load(dw_ptr + dw_base + 0 * L_CUR + last_l).to(tl.float32)
            w1 = tl.load(dw_ptr + dw_base + 1 * L_CUR + last_l).to(tl.float32)
            w2 = tl.load(dw_ptr + dw_base + 2 * L_CUR + last_l).to(tl.float32)
            w3 = tl.load(dw_ptr + dw_base + 3 * L_CUR + last_l).to(tl.float32)
            tl.store(ddw_ptr + dw_base + 0 * L_CUR + last_l, tl.sum(dx0 * h_val, axis=0))
            tl.store(ddw_ptr + dw_base + 1 * L_CUR + last_l, tl.sum(dx1 * h_val, axis=0))
            tl.store(ddw_ptr + dw_base + 2 * L_CUR + last_l, tl.sum(dx2 * h_val, axis=0))
            tl.store(ddw_ptr + dw_base + 3 * L_CUR + last_l, tl.sum(dx3 * h_val, axis=0))
            dh = dx0 * w0 + dx1 * w1 + dx2 * w2 + dx3 * w3
            if IS_LAST or (not PERSIST):
                tl.store(dh_cur_ptr + row_off + d_offs, dh.to(out_dtype), mask=d_mask)
            else:
                prev = tl.load(grad_h_buf_ptr + last_l * plane_stride + row_off + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                tl.store(dh_cur_ptr + row_off + d_offs, (prev + dh).to(out_dtype), mask=d_mask)
        else:
            do0 = tl.load(dx_qkv_ptr + row_off + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            for l in range(last_l):
                h_val = tl.load(h_buf_ptr + l * plane_stride + row_off + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                w0 = tl.load(dw_ptr + dw_base + l).to(tl.float32)
                tl.store(ddw_ptr + dw_base + l, tl.sum(do0 * h_val, axis=0))
                dh = do0 * w0
                gh_addr = grad_h_buf_ptr + l * plane_stride + row_off + d_offs
                if IS_LAST:
                    tl.store(gh_addr, dh.to(out_dtype), mask=d_mask)
                else:
                    prev = tl.load(gh_addr, mask=d_mask, other=0.0).to(tl.float32)
                    tl.store(gh_addr, (prev + dh).to(out_dtype), mask=d_mask)

            if PERSIST:
                h_val = tl.load(h_buf_ptr + last_l * plane_stride + row_off + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            else:
                h_val = tl.load(h_cur_ptr + row_off + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            w0 = tl.load(dw_ptr + dw_base + last_l).to(tl.float32)
            tl.store(ddw_ptr + dw_base + last_l, tl.sum(do0 * h_val, axis=0))
            dh = do0 * w0
            if IS_LAST or (not PERSIST):
                tl.store(dh_cur_ptr + row_off + d_offs, dh.to(out_dtype), mask=d_mask)
            else:
                prev = tl.load(grad_h_buf_ptr + last_l * plane_stride + row_off + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                tl.store(dh_cur_ptr + row_off + d_offs, (prev + dh).to(out_dtype), mask=d_mask)


# ==============================================================================
# 3. Custom Ops & SSA Autograd Chain (`mudd_init_chain` / `mudd_persist_slot` / `mudd_step_chain`)
# ==============================================================================

def _can_use_triton_chain(h_cur: torch.Tensor, dw: torch.Tensor, C: int) -> bool:
    return (
        HAS_TRITON
        and h_cur.is_cuda
        and dw.is_cuda
        and h_cur.dtype in (torch.bfloat16, torch.float32)
        and dw.dtype in (torch.bfloat16, torch.float32)
        and C in (1, 4)
        and h_cur.shape[1] <= 4096
    )


def _write_buf_slot(buf: torch.Tensor, src: torch.Tensor, slot: int) -> None:
    if buf.is_cuda:
        buf[slot].copy_(src)
    else:
        buf.detach().numpy()[slot] = src.detach().numpy()


@torch.library.custom_op("mudd_train::persist_slot", mutates_args=())
def _persist_slot_op(
    x_pass: torch.Tensor,
    h_slot: torch.Tensor,
    h_buf: torch.Tensor,
    grad_h_buf: torch.Tensor,
    slot: int,
) -> torch.Tensor:
    _write_buf_slot(h_buf, h_slot.contiguous(), slot)
    return x_pass.clone()


@_persist_slot_op.register_fake
def _(
    x_pass: torch.Tensor,
    h_slot: torch.Tensor,
    h_buf: torch.Tensor,
    grad_h_buf: torch.Tensor,
    slot: int,
) -> torch.Tensor:
    return torch.empty_like(x_pass)


@torch.library.custom_op("mudd_train::read_grad_slot", mutates_args=())
def _read_grad_slot_op(grad_h_buf: torch.Tensor, dep: torch.Tensor, slot: int) -> torch.Tensor:
    return grad_h_buf[slot].clone()


@_read_grad_slot_op.register_fake
def _(grad_h_buf: torch.Tensor, dep: torch.Tensor, slot: int) -> torch.Tensor:
    return grad_h_buf.new_empty((grad_h_buf.shape[1], grad_h_buf.shape[2]))


def _persist_slot_setup(ctx, inputs, output):
    _x_pass, _h_slot, _h_buf, grad_h_buf, slot = inputs
    ctx.save_for_backward(grad_h_buf)
    ctx.slot = slot


def _persist_slot_backward(ctx, d_x_pass):
    (grad_h_buf,) = ctx.saved_tensors
    return d_x_pass, _read_grad_slot_op(grad_h_buf, d_x_pass, ctx.slot), None, None, None


_persist_slot_op.register_autograd(_persist_slot_backward, setup_context=_persist_slot_setup)


@torch.library.custom_op("mudd_train::step_chain", mutates_args=())
def _step_chain_op(
    h_cur: torch.Tensor,
    dw: torch.Tensor,
    h_buf: torch.Tensor,
    grad_h_buf: torch.Tensor,
    idx: int,
    is_last: bool,
    persist: bool,
) -> torch.Tensor:
    h_cur_c = h_cur.contiguous()
    dw_c = dw.contiguous()
    N, C, L_cur = dw_c.shape
    D = h_cur_c.shape[1]
    out = h_cur_c.new_empty((C, N, D))

    if _can_use_triton_chain(h_cur_c, dw_c, C):
        block_d = _next_pow2(D)
        warps = _select_warps(block_d)
        _mudd_step_fwd_kernel[(N,)](
            h_buf,
            h_cur_c,
            h_cur_c,  # unused y_res_ptr
            dw_c,
            out,
            out,      # unused out_r_ptr
            out,      # unused xhat3_ptr
            h_buf,    # unused gamma_ptr
            h_buf,    # unused rstd_ptr
            N,
            D,
            0.0,
            L_CUR=L_cur,
            C=C,
            BLOCK_D=block_d,
            IS_BF16=(h_cur_c.dtype == torch.bfloat16),
            FUSE_NORM=False,
            POSTNORM=False,
            PERSIST=persist,
            num_warps=warps,
        )
        return out

    if persist:
        _write_buf_slot(h_buf, h_cur_c, idx)
    acc = torch.zeros((C, N, D), device=h_cur_c.device, dtype=torch.float32)
    dw_f = dw_c.float()
    for l in range(L_cur - 1):
        acc.add_(dw_f[:, :, l].t().unsqueeze(-1) * h_buf[l].float().unsqueeze(0))
    acc.add_(dw_f[:, :, L_cur - 1].t().unsqueeze(-1) * h_cur_c.float().unsqueeze(0))
    return acc.to(h_cur_c.dtype)


@_step_chain_op.register_fake
def _(
    h_cur: torch.Tensor,
    dw: torch.Tensor,
    h_buf: torch.Tensor,
    grad_h_buf: torch.Tensor,
    idx: int,
    is_last: bool,
    persist: bool,
) -> torch.Tensor:
    return h_cur.new_empty((dw.shape[1], h_cur.shape[0], h_cur.shape[1]))


@torch.library.custom_op("mudd_train::step_bwd", mutates_args=("ddw_out",))
def _step_bwd_op(
    dout: torch.Tensor,
    dw: torch.Tensor,
    h_buf: torch.Tensor,
    h_cur: torch.Tensor,
    grad_h_buf: torch.Tensor,
    ddw_out: torch.Tensor,
    idx: int,
    is_last: bool,
    persist: bool,
) -> torch.Tensor:
    dout_c = dout.contiguous()
    dw_c = dw.contiguous()
    h_cur_c = h_cur.contiguous()
    N, C, L_cur = dw_c.shape
    D = h_buf.shape[2]
    ddw = ddw_out if ddw_out.dtype == torch.float32 else torch.empty((N, C, L_cur), device=dw_c.device, dtype=torch.float32)
    dh_cur = h_buf.new_empty((N, D))

    if _can_use_triton_chain(h_buf[0], dw_c, C) and dout_c.dtype == h_buf.dtype:
        block_d = _next_pow2(D)
        warps = _select_warps(block_d)
        do3_ptr = dout_c[3] if C == 4 else dout_c[0]
        _mudd_step_bwd_inplace_kernel[(N,)](
            dout_c,
            do3_ptr,
            do3_ptr,  # unused d_r_skip_ptr
            dw_c,
            h_buf,
            h_cur_c,
            grad_h_buf,
            ddw,
            dh_cur,
            dh_cur,   # unused dy_res_ptr
            N,
            D,
            L_CUR=L_cur,
            C=C,
            BLOCK_D=block_d,
            IS_BF16=(h_buf.dtype == torch.bfloat16),
            IS_LAST=is_last,
            PERSIST=persist,
            WRITE_DY_RES=False,
            num_warps=warps,
        )
        if ddw is not ddw_out:
            ddw_out.copy_(ddw)
        return dh_cur

    dout_f = dout_c.float()
    dw_f = dw_c.float()
    for l in range(L_cur):
        h_l = (h_buf[l] if (l < idx or persist) else h_cur_c).float()
        ddw[:, :, l] = (dout_f * h_l.unsqueeze(0)).sum(dim=-1).t()
        dh = (dout_f * dw_f[:, :, l].t().unsqueeze(-1)).sum(dim=0).to(h_buf.dtype)
        if l < idx:
            if is_last:
                _write_buf_slot(grad_h_buf, dh, l)
            else:
                if grad_h_buf.is_cuda:
                    grad_h_buf[l].add_(dh)
                else:
                    grad_h_buf.detach().numpy()[l] += dh.detach().numpy()
        else:
            if is_last or not persist:
                dh_cur.copy_(dh)
            else:
                dh_cur.copy_(grad_h_buf[idx] + dh)
    if ddw is not ddw_out:
        ddw_out.copy_(ddw)
    return dh_cur


@_step_bwd_op.register_fake
def _(
    dout: torch.Tensor,
    dw: torch.Tensor,
    h_buf: torch.Tensor,
    h_cur: torch.Tensor,
    grad_h_buf: torch.Tensor,
    ddw_out: torch.Tensor,
    idx: int,
    is_last: bool,
    persist: bool,
) -> torch.Tensor:
    return h_buf.new_empty((h_buf.shape[1], h_buf.shape[2]))


def _step_chain_setup(ctx, inputs, output):
    h_cur, dw, h_buf, grad_h_buf, idx, is_last, persist = inputs
    if persist:
        ctx.save_for_backward(dw, h_buf, h_buf[0], grad_h_buf)
    else:
        ctx.save_for_backward(dw, h_buf, h_cur, grad_h_buf)
    ctx.idx = idx
    ctx.is_last = is_last
    ctx.persist = persist


def _step_chain_backward(ctx, dout):
    dw, h_buf, h_cur_saved, grad_h_buf = ctx.saved_tensors
    ddw = torch.empty_like(dw)
    dh_cur = _step_bwd_op(dout, dw, h_buf, h_cur_saved, grad_h_buf, ddw, ctx.idx, ctx.is_last, ctx.persist)
    return dh_cur, ddw, None, None, None, None, None


_step_chain_op.register_autograd(_step_chain_backward, setup_context=_step_chain_setup)


@torch.library.custom_op("mudd_train::step_norm_chain", mutates_args=())
def _step_norm_chain_op(
    h_cur: torch.Tensor,
    dw: torch.Tensor,
    gamma: torch.Tensor,
    rstd: torch.Tensor,
    h_buf: torch.Tensor,
    grad_h_buf: torch.Tensor,
    eps: float,
    idx: int,
    is_last: bool,
    persist: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return `(nqkv: [3, N, D], xr: [N, D])` directly (eliminates `select_backward` copies)."""
    h_cur_c = h_cur.contiguous()
    dw_c = dw.contiguous()
    gamma_c = gamma.contiguous()
    N, C, L_cur = dw_c.shape
    D = h_cur_c.shape[1]
    out_qkv = h_cur_c.new_empty((3, N, D))
    out_r = h_cur_c.new_empty((N, D))

    if C == 4 and _can_use_triton_chain(h_cur_c, dw_c, C):
        block_d = _next_pow2(D)
        warps = _select_warps(block_d)
        _mudd_step_fwd_kernel[(N,)](
            h_buf,
            h_cur_c,
            h_cur_c,  # unused y_res_ptr
            dw_c,
            out_qkv,
            out_r,
            out_r,    # unused xhat3_ptr
            gamma_c,
            rstd,
            N,
            D,
            eps,
            L_CUR=L_cur,
            C=4,
            BLOCK_D=block_d,
            IS_BF16=(h_cur_c.dtype == torch.bfloat16),
            FUSE_NORM=True,
            POSTNORM=False,
            PERSIST=persist,
            num_warps=warps,
        )
        return out_qkv, out_r

    if persist:
        _write_buf_slot(h_buf, h_cur_c, idx)
    acc = torch.zeros((C, N, D), device=h_cur_c.device, dtype=torch.float32)
    dw_f = dw_c.float()
    for l in range(L_cur - 1):
        acc.add_(dw_f[:, :, l].t().unsqueeze(-1) * h_buf[l].float().unsqueeze(0))
    acc.add_(dw_f[:, :, L_cur - 1].t().unsqueeze(-1) * h_cur_c.float().unsqueeze(0))
    for c in range(3):
        r = torch.rsqrt(acc[c].pow(2).mean(dim=-1) + eps)
        _write_buf_slot(rstd, r, c)
        out_qkv[c] = (acc[c] * r.unsqueeze(-1) * gamma_c[c].float()).to(h_cur_c.dtype)
    out_r.copy_(acc[3].to(h_cur_c.dtype))
    return out_qkv, out_r


@_step_norm_chain_op.register_fake
def _(
    h_cur: torch.Tensor,
    dw: torch.Tensor,
    gamma: torch.Tensor,
    rstd: torch.Tensor,
    h_buf: torch.Tensor,
    grad_h_buf: torch.Tensor,
    eps: float,
    idx: int,
    is_last: bool,
    persist: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    return h_cur.new_empty((3, h_cur.shape[0], h_cur.shape[1])), h_cur.new_empty((h_cur.shape[0], h_cur.shape[1]))


@torch.library.custom_op("mudd_train::step_norm_bwd", mutates_args=("ddw_out", "dgamma_out"))
def _step_norm_bwd_op(
    d_qkv: torch.Tensor,
    d_r: torch.Tensor,
    out_qkv: torch.Tensor,
    rstd: torch.Tensor,
    gamma: torch.Tensor,
    dw: torch.Tensor,
    h_buf: torch.Tensor,
    h_cur: torch.Tensor,
    grad_h_buf: torch.Tensor,
    ddw_out: torch.Tensor,
    dgamma_out: torch.Tensor,
    idx: int,
    is_last: bool,
    persist: bool,
) -> torch.Tensor:
    d_qkv_c = d_qkv.contiguous()
    d_r_c = d_r.contiguous()
    out_qkv_c = out_qkv.contiguous()
    gamma_c = gamma.contiguous()
    dw_c = dw.contiguous()
    h_cur_c = h_cur.contiguous()
    N, C, L_cur = dw_c.shape
    D = h_buf.shape[2]
    ddw = ddw_out if ddw_out.dtype == torch.float32 else torch.empty((N, C, L_cur), device=dw_c.device, dtype=torch.float32)
    dh_cur = h_buf.new_empty((N, D))

    if C == 4 and _can_use_triton_chain(h_buf[0], dw_c, C) and d_qkv_c.dtype == h_buf.dtype:
        block_d = _next_pow2(D)
        warps = _select_warps(block_d)
        # Step 1: Zero-spill persistent Q/K/V RMSNorm backward (grid=(num_ctas, 3), 24 regs/thread)
        num_ctas = min(N, 216)
        dx_qkv = h_buf.new_empty((3, N, D))
        partial_dg = torch.empty((3, num_ctas, D), device=h_buf.device, dtype=torch.float32)
        _qkv_rmsnorm_bwd_kernel[(num_ctas, 3)](
            d_qkv_c,
            d_r_c,      # unused d_r_ptr
            out_qkv_c,
            out_qkv_c,  # unused xhat3_ptr
            rstd,
            gamma_c,
            dx_qkv,
            partial_dg,
            N,
            D,
            BLOCK_D=block_d,
            IS_BF16=(h_buf.dtype == torch.bfloat16),
            HAS_POSTNORM=False,
            num_warps=warps,
        )
        dgamma_out.copy_(partial_dg.sum(dim=1))

        # Step 2: Zero-spill in-place MUDD backward (only 4 live FP32 vectors -> 100% SM occupancy)
        _mudd_step_bwd_inplace_kernel[(N,)](
            dx_qkv,
            d_r_c,
            d_r_c,   # unused d_r_skip_ptr
            dw_c,
            h_buf,
            h_cur_c,
            grad_h_buf,
            ddw,
            dh_cur,
            dh_cur,  # unused dy_res_ptr
            N,
            D,
            L_CUR=L_cur,
            C=4,
            BLOCK_D=block_d,
            IS_BF16=(h_buf.dtype == torch.bfloat16),
            IS_LAST=is_last,
            PERSIST=persist,
            WRITE_DY_RES=False,
            num_warps=warps,
        )
        if ddw is not ddw_out:
            ddw_out.copy_(ddw)
        return dh_cur

    d_qkv_f = d_qkv_c.float()
    dw_f = dw_c.float()
    g_f = gamma_c.float()
    dx = torch.empty((4, N, D), device=h_buf.device, dtype=torch.float32)
    d_gamma = torch.empty((3, D), device=h_buf.device, dtype=torch.float32)
    for c in range(3):
        y_c = out_qkv_c[c].float()
        inv_g = torch.where(g_f[c].abs() > 1e-12, 1.0 / g_f[c], torch.zeros_like(g_f[c]))
        xhat = y_c * inv_g
        d_gamma[c] = (d_qkv_f[c] * xhat).sum(dim=0)
        dot = (d_qkv_f[c] * y_c).mean(dim=-1, keepdim=True)
        dx[c] = rstd[c].unsqueeze(-1) * (d_qkv_f[c] * g_f[c] - xhat * dot)
    dx[3] = d_r_c.float()

    for l in range(L_cur):
        h_l = (h_buf[l] if (l < idx or persist) else h_cur_c).float()
        ddw[:, :, l] = (dx * h_l.unsqueeze(0)).sum(dim=-1).t()
        dh = (dx * dw_f[:, :, l].t().unsqueeze(-1)).sum(dim=0).to(h_buf.dtype)
        if l < idx:
            if is_last:
                _write_buf_slot(grad_h_buf, dh, l)
            else:
                if grad_h_buf.is_cuda:
                    grad_h_buf[l].add_(dh)
                else:
                    grad_h_buf.detach().numpy()[l] += dh.detach().numpy()
        else:
            if is_last or not persist:
                dh_cur.copy_(dh)
            else:
                dh_cur.copy_(grad_h_buf[idx] + dh)
    dgamma_out.copy_(d_gamma)
    if ddw is not ddw_out:
        ddw_out.copy_(ddw)
    return dh_cur


@_step_norm_bwd_op.register_fake
def _(
    d_qkv: torch.Tensor,
    d_r: torch.Tensor,
    out_qkv: torch.Tensor,
    rstd: torch.Tensor,
    gamma: torch.Tensor,
    dw: torch.Tensor,
    h_buf: torch.Tensor,
    h_cur: torch.Tensor,
    grad_h_buf: torch.Tensor,
    ddw_out: torch.Tensor,
    dgamma_out: torch.Tensor,
    idx: int,
    is_last: bool,
    persist: bool,
) -> torch.Tensor:
    return h_buf.new_empty((h_buf.shape[1], h_buf.shape[2]))


def _step_norm_chain_setup(ctx, inputs, output):
    h_cur, dw, gamma, rstd, h_buf, grad_h_buf, _eps, idx, is_last, persist = inputs
    out_qkv, _out_r = output
    if persist:
        ctx.save_for_backward(out_qkv, rstd, gamma, dw, h_buf, h_buf[0], grad_h_buf)
    else:
        ctx.save_for_backward(out_qkv, rstd, gamma, dw, h_buf, h_cur, grad_h_buf)
    ctx.idx = idx
    ctx.is_last = is_last
    ctx.persist = persist


def _step_norm_chain_backward(ctx, d_qkv, d_r):
    out_qkv, rstd, gamma, dw, h_buf, h_cur_saved, grad_h_buf = ctx.saved_tensors
    ddw = torch.empty_like(dw)
    d_gamma = torch.empty_like(gamma)
    dh_cur = _step_norm_bwd_op(
        d_qkv, d_r, out_qkv, rstd, gamma, dw, h_buf, h_cur_saved, grad_h_buf, ddw, d_gamma, ctx.idx, ctx.is_last, ctx.persist
    )
    return dh_cur, ddw, d_gamma, None, None, None, None, None, None, None


_step_norm_chain_op.register_autograd(_step_norm_chain_backward, setup_context=_step_norm_chain_setup)


@torch.library.custom_op("mudd_train::step_prepost_norm_chain", mutates_args=())
def _step_prepost_norm_chain_op(
    h_cur: torch.Tensor,
    y_res: torch.Tensor,
    dw: torch.Tensor,
    gamma: torch.Tensor,
    rstd: torch.Tensor,
    xhat3: torch.Tensor,
    h_buf: torch.Tensor,
    grad_h_buf: torch.Tensor,
    eps: float,
    idx: int,
    is_last: bool,
    persist: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused PrePostDANorm + Q/K/V RMSNorm: returns `(nqkv: [3, N, D], xr: [N, D])` directly."""
    h_cur_c = h_cur.contiguous()
    y_res_c = y_res.contiguous()
    dw_c = dw.contiguous()
    gamma_c = gamma.contiguous()
    N, C, L_cur = dw_c.shape
    D = h_cur_c.shape[1]
    out_qkv = h_cur_c.new_empty((3, N, D))
    out_r = h_cur_c.new_empty((N, D))

    if C == 4 and _can_use_triton_chain(h_cur_c, dw_c, C):
        block_d = _next_pow2(D)
        warps = _select_warps(block_d)
        _mudd_step_fwd_kernel[(N,)](
            h_buf,
            h_cur_c,
            y_res_c,
            dw_c,
            out_qkv,
            out_r,
            xhat3,
            gamma_c,
            rstd,
            N,
            D,
            eps,
            L_CUR=L_cur,
            C=4,
            BLOCK_D=block_d,
            IS_BF16=(h_cur_c.dtype == torch.bfloat16),
            FUSE_NORM=True,
            POSTNORM=True,
            PERSIST=persist,
            num_warps=warps,
        )
        return out_qkv, out_r

    if persist:
        _write_buf_slot(h_buf, h_cur_c, idx)
    acc = torch.zeros((C, N, D), device=h_cur_c.device, dtype=torch.float32)
    dw_f = dw_c.float()
    for l in range(L_cur - 1):
        acc.add_(dw_f[:, :, l].t().unsqueeze(-1) * h_buf[l].float().unsqueeze(0))
    acc.add_(dw_f[:, :, L_cur - 1].t().unsqueeze(-1) * h_cur_c.float().unsqueeze(0))
    y_f = y_res_c.float()
    for c in range(3):
        s_c = acc[c] + y_f
        r = torch.rsqrt(s_c.pow(2).mean(dim=-1) + eps)
        _write_buf_slot(rstd, r, c)
        out_qkv[c] = (s_c * r.unsqueeze(-1) * gamma_c[c].float()).to(h_cur_c.dtype)
    r3 = torch.rsqrt(acc[3].pow(2).mean(dim=-1) + eps)
    _write_buf_slot(rstd, r3, 3)
    xh3 = (acc[3] * r3.unsqueeze(-1)).to(h_cur_c.dtype)
    if xhat3.is_cuda:
        xhat3.copy_(xh3)
    else:
        xhat3.detach().numpy()[:] = xh3.detach().numpy()
    out_r.copy_((y_f + xh3.float() * gamma_c[3].float()).to(h_cur_c.dtype))
    return out_qkv, out_r


@_step_prepost_norm_chain_op.register_fake
def _(
    h_cur: torch.Tensor,
    y_res: torch.Tensor,
    dw: torch.Tensor,
    gamma: torch.Tensor,
    rstd: torch.Tensor,
    xhat3: torch.Tensor,
    h_buf: torch.Tensor,
    grad_h_buf: torch.Tensor,
    eps: float,
    idx: int,
    is_last: bool,
    persist: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    return h_cur.new_empty((3, h_cur.shape[0], h_cur.shape[1])), h_cur.new_empty((h_cur.shape[0], h_cur.shape[1]))


@torch.library.custom_op("mudd_train::step_prepost_norm_bwd", mutates_args=("dy_res_out", "ddw_out", "dgamma_out"))
def _step_prepost_norm_bwd_op(
    d_qkv: torch.Tensor,
    d_r: torch.Tensor,
    out_qkv: torch.Tensor,
    xhat3: torch.Tensor,
    rstd: torch.Tensor,
    gamma: torch.Tensor,
    dw: torch.Tensor,
    h_buf: torch.Tensor,
    h_cur: torch.Tensor,
    grad_h_buf: torch.Tensor,
    dy_res_out: torch.Tensor,
    ddw_out: torch.Tensor,
    dgamma_out: torch.Tensor,
    idx: int,
    is_last: bool,
    persist: bool,
) -> torch.Tensor:
    d_qkv_c = d_qkv.contiguous()
    d_r_c = d_r.contiguous()
    out_qkv_c = out_qkv.contiguous()
    xhat3_c = xhat3.contiguous()
    gamma_c = gamma.contiguous()
    dw_c = dw.contiguous()
    h_cur_c = h_cur.contiguous()
    N, C, L_cur = dw_c.shape
    D = h_buf.shape[2]
    ddw = ddw_out if ddw_out.dtype == torch.float32 else torch.empty((N, C, L_cur), device=dw_c.device, dtype=torch.float32)
    dh_cur = h_buf.new_empty((N, D))

    if C == 4 and _can_use_triton_chain(h_buf[0], dw_c, C) and d_qkv_c.dtype == h_buf.dtype:
        block_d = _next_pow2(D)
        warps = _select_warps(block_d)
        # Step 1: Zero-spill persistent RMSNorm backward for all 4 streams (Q, K, V attention_norms + R post_norm)
        num_ctas = min(N, 216)
        dx_all = h_buf.new_empty((4, N, D))
        partial_dg = torch.empty((4, num_ctas, D), device=h_buf.device, dtype=torch.float32)
        _qkv_rmsnorm_bwd_kernel[(num_ctas, 4)](
            d_qkv_c,
            d_r_c,
            out_qkv_c,
            xhat3_c,
            rstd,
            gamma_c,
            dx_all,
            partial_dg,
            N,
            D,
            BLOCK_D=block_d,
            IS_BF16=(h_buf.dtype == torch.bfloat16),
            HAS_POSTNORM=True,
            num_warps=warps,
        )
        dgamma_out.copy_(partial_dg.sum(dim=1))

        # Step 2: Zero-spill in-place MUDD backward + fused `dy_res = dx0 + dx1 + dx2 + d_r`
        _mudd_step_bwd_inplace_kernel[(N,)](
            dx_all,
            dx_all[3],
            d_r_c,
            dw_c,
            h_buf,
            h_cur_c,
            grad_h_buf,
            ddw,
            dh_cur,
            dy_res_out,
            N,
            D,
            L_CUR=L_cur,
            C=4,
            BLOCK_D=block_d,
            IS_BF16=(h_buf.dtype == torch.bfloat16),
            IS_LAST=is_last,
            PERSIST=persist,
            WRITE_DY_RES=True,
            num_warps=warps,
        )
        if ddw is not ddw_out:
            ddw_out.copy_(ddw)
        return dh_cur

    d_qkv_f = d_qkv_c.float()
    d_r_f = d_r_c.float()
    dw_f = dw_c.float()
    g_f = gamma_c.float()
    dx = torch.empty((4, N, D), device=h_buf.device, dtype=torch.float32)
    d_gamma = torch.empty((4, D), device=h_buf.device, dtype=torch.float32)
    for c in range(3):
        y_c = out_qkv_c[c].float()
        inv_g = torch.where(g_f[c].abs() > 1e-12, 1.0 / g_f[c], torch.zeros_like(g_f[c]))
        xhat = y_c * inv_g
        d_gamma[c] = (d_qkv_f[c] * xhat).sum(dim=0)
        dot = (d_qkv_f[c] * y_c).mean(dim=-1, keepdim=True)
        dx[c] = rstd[c].unsqueeze(-1) * (d_qkv_f[c] * g_f[c] - xhat * dot)
    xh3_f = xhat3_c.float()
    d_gamma[3] = (d_r_f * xh3_f).sum(dim=0)
    do3_g = d_r_f * g_f[3]
    dot3 = (do3_g * xh3_f).mean(dim=-1, keepdim=True)
    dx[3] = rstd[3].unsqueeze(-1) * (do3_g - xh3_f * dot3)

    dy_res_out.copy_((dx[0] + dx[1] + dx[2] + d_r_f).to(dy_res_out.dtype))
    for l in range(L_cur):
        h_l = (h_buf[l] if (l < idx or persist) else h_cur_c).float()
        ddw[:, :, l] = (dx * h_l.unsqueeze(0)).sum(dim=-1).t()
        dh = (dx * dw_f[:, :, l].t().unsqueeze(-1)).sum(dim=0).to(h_buf.dtype)
        if l < idx:
            if is_last:
                _write_buf_slot(grad_h_buf, dh, l)
            else:
                if grad_h_buf.is_cuda:
                    grad_h_buf[l].add_(dh)
                else:
                    grad_h_buf.detach().numpy()[l] += dh.detach().numpy()
        else:
            if is_last or not persist:
                dh_cur.copy_(dh)
            else:
                dh_cur.copy_(grad_h_buf[idx] + dh)
    dgamma_out.copy_(d_gamma)
    if ddw is not ddw_out:
        ddw_out.copy_(ddw)
    return dh_cur


@_step_prepost_norm_bwd_op.register_fake
def _(
    d_qkv: torch.Tensor,
    d_r: torch.Tensor,
    out_qkv: torch.Tensor,
    xhat3: torch.Tensor,
    rstd: torch.Tensor,
    gamma: torch.Tensor,
    dw: torch.Tensor,
    h_buf: torch.Tensor,
    h_cur: torch.Tensor,
    grad_h_buf: torch.Tensor,
    dy_res_out: torch.Tensor,
    ddw_out: torch.Tensor,
    dgamma_out: torch.Tensor,
    idx: int,
    is_last: bool,
    persist: bool,
) -> torch.Tensor:
    return h_buf.new_empty((h_buf.shape[1], h_buf.shape[2]))


def _step_prepost_norm_chain_setup(ctx, inputs, output):
    h_cur, _y_res, dw, gamma, rstd, xhat3, h_buf, grad_h_buf, _eps, idx, is_last, persist = inputs
    out_qkv, _out_r = output
    if persist:
        ctx.save_for_backward(out_qkv, xhat3, rstd, gamma, dw, h_buf, h_buf[0], grad_h_buf)
    else:
        ctx.save_for_backward(out_qkv, xhat3, rstd, gamma, dw, h_buf, h_cur, grad_h_buf)
    ctx.idx = idx
    ctx.is_last = is_last
    ctx.persist = persist


def _step_prepost_norm_chain_backward(ctx, d_qkv, d_r):
    out_qkv, xhat3, rstd, gamma, dw, h_buf, h_cur_saved, grad_h_buf = ctx.saved_tensors
    dy_res = torch.empty_like(d_r)
    ddw = torch.empty_like(dw)
    d_gamma = torch.empty_like(gamma)
    dh_cur = _step_prepost_norm_bwd_op(
        d_qkv, d_r, out_qkv, xhat3, rstd, gamma, dw, h_buf, h_cur_saved, grad_h_buf,
        dy_res, ddw, d_gamma, ctx.idx, ctx.is_last, ctx.persist,
    )
    return dh_cur, dy_res, ddw, d_gamma, None, None, None, None, None, None, None, None


_step_prepost_norm_chain_op.register_autograd(
    _step_prepost_norm_chain_backward, setup_context=_step_prepost_norm_chain_setup
)


def _register_inductor_fallbacks() -> None:
    """Register explicit Inductor fallbacks via `make_fallback` (uses `register_fake` meta & skips `implicit_fallbacks` IR string formatting)."""
    try:
        from torch._inductor import lowering as _ind_lowering

        for op_name in (
            "persist_slot",
            "read_grad_slot",
            "step_chain",
            "step_bwd",
            "step_norm_chain",
            "step_norm_bwd",
            "step_prepost_norm_chain",
            "step_prepost_norm_bwd",
        ):
            op_overload = getattr(torch.ops.mudd_train, op_name).default
            if op_overload not in _ind_lowering.lowerings:
                _ind_lowering.make_fallback(op_overload)
    except Exception:
        pass


_register_inductor_fallbacks()


def mudd_init_chain(
    x_for_block0: torch.Tensor, h0: torch.Tensor, num_slots: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Allocate contiguous `(h_buf, grad_h_buf)` of shape `[num_slots, N, D]` and write `h0` to slot 0."""
    N, D = h0.shape
    h_buf = torch.empty((num_slots, N, D), device=h0.device, dtype=h0.dtype)
    grad_h_buf = torch.empty((num_slots, N, D), device=h0.device, dtype=h0.dtype)
    x_b0 = _persist_slot_op(x_for_block0, h0, h_buf, grad_h_buf, 0)
    return x_b0, h_buf, grad_h_buf


def mudd_persist_slot(
    x_pass: torch.Tensor,
    h_slot: torch.Tensor,
    h_buf: torch.Tensor,
    grad_h_buf: torch.Tensor,
    slot: int,
) -> torch.Tensor:
    """Persist `h_slot` into `h_buf[slot]` on a non-DA block (used when `dense_dilation < dense_period`)."""
    return _persist_slot_op(x_pass, h_slot, h_buf, grad_h_buf, slot)


def mudd_step_chain(
    h_cur: torch.Tensor,
    dw: torch.Tensor,
    h_buf: torch.Tensor,
    grad_h_buf: torch.Tensor,
    idx: int,
    is_last: bool,
    persist: bool = True,
    qkv_norm_weight: Optional[torch.Tensor] = None,
    y_res: Optional[torch.Tensor] = None,
    norm_eps: float = 1e-6,
):
    """Execute fused `h_buf[idx] = h_cur` (if `persist`) + MUDD weighted sum (+ optional fused Q/K/V & PostDA RMSNorm)."""
    if qkv_norm_weight is not None:
        if y_res is not None:
            rstd = torch.empty((4, h_cur.shape[0]), device=h_cur.device, dtype=torch.float32)
            xhat3 = torch.empty_like(h_cur)
            return _step_prepost_norm_chain_op(
                h_cur, y_res, dw, qkv_norm_weight, rstd, xhat3, h_buf, grad_h_buf, norm_eps, idx, is_last, persist
            )
        rstd = torch.empty((3, h_cur.shape[0]), device=h_cur.device, dtype=torch.float32)
        return _step_norm_chain_op(
            h_cur, dw, qkv_norm_weight, rstd, h_buf, grad_h_buf, norm_eps, idx, is_last, persist
        )
    return _step_chain_op(h_cur, dw, h_buf, grad_h_buf, idx, is_last, persist)


# ==============================================================================
# 4. Standalone Helper (`mudd_wsum_triton`) for Direct Unit Testing / Ad-hoc Use
# ==============================================================================

def mudd_wsum_triton(dw: torch.Tensor, hids: Sequence[torch.Tensor]) -> torch.Tensor:
    """Standalone helper computing `out[c, n, d] = sum_l dw[n, c, l] * hids[l][n, d]` via the Triton chain."""
    L_cur = len(hids)
    N, D = hids[0].shape
    h_buf = torch.empty((L_cur, N, D), device=hids[0].device, dtype=hids[0].dtype)
    grad_h_buf = torch.empty((L_cur, N, D), device=hids[0].device, dtype=hids[0].dtype)
    h_buf_list = list(hids)

    class _StandaloneChain(torch.autograd.Function):
        @staticmethod
        def forward(ctx, dw_in, *hs):
            for l in range(L_cur - 1):
                _write_buf_slot(h_buf, hs[l].contiguous(), l)
            out = _step_chain_op(hs[-1], dw_in, h_buf, grad_h_buf, L_cur - 1, True, True)
            ctx.save_for_backward(dw_in)
            return out

        @staticmethod
        def backward(ctx, dout):
            (dw_in,) = ctx.saved_tensors
            ddw = torch.empty_like(dw_in)
            dh_last = _step_bwd_op(dout, dw_in, h_buf, h_buf[0], grad_h_buf, ddw, L_cur - 1, True, True)
            dhids = [grad_h_buf[l].clone() for l in range(L_cur - 1)] + [dh_last]
            return (ddw, *dhids)

    return _StandaloneChain.apply(dw, *h_buf_list)
