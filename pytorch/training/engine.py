"""Fused PyTorch/Triton training engine for MUDDFormer & Transformer++ (`--no-mudd`).

Wraps a live HuggingFace `MUDDFormer` instance without copying parameters so DDP, AdamW, and
`hf_model.save_pretrained()` operate directly on the standard HF weights:
  - FlashAttention-2 / cuDNN causal SDPA (`causal_attention_train`) with precomputed FP32 RoPE tables
  - Fused SwiGLU `w1+w3` GEMM, `1x bmm` multiway Q/K/V projection, and fused layer-0 `wq+wk+wv` GEMM
  - Contiguous-buffer fused Triton MUDD chain (`mudd_init_chain` / `mudd_persist_slot` / `mudd_step_chain`):
      * Supports both full dense (`1x1`) and sparse `MUDDFormer-k×p` (`dense_dilation=k`, `dense_period=p`)
      * Zero `h_ptrs` H2D syncs, zero `dh_l` allocations, zero `aten::add_` kernels
      * Fuses `attention_norms[0..2]` (Q/K/V RMSNorm) + `PrePostDANorm` directly into the MUDD fwd & bwd kernels
      * `checkpoint_da=True` (default when `grad_checkpoint=True`) fuses `(DA_{i-1} + Block_i)` inside the
        checkpoint boundary (matching JAX `mudd_in_layer=True`) so 4-way `(Q/K/V/R)` activations are NOT stored
        across layers; `checkpoint_da=False` keeps DA outside checkpoint for ~2% extra speed at higher memory
  - Lossless FP32 logit projection (`_BF16LinearFP32Out`) and 0 Dynamo graph breaks under `torch.compile`
"""
import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from muddformer.configuration_muddformer import MUDDFormerConfig
from muddformer.modeling_muddformer import MUDDFormer, TransformerBlock
from .triton_ops import causal_attention_train, mudd_init_chain, mudd_persist_slot, mudd_step_chain


def _apply_rope_cat(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Half-split FP32 RoPE (`[B, T, H, D]`); dot-product identical to `modeling_muddformer.apply_rotary_emb(..., mode='half')`."""
    x1, x2 = x.float().chunk(2, dim=-1)
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1).to(x.dtype)


class FastTransformerBlock(nn.Module):
    """Fused TransformerBlock referencing live HF `TransformerBlock` weights."""

    def __init__(self, block: TransformerBlock, config: MUDDFormerConfig):
        super().__init__()
        self.block = block
        self.lidx = block.lidx
        self.is_multiway = block.is_multiway
        self.use_separate_qkv = block.attention.use_separate_qkv
        self.sepln = bool(config.sepln)
        self.n_head = config.n_head
        self.n_local_heads = config.n_local_heads
        self.head_dim = config.head_dim
        self.dim = config.dim
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.use_qk_norm = bool(config.use_qk_norm)

    def _attention(
        self,
        xq: torch.Tensor,
        xk: torch.Tensor,
        xv: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        b: int,
        t: int,
    ) -> torch.Tensor:
        attn = self.block.attention
        kv_size = self.n_local_heads * self.head_dim

        if not self.use_separate_qkv:
            q, k, v = attn.wqkv(xq).split((self.dim, kv_size, kv_size), dim=-1)
        elif not self.is_multiway:
            qkv_w = torch.cat((attn.wq.weight, attn.wk.weight, attn.wv.weight), dim=0)
            q, k, v = F.linear(xq, qkv_w).split((self.dim, kv_size, kv_size), dim=-1)
        else:
            q = attn.wq(xq)
            k = attn.wk(xk)
            v = attn.wv(xv)

        q = q.view(b, t, self.n_head, self.head_dim)
        k = k.view(b, t, self.n_local_heads, self.head_dim)
        v = v.view(b, t, self.n_local_heads, self.head_dim)

        if self.use_qk_norm:
            q = attn.q_norm(q)
            k = attn.k_norm(k)

        q = _apply_rope_cat(q, cos, sin).transpose(1, 2)
        k = _apply_rope_cat(k, cos, sin).transpose(1, 2)
        v = v.transpose(1, 2)

        if self.n_local_heads != self.n_head:
            repeat = self.n_head // self.n_local_heads
            k = k.repeat_interleave(repeat, dim=1)
            v = v.repeat_interleave(repeat, dim=1)

        y = causal_attention_train(q, k, v, scale=self.scale)
        return attn.wo(y.transpose(1, 2).contiguous().view(b * t, self.dim))

    def _ffn(self, hidden: torch.Tensor) -> torch.Tensor:
        ffn = self.block.feed_forward
        gate_up_w = torch.cat((ffn.w1.weight, ffn.w3.weight), dim=0)
        gate, up = F.linear(hidden, gate_up_w).chunk(2, dim=-1)
        return ffn.w2(F.silu(gate) * up)

    def forward_single(
        self, x_flat: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, b: int, t: int
    ) -> torch.Tensor:
        normed = self.block.attention_norm(x_flat)
        h = x_flat + self._attention(normed, normed, normed, cos, sin, b, t)
        return h + self._ffn(self.block.ffn_norm(h))

    def forward_multiway(
        self,
        xq: torch.Tensor,
        xk: torch.Tensor,
        xv: torch.Tensor,
        xr: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        b: int,
        t: int,
    ) -> torch.Tensor:
        if self.sepln:
            norms = self.block.attention_norms
            nq, nk, nv = norms[0](xq), norms[1](xk), norms[2](xv)
        else:
            norm = self.block.attention_norm
            nq, nk, nv = norm(xq), norm(xk), norm(xv)
        h = xr + self._attention(nq, nk, nv, cos, sin, b, t)
        return h + self._ffn(self.block.ffn_norm(h))

    def forward_multiway_prenormed(
        self,
        nqkv: torch.Tensor,
        xr: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        b: int,
        t: int,
    ) -> torch.Tensor:
        """Multiway block with fused `[3, N, D]` pre-normed QKV input (`1x bmm` + zero `select_backward`)."""
        attn = self.block.attention
        if self.n_local_heads == self.n_head:
            w_qkv = torch.stack((attn.wq.weight, attn.wk.weight, attn.wv.weight), dim=0)
            qkv = torch.bmm(nqkv, w_qkv.to(nqkv.dtype).transpose(1, 2))
            q, k, v = qkv.unbind(0)
            q = q.view(b, t, self.n_head, self.head_dim)
            k = k.view(b, t, self.n_local_heads, self.head_dim)
            v = v.view(b, t, self.n_local_heads, self.head_dim)
            if self.use_qk_norm:
                q = attn.q_norm(q)
                k = attn.k_norm(k)
            q = _apply_rope_cat(q, cos, sin).transpose(1, 2)
            k = _apply_rope_cat(k, cos, sin).transpose(1, 2)
            v = v.transpose(1, 2)
            y = causal_attention_train(q, k, v, scale=self.scale)
            attn_out = attn.wo(y.transpose(1, 2).contiguous().view(b * t, self.dim))
        else:
            attn_out = self._attention(nqkv[0], nqkv[1], nqkv[2], cos, sin, b, t)
        h = xr + attn_out
        return h + self._ffn(self.block.ffn_norm(h))


class FastTrainModel(nn.Module):
    """Fused PyTorch/Triton training wrapper around a live HF `MUDDFormer` (zero weight copies)."""

    def __init__(self, hf_model: MUDDFormer, grad_checkpoint: bool = False, checkpoint_da: bool = True):
        super().__init__()
        self.hf_model = hf_model
        self.config = hf_model.config
        self.dense = bool(self.config.dense)
        self.dynamic = bool(self.config.dynamic_dense) and self.dense
        self.mudd_prenorm = bool(self.config.mudd_prenorm) and self.dense
        self.mudd_postnorm = bool(self.config.mudd_postnorm) and self.dense
        self.grad_checkpoint = bool(grad_checkpoint)
        self.checkpoint_da = bool(checkpoint_da)
        self.fuse_qkv_norm = (
            self.dense
            and self.config.dense_type == "qkvr"
            and bool(self.config.sepln)
        )
        self.layers = nn.ModuleList(FastTransformerBlock(b, self.config) for b in hf_model.layers)

        # Precompute FP32 RoPE cos/sin table for static slicing under `torch.compile`
        device = next(hf_model.parameters()).device
        head_dim = self.config.dim // self.config.n_head
        freqs = 1.0 / (
            self.config.rope_base ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim)
        )
        t_idx = torch.arange(self.config.block_size, dtype=torch.float32, device=device)
        angles = torch.outer(t_idx, freqs)  # [block_size, head_dim // 2]
        self.register_buffer("_rope_cos", angles.cos().contiguous(), persistent=False)
        self.register_buffer("_rope_sin", angles.sin().contiguous(), persistent=False)

    def _rope_tables(self, seq_len: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        if seq_len <= self._rope_cos.shape[0]:
            cos = self._rope_cos[:seq_len]
            sin = self._rope_sin[:seq_len]
        else:
            head_dim = self.config.dim // self.config.n_head
            freqs = 1.0 / (
                self.config.rope_base ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim)
            )
            angles = torch.outer(torch.arange(seq_len, dtype=torch.float32, device=device), freqs)
            cos = angles.cos()
            sin = angles.sin()
        return cos[None, :, None, :].contiguous(), sin[None, :, None, :].contiguous()

    def _compute_dw(self, da_idx: int, y_res: torch.Tensor) -> torch.Tensor:
        hf = self.hf_model
        N = y_res.shape[0]
        bias_i = hf.dense_bs[da_idx].float()  # [C, L_cur]
        C, L_cur = bias_i.shape
        if self.dynamic:
            da_block = hf.dynamic_dense[da_idx]
            h_norm = da_block.norm(y_res)
            return da_block.w2(da_block.act(da_block.w1(h_norm))).float().view(N, C, L_cur) + bias_i.unsqueeze(0)
        return bias_i.unsqueeze(0).expand(N, -1, -1).contiguous()

    def _apply_postnorm(self, da_idx: int, y_res: torch.Tensor, agg: torch.Tensor) -> torch.Tensor:
        post_norm = self.hf_model.mudd_postnorms[da_idx]
        C = agg.shape[0]
        if C == 1:
            return (y_res + post_norm(agg[0])).unsqueeze(0)
        streams = [y_res + agg[c] for c in range(C - 1)]
        streams.append(y_res + post_norm(agg[C - 1]))
        return torch.stack(streams, dim=0)

    def _run_da_and_block(
        self,
        prev_idx: int,
        layer_idx: int,
        slot: int,
        persist_prev: bool,
        y: torch.Tensor,
        h_buf: torch.Tensor,
        grad_h_buf: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        b: int,
        t: int,
    ) -> torch.Tensor:
        """Combined `(DA_{prev_idx} -> Block_{layer_idx})` unit for memory-optimal activation checkpointing."""
        hf = self.hf_model
        h_cur = hf.mudd_prenorms[hf._prenorm_index[prev_idx]](y) if self.mudd_prenorm else y
        da_idx = hf._da_index[prev_idx]
        dw = self._compute_dw(da_idx, y)

        qkv_gamma: Optional[torch.Tensor] = None
        postnorm_fused = False
        if self.fuse_qkv_norm:
            norms = hf.layers[layer_idx].attention_norms
            if self.mudd_postnorm:
                post_w = hf.mudd_postnorms[da_idx].weight
                qkv_gamma = torch.stack((norms[0].weight, norms[1].weight, norms[2].weight, post_w), dim=0)
                postnorm_fused = True
            else:
                qkv_gamma = torch.stack((norms[0].weight, norms[1].weight, norms[2].weight), dim=0)

        agg = mudd_step_chain(
            h_cur,
            dw,
            h_buf,
            grad_h_buf,
            idx=slot,
            is_last=False,
            persist=persist_prev,
            qkv_norm_weight=qkv_gamma,
            y_res=y if postnorm_fused else None,
            norm_eps=self.config.norm_eps,
        )
        if self.mudd_postnorm and not postnorm_fused:
            agg = self._apply_postnorm(da_idx, y, agg)

        layer = self.layers[layer_idx]
        apply_rskip = self.mudd_prenorm and not self.mudd_postnorm
        if qkv_gamma is not None:
            nqkv, xr = agg
            if apply_rskip:
                xr = y + xr
            return layer.forward_multiway_prenormed(nqkv, xr, cos, sin, b, t)
        if self.config.dense_type == "qkvr":
            xr = y + agg[3] if apply_rskip else agg[3]
            return layer.forward_multiway(agg[0], agg[1], agg[2], xr, cos, sin, b, t)
        xr = y + agg[0] if apply_rskip else agg[0]
        return layer.forward_single(xr, cos, sin, b, t)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        hf = self.hf_model
        x = hf.tok_embeddings(input_ids)
        if x.is_cuda and torch.is_autocast_enabled("cuda"):
            x = x.to(torch.get_autocast_dtype("cuda"))
        b, t, dim = x.shape
        x_flat = x.reshape(b * t, dim)

        cos, sin = self._rope_tables(t, x.device)
        use_ckpt = self.grad_checkpoint and self.training and torch.is_grad_enabled()

        # Standard Transformer++ baseline (`--no-mudd`)
        if not self.dense:
            for layer in self.layers:
                if use_ckpt:
                    x_flat = checkpoint(layer.forward_single, x_flat, cos, sin, b, t, use_reentrant=False)
                else:
                    x_flat = layer.forward_single(x_flat, cos, sin, b, t)
            return hf.compute_logits(hf.norm(x_flat).view(b, t, dim))

        # MUDDFormer (`dense=True`, full `1x1` or sparse `k×p`) using contiguous `h_buf` / in-place `grad_h_buf`
        n_layer = self.config.n_layer
        h0 = hf.mudd_prenorm_embed(x_flat) if self.mudd_prenorm else x_flat
        x_b0, h_buf, grad_h_buf = mudd_init_chain(x_flat, h0, self.config.num_persisted_slots())
        persisted_count = 1

        # Path A: `grad_checkpoint=True` with `checkpoint_da=True` (matches JAX `mudd_in_layer=True`):
        # packs `(DA_{i-1} + Block_i)` inside each checkpoint so 4-way `(Q/K/V/R)` streams are NOT stored across layers.
        if use_ckpt and self.checkpoint_da:
            y = checkpoint(self.layers[0].forward_single, x_b0, cos, sin, b, t, use_reentrant=False)
            for i in range(1, n_layer):
                prev_idx = i - 1
                persist_prev = self.config.persists_hidden(prev_idx)
                has_da_prev = self.config.has_da(prev_idx)

                if has_da_prev:
                    y = checkpoint(
                        self._run_da_and_block,
                        prev_idx,
                        i,
                        persisted_count,
                        persist_prev,
                        y,
                        h_buf,
                        grad_h_buf,
                        cos,
                        sin,
                        b,
                        t,
                        use_reentrant=False,
                    )
                    if persist_prev:
                        persisted_count += 1
                else:
                    if persist_prev:
                        h_prev = hf.mudd_prenorms[hf._prenorm_index[prev_idx]](y) if self.mudd_prenorm else y
                        y = mudd_persist_slot(y, h_prev, h_buf, grad_h_buf, slot=persisted_count)
                        persisted_count += 1
                    y = checkpoint(self.layers[i].forward_single, y, cos, sin, b, t, use_reentrant=False)

            # Final DA_{n_layer - 1} (`C=1`, `is_last=True`)
            last_idx = n_layer - 1
            h_last = hf.mudd_prenorms[hf._prenorm_index[last_idx]](y) if self.mudd_prenorm else y
            da_idx = hf._da_index[last_idx]
            dw_last = self._compute_dw(da_idx, y)
            out_agg = mudd_step_chain(
                h_last,
                dw_last,
                h_buf,
                grad_h_buf,
                idx=persisted_count,
                is_last=True,
                persist=self.config.persists_hidden(last_idx),
                norm_eps=self.config.norm_eps,
            )
            if self.mudd_postnorm:
                out_agg = self._apply_postnorm(da_idx, y, out_agg)
            elif self.mudd_prenorm:
                out_agg = (y + out_agg[0]).unsqueeze(0)
            return hf.compute_logits(hf.norm(out_agg[0]).view(b, t, dim))

        # Path B: `grad_checkpoint=False` OR `checkpoint_da=False` (DA outside checkpoint -> no DA recompute)
        cur_in = x_b0
        cur_is_fused_qkv = False
        for i in range(n_layer):
            layer = self.layers[i]
            if cur_is_fused_qkv:
                nqkv, xr = cur_in
                if use_ckpt:
                    y = checkpoint(layer.forward_multiway_prenormed, nqkv, xr, cos, sin, b, t, use_reentrant=False)
                else:
                    y = layer.forward_multiway_prenormed(nqkv, xr, cos, sin, b, t)
            elif layer.is_multiway:
                if use_ckpt:
                    y = checkpoint(layer.forward_multiway, cur_in[0], cur_in[1], cur_in[2], cur_in[3], cos, sin, b, t, use_reentrant=False)
                else:
                    y = layer.forward_multiway(cur_in[0], cur_in[1], cur_in[2], cur_in[3], cos, sin, b, t)
            else:
                if use_ckpt:
                    y = checkpoint(layer.forward_single, cur_in, cos, sin, b, t, use_reentrant=False)
                else:
                    y = layer.forward_single(cur_in, cos, sin, b, t)

            persist_i = self.config.persists_hidden(i)
            has_da_i = self.config.has_da(i)
            cur_is_fused_qkv = False

            if not persist_i and not has_da_i:
                cur_in = y
                continue

            h_cur = hf.mudd_prenorms[hf._prenorm_index[i]](y) if self.mudd_prenorm else y

            if not has_da_i:
                cur_in = mudd_persist_slot(y, h_cur, h_buf, grad_h_buf, slot=persisted_count)
                persisted_count += 1
                continue

            da_idx = hf._da_index[i]
            is_last_da = i == n_layer - 1
            dw = self._compute_dw(da_idx, y)

            qkv_gamma: Optional[torch.Tensor] = None
            postnorm_fused = False
            if not is_last_da and self.fuse_qkv_norm:
                norms = hf.layers[i + 1].attention_norms
                if self.mudd_postnorm:
                    post_w = hf.mudd_postnorms[da_idx].weight
                    qkv_gamma = torch.stack((norms[0].weight, norms[1].weight, norms[2].weight, post_w), dim=0)
                    postnorm_fused = True
                else:
                    qkv_gamma = torch.stack((norms[0].weight, norms[1].weight, norms[2].weight), dim=0)

            agg = mudd_step_chain(
                h_cur,
                dw,
                h_buf,
                grad_h_buf,
                idx=persisted_count,
                is_last=is_last_da,
                persist=persist_i,
                qkv_norm_weight=qkv_gamma,
                y_res=y if postnorm_fused else None,
                norm_eps=self.config.norm_eps,
            )
            if persist_i:
                persisted_count += 1

            if self.mudd_postnorm and not postnorm_fused:
                agg = self._apply_postnorm(da_idx, y, agg)

            apply_rskip = self.mudd_prenorm and not self.mudd_postnorm
            if is_last_da:
                out_flat = y + agg[0] if apply_rskip else agg[0]
            elif qkv_gamma is not None:
                nqkv, xr = agg  # tuple `(nqkv, xr)`
                if apply_rskip:
                    xr = y + xr
                cur_in = (nqkv, xr)
                cur_is_fused_qkv = True
            elif self.config.dense_type == "qkvr":
                cur_in = torch.stack((agg[0], agg[1], agg[2], y + agg[3]), dim=0) if apply_rskip else agg  # `[4, N, D]`
            else:
                cur_in = y + agg[0] if apply_rskip else agg[0]

        return hf.compute_logits(hf.norm(out_flat).view(b, t, dim))


def build_train_model(
    hf_model: MUDDFormer, grad_checkpoint: bool = False, checkpoint_da: bool = True
) -> FastTrainModel:
    """Build a fused PyTorch/Triton training wrapper sharing live parameters with `hf_model`."""
    return FastTrainModel(hf_model, grad_checkpoint=grad_checkpoint, checkpoint_da=checkpoint_da)
