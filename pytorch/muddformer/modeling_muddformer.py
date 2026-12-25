from collections import namedtuple
import math
from typing import Optional, Tuple, Union

from einops import rearrange
import torch
from torch import Tensor
import torch.nn as nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers.modeling_utils import PreTrainedModel

try:
    from .configuration_muddformer import MUDDFormerConfig
except ImportError:
    from configuration_muddformer import MUDDFormerConfig


def find_multiple(n: int, k: int) -> int:
    if n % k == 0:
        return n
    return n + k - (n % k)


class _BF16LinearFP32Out(torch.autograd.Function):
    """Lossless FP32 logit accumulation with BF16 operands in forward & backward."""

    @staticmethod
    def forward(ctx, hidden: Tensor, weight: Tensor) -> Tensor:
        ctx.save_for_backward(hidden, weight)
        flat = hidden.reshape(-1, hidden.shape[-1])
        return torch.mm(flat, weight.t(), out_dtype=torch.float32).view(*hidden.shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        hidden, weight = ctx.saved_tensors
        grad_flat = grad_out.to(hidden.dtype).reshape(-1, weight.shape[0])
        hidden_flat = hidden.reshape(-1, hidden.shape[-1])
        grad_hidden = torch.mm(grad_flat, weight).view_as(hidden)
        grad_weight = torch.mm(grad_flat.t(), hidden_flat)
        return grad_hidden, grad_weight


class KVCache(nn.Module):
    def __init__(self, max_batch_size, max_seq_length, n_heads, head_dim, dtype=torch.bfloat16):
        super().__init__()
        self.seq_length = max_seq_length
        cache_shape = (max_batch_size, n_heads, self.seq_length, head_dim)
        self.register_buffer("k_cache", torch.zeros(cache_shape, dtype=dtype))
        self.register_buffer("v_cache", torch.zeros(cache_shape, dtype=dtype))

    def update(self, input_pos, k_val, v_val):
        # input_pos: [S], k_val: [B, H, S, D]
        assert input_pos.shape[0] == k_val.shape[2]
        k_out = self.k_cache
        v_out = self.v_cache
        k_out[:, :, input_pos] = k_val
        v_out[:, :, input_pos] = v_val
        return k_out, v_out


class LayerCache(nn.Module):
    def __init__(self, max_batch_size, num_slots, model_dim, dtype=torch.bfloat16):
        super().__init__()
        cache_shape = (num_slots, max_batch_size, 1, model_dim)  # LBTD
        self.register_buffer("layer_cache", torch.zeros(cache_shape, dtype=dtype))

    def update(self, x, slot_idx):
        self.layer_cache[slot_idx] = x
        return self.layer_cache[: slot_idx + 1]

    def prefix(self, count):
        return self.layer_cache[:count]


class MultiwayDynamicDenseBlock(nn.Module):
    def __init__(
        self,
        config: MUDDFormerConfig,
        lidx: int,
        last_layer: bool = False,
        num_sources: Optional[int] = None,
    ) -> None:
        super().__init__()
        if config.mudd_prenorm:
            self.norm = RMSNorm(config.dim, eps=config.norm_eps)
        else:
            self.norm = RMSnormNoscale(epsilon=config.norm_eps)
        self.C = len(config.dense_type) if not last_layer else 1
        self.lidx = lidx
        self.num_sources = config.da_num_sources(lidx) if num_sources is None else num_sources
        hid_dim, out_dim = self.num_sources * self.C, self.num_sources * self.C
        if last_layer and config.expand_last:
            hid_dim *= 4
        if config.round64:
            hid_dim = (hid_dim // 64 + 1) * 64
        self.w1 = nn.Linear(config.dim, hid_dim, bias=False)
        self.act = nn.GELU()
        self.w2 = nn.Linear(hid_dim, out_dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        x = self.norm(x)
        dw = self.w2(self.act(self.w1(x)))  # BTD -> BT(CL)
        dw = rearrange(dw, "B T (C L) -> C B T L", C=self.C)
        return dw

    def layer_mix(self, hids, dw) -> Tuple[Tensor, ...]:
        x = tuple(
            sum(dw[cidx, :, :, j, None] * hids[j] for j in range(self.num_sources))
            for cidx in range(self.C)
        )  # CBTL, LBTD -> tuple of C x BTD
        return x


class MUDDFormer(PreTrainedModel):
    config_class = MUDDFormerConfig
    _tied_weights_keys = []

    """
    MUDDFormer implementation adapted from https://github.com/pytorch-labs/gpt-fast/blob/main/model.py#L89
    Supports full dense (`1x1`, default) and sparse `MUDDFormer-k×p` (`dense_dilation=k`, `dense_period=p`).
    """

    def __init__(self, config: MUDDFormerConfig) -> None:
        super().__init__(config)
        self.config = config
        self.use_gradient_checkpointing = config.use_gradient_checkpointing
        self.is_training = config.is_training

        self.tok_embeddings = nn.Embedding(config.vocab_size, config.dim)
        self.layers = nn.ModuleList(TransformerBlock(config, lidx) for lidx in range(config.n_layer))
        self.norm = RMSNorm(config.dim, eps=config.norm_eps)
        self.output = nn.Linear(config.dim, config.vocab_size, bias=False)

        self.dense = bool(self.config.dense)
        self.dynamic = bool(self.config.dynamic_dense) and self.dense
        self.mudd_prenorm = bool(self.config.mudd_prenorm) and self.dense
        self.mudd_postnorm = bool(self.config.mudd_postnorm) and self.dense

        # Map block `lidx` -> index in `dense_bs` / `dynamic_dense` / `mudd_postnorms` / `mudd_prenorms`.
        # For default `dense_dilation=1, dense_period=1`, `da_idx == prenorm_idx == lidx` (exact HF key parity).
        self._da_index = {}
        self._prenorm_index = {}

        if self.dense:
            C = len(self.config.dense_type)
            da_lidxs = [lidx for lidx in range(config.n_layer) if config.has_da(lidx)]
            self._da_index = {lidx: idx for idx, lidx in enumerate(da_lidxs)}
            self.dense_bs = nn.ParameterList(
                [
                    nn.Parameter(
                        torch.zeros(
                            C if lidx != config.n_layer - 1 else 1,
                            config.da_num_sources(lidx),
                        )
                    )
                    for lidx in da_lidxs
                ]
            )
            if self.dynamic:
                self.dynamic_dense = nn.ModuleList(
                    [
                        MultiwayDynamicDenseBlock(
                            config,
                            lidx,
                            last_layer=(lidx == config.n_layer - 1),
                            num_sources=config.da_num_sources(lidx),
                        )
                        for lidx in da_lidxs
                    ]
                )
            else:
                self.dynamic_dense = None
            if self.mudd_prenorm:
                prenorm_lidxs = [
                    lidx
                    for lidx in range(config.n_layer)
                    if config.persists_hidden(lidx) or config.has_da(lidx)
                ]
                self._prenorm_index = {lidx: idx for idx, lidx in enumerate(prenorm_lidxs)}
                self.mudd_prenorm_embed = RMSNorm(config.dim, eps=config.norm_eps)
                self.mudd_prenorms = nn.ModuleList(
                    [RMSNorm(config.dim, eps=config.norm_eps) for _ in prenorm_lidxs]
                )
            if self.mudd_postnorm:
                self.mudd_postnorms = nn.ModuleList(
                    [RMSNorm(config.dim, eps=config.norm_eps) for _ in da_lidxs]
                )
        else:
            self.dense_bs = None
            self.dynamic_dense = None

        self.layer_cache = None
        self.use_layer_cache = False if self.is_training else self.config.use_layer_cache

        self.freqs_cis: Optional[Tensor] = None
        self.causal_mask: Optional[Tensor] = None
        self.mask_cache: Optional[Tensor] = None
        self.max_batch_size = -1
        self.max_seq_length = -1

        self.post_init()

    def _init_weights(self, module: nn.Module) -> None:
        cfg = self.config

        def _skip(param: Tensor) -> bool:
            return bool(getattr(param, "_is_hf_initialized", False))

        if isinstance(module, (nn.Linear, nn.Embedding)):
            if not _skip(module.weight):
                if getattr(cfg, "init_method", "normal") == "xavier_normal":
                    nn.init.xavier_normal_(module.weight)
                else:
                    module.weight.data.normal_(0.0, cfg.initializer_range)
            if getattr(module, "bias", None) is not None and not _skip(module.bias):
                module.bias.data.zero_()
        elif isinstance(module, RMSNorm):
            if not _skip(module.weight):
                module.weight.data.fill_(1.0)
        elif isinstance(module, MultiwayDynamicDenseBlock):
            # Paper Section 3 & JAX layers/mudd.py: W1 ~ N(0, 1/D), W2 = 0
            if not _skip(module.w1.weight):
                module.w1.weight.data.normal_(0.0, cfg.dim ** -0.5)
            if not _skip(module.w2.weight):
                module.w2.weight.data.zero_()
        elif isinstance(module, MUDDFormer):
            if module.dense_bs is not None:
                for p in module.dense_bs:
                    if not _skip(p):
                        p.data.zero_()
                        if not module.mudd_postnorm:
                            # Identity residual prior at init: a_{i, i} = 1, others = 0.
                            # When `mudd_postnorm=True`, `y + DA(...)` already provides the identity residual,
                            # so `dense_bs` must be initialized to 0 regardless of `mudd_prenorm`.
                            p.data[:, -1] = 1.0
                            if module.mudd_prenorm:
                                # PreDANorm without PostDANorm: R stream (last way, index -1; also terminal C=1
                                # readout) uses additive residual shortcut `y_res + agg[-1]`, so init static[R] = 0.
                                p.data[-1].zero_()
            if module.mudd_postnorm:
                for post_norm in module.mudd_postnorms:
                    if not _skip(post_norm.weight):
                        post_norm.weight.data.fill_(1e-3)

    def tie_weights(self, **kwargs):  # placeholder; embeddings are untied
        return

    def get_input_embeddings(self):
        return self.tok_embeddings

    def set_input_embeddings(self, value):
        self.tok_embeddings = value

    def get_output_embeddings(self):
        return self.output

    def set_output_embeddings(self, new_embeddings):
        self.output = new_embeddings

    def setup_caches(self, max_batch_size, max_seq_length, dtype=torch.bfloat16):
        if self.max_seq_length >= max_seq_length and self.max_batch_size >= max_batch_size:
            return
        head_dim = self.config.dim // self.config.n_head
        max_seq_length = find_multiple(max_seq_length, 8)
        self.max_seq_length = max_seq_length
        self.max_batch_size = max_batch_size
        if not self.config.is_training:
            if self.use_layer_cache and self.dense:
                self.layer_cache = LayerCache(
                    max_batch_size, self.config.num_persisted_slots(), self.config.dim, dtype=dtype
                )
            for b in self.layers:
                b.attention.kv_cache = KVCache(
                    max_batch_size, max_seq_length, self.config.n_local_heads, head_dim, dtype=dtype
                )

        rope_len = max(self.config.block_size, max_seq_length)
        self.freqs_cis = precompute_freqs_cis(
            rope_len, self.config.dim // self.config.n_head, self.config.rope_base
        ).to(self.tok_embeddings.weight.device)
        self.causal_mask = torch.tril(
            torch.ones(
                self.max_seq_length,
                self.max_seq_length,
                dtype=torch.bool,
                device=self.tok_embeddings.weight.device,
            )
        )

    def _ensure_freqs_cis(self, seq_len: int, device: torch.device) -> Tensor:
        if self.freqs_cis is None or self.freqs_cis.device != device or self.freqs_cis.shape[0] < seq_len:
            rope_len = max(self.config.block_size, seq_len)
            self.freqs_cis = precompute_freqs_cis(
                rope_len, self.config.dim // self.config.n_head, self.config.rope_base
            ).to(device)
        return self.freqs_cis

    def compute_logits(self, hidden: Tensor) -> Tensor:
        weight = self.output.weight
        if hidden.dtype == torch.float32 or not hidden.is_cuda:
            return F.linear(hidden.float(), weight.float())
        weight_cast = weight.to(hidden.dtype)
        if torch.is_grad_enabled() and (hidden.requires_grad or weight_cast.requires_grad):
            return _BF16LinearFP32Out.apply(hidden, weight_cast)
        flat = hidden.reshape(-1, hidden.shape[-1])
        return torch.mm(flat, weight_cast.t(), out_dtype=torch.float32).view(*hidden.shape[:-1], -1)

    def generate(self, input_ids, num_tokens_to_generate=10, compiled_decode_one_token=None):
        batch_size, seq_length = input_ids.shape
        input_pos = torch.arange(seq_length, device=self.device)
        generated_ids = torch.zeros(batch_size, seq_length + num_tokens_to_generate, dtype=torch.int, device=self.device)
        generated_ids[:, :seq_length] = input_ids.to(self.device).to(torch.int)
        logits = self.forward(input_ids, input_pos=input_pos, return_tensor=True)
        _next_token = torch.argmax(logits[:, -1], dim=-1)[:, None]
        next_token = torch.zeros(self.max_batch_size, 1, device=self.device, dtype=torch.int)
        next_token[:batch_size] = _next_token
        generated_ids[:, seq_length] = next_token[:batch_size, 0]
        input_pos = torch.tensor([seq_length], device=self.device)
        for _ in range(1, num_tokens_to_generate):
            if compiled_decode_one_token is not None:
                next_token = compiled_decode_one_token(self, next_token.clone(), input_pos)
            else:
                next_token = self.decode_one_token(next_token.clone(), input_pos)
            generated_ids[:, input_pos + 1] = next_token.int()[:batch_size]
            input_pos += 1
        return generated_ids

    def decode_one_token(self, cur_token, input_pos):
        logits = self.forward(cur_token, input_pos=input_pos, return_tensor=True)
        new_token = torch.argmax(logits[:, -1], dim=-1)[:, None]
        return new_token

    def forward(self, idx: Tensor, input_pos: Optional[Tensor] = None, return_tensor: bool = False):
        seqlen = idx.shape[-1]
        max_pos = int(input_pos.max().item()) + 1 if input_pos is not None else seqlen
        freqs_table = self._ensure_freqs_cis(max_pos, idx.device)
        if input_pos is None:
            freqs_cis = freqs_table[:seqlen]
            mask = None
        else:
            freqs_cis = freqs_table[input_pos]
            mask = self.causal_mask[None, None, input_pos] if self.causal_mask is not None else None

        x = self.tok_embeddings(idx)
        if x.is_cuda and torch.is_autocast_enabled("cuda"):
            x = x.to(torch.get_autocast_dtype("cuda"))
        bsz, seqlen, _ = x.shape

        use_layer_cache = (
            self.dense and self.use_layer_cache and self.layer_cache is not None and seqlen == 1
        )
        persisted_count = 0
        if self.dense:
            h0 = self.mudd_prenorm_embed(x) if self.mudd_prenorm else x
            if use_layer_cache:
                self.layer_cache.update(h0, 0)
            else:
                hiddens = [h0]
            persisted_count = 1

        for i, layer in enumerate(self.layers):
            if self.use_gradient_checkpointing and self.training and torch.is_grad_enabled():
                x = checkpoint(layer, x, input_pos, freqs_cis, mask, use_reentrant=False)
            else:
                x = layer(x, input_pos, freqs_cis, mask)

            if self.dense:
                persist_i = self.config.persists_hidden(i)
                has_da_i = self.config.has_da(i)
                if not persist_i and not has_da_i:
                    continue

                y_res = x
                h_cur = self.mudd_prenorms[self._prenorm_index[i]](y_res) if self.mudd_prenorm else y_res

                if persist_i:
                    if use_layer_cache:
                        _sources = self.layer_cache.update(h_cur, persisted_count)
                    else:
                        hiddens.append(h_cur)
                        _sources = hiddens
                    persisted_count += 1
                else:
                    if use_layer_cache:
                        prev = self.layer_cache.prefix(persisted_count)
                        _sources = tuple(prev[j] for j in range(persisted_count)) + (h_cur,)
                    else:
                        _sources = hiddens + [h_cur]

                if not has_da_i:
                    continue

                da_idx = self._da_index[i]
                num_src = self.config.da_num_sources(i)
                bias_i = self.dense_bs[da_idx].to(y_res.dtype)[:, None, None, :]
                if self.dynamic:
                    dw = self.dynamic_dense[da_idx](y_res) + bias_i  # CBTL
                else:
                    dw = bias_i.expand(-1, bsz, seqlen, -1)

                C_cur = dw.shape[0]
                if use_layer_cache and self.dynamic:
                    agg = self.dynamic_dense[da_idx].layer_mix(_sources, dw)
                else:
                    agg = tuple(
                        sum(dw[cidx, :, :, j, None] * _sources[j] for j in range(num_src))
                        for cidx in range(C_cur)
                    )

                if self.mudd_postnorm:
                    post_norm = self.mudd_postnorms[da_idx]
                    agg = tuple(
                        y_res + (post_norm(agg[cidx]) if cidx == C_cur - 1 else agg[cidx])
                        for cidx in range(C_cur)
                    )
                elif self.mudd_prenorm:
                    # PreDANorm without PostDANorm: add unnormalized residual shortcut `y_res + agg[-1]` on R stream.
                    agg = tuple(
                        (y_res + agg[cidx]) if cidx == C_cur - 1 else agg[cidx]
                        for cidx in range(C_cur)
                    )

                if i == self.config.n_layer - 1 or self.config.dense_type == "l":
                    x = agg[0]
                else:
                    x = agg

        x = self.norm(x)
        logits = self.compute_logits(x) if self.training or self.is_training else self.output(x)
        if return_tensor:
            return logits
        CausalLMOutput = namedtuple("CausalLMOutput", ["logits"])
        return CausalLMOutput(logits=logits)


class TransformerBlock(nn.Module):
    def __init__(self, config: MUDDFormerConfig, lidx: int) -> None:
        super().__init__()
        self.lidx = lidx
        self.config = config
        self.is_multiway = config.has_multiway_input(lidx)
        self.attention = Attention(config, lidx)
        self.feed_forward = FeedForward(
            config, lidx, round128=True, scale_with_layer=config.dynamic_mlp_dim
        )
        self.ffn_norm = RMSNorm(config.dim, config.norm_eps)
        if self.config.sepln and self.is_multiway:
            self.attention_norms = nn.ModuleList([RMSNorm(config.dim, config.norm_eps) for _ in range(3)])
        else:
            self.attention_norm = RMSNorm(config.dim, config.norm_eps)

    def forward(
        self,
        x: Union[Tuple[Tensor, ...], Tensor],
        input_pos: Optional[Tensor],
        freqs_cis: Tensor,
        mask: Optional[Tensor],
    ) -> Tensor:
        if not self.is_multiway:
            res = x
            normed_x = self.attention_norm(x)
        else:
            res = x[-1]  # residual stream
            if not self.config.sepln:
                normed_x = tuple(self.attention_norm(_x) for _x in x[:3])
            else:
                normed_x = tuple(norm_fn(_x) for norm_fn, _x in zip(self.attention_norms, x[:3]))
        attn_out = self.attention(normed_x, freqs_cis, mask, input_pos)
        h = res + attn_out
        out = h + self.feed_forward(self.ffn_norm(h))
        return out


class Attention(nn.Module):
    def __init__(self, config: MUDDFormerConfig, lidx: int):
        super().__init__()
        assert config.dim % config.n_head == 0
        total_head_dim = (config.n_head + 2 * config.n_local_heads) * config.head_dim
        self.config = config
        self.is_multiway = config.has_multiway_input(lidx)
        # Keep separate `wq/wk/wv` on layer 0 when `dense_type == 'qkvr'` for exact HF checkpoint key compatibility
        self.use_separate_qkv = bool(config.dense) and config.dense_type == "qkvr" and (
            lidx == 0 or self.is_multiway
        )
        if not self.use_separate_qkv:
            self.wqkv = nn.Linear(config.dim, total_head_dim, bias=False)
        else:
            self.wq = nn.Linear(config.dim, config.n_head * config.head_dim, bias=False)
            self.wk = nn.Linear(config.dim, config.n_local_heads * config.head_dim, bias=False)
            self.wv = nn.Linear(config.dim, config.n_local_heads * config.head_dim, bias=False)

        self.wo = nn.Linear(config.dim, config.dim, bias=False)
        self.lidx = lidx
        self.kv_cache = None

        self.n_head = config.n_head
        self.head_dim = config.head_dim
        self.scale_factor = 1 / math.sqrt(self.head_dim)
        self.n_local_heads = config.n_local_heads
        self.dim = config.dim

        self.use_qk_norm = config.use_qk_norm
        if self.use_qk_norm:
            self.q_norm = RMSNorm(self.head_dim, config.norm_eps)
            self.k_norm = RMSNorm(self.head_dim, config.norm_eps)

        self._register_load_state_dict_pre_hook(self.load_hook)

    def load_hook(self, state_dict, prefix, *args):
        if prefix + "wq.weight" in state_dict and not self.use_separate_qkv:
            wq = state_dict.pop(prefix + "wq.weight")
            wk = state_dict.pop(prefix + "wk.weight")
            wv = state_dict.pop(prefix + "wv.weight")
            state_dict[prefix + "wqkv.weight"] = torch.cat([wq, wk, wv])

    def forward(
        self,
        x: Union[Tuple[Tensor, ...], Tensor],
        freqs_cis: Tensor,
        mask: Optional[Tensor],
        input_pos: Optional[Tensor] = None,
    ) -> Tensor:
        if not self.is_multiway:
            bsz, seqlen, _ = x.shape
        else:
            bsz, seqlen, _ = x[0].shape
        kv_size = self.n_local_heads * self.head_dim

        if not self.use_separate_qkv:
            q, k, v = self.wqkv(x).split([self.dim, kv_size, kv_size], dim=-1)
            q = q.view(bsz, seqlen, self.n_head, self.head_dim)
            k = k.view(bsz, seqlen, self.n_local_heads, self.head_dim)
            v = v.view(bsz, seqlen, self.n_local_heads, self.head_dim)
        else:
            if not self.is_multiway:
                xq, xk, xv = x, x, x
            else:
                xq, xk, xv = x[0], x[1], x[2]
            q = self.wq(xq).view(bsz, seqlen, self.n_head, self.head_dim)
            k = self.wk(xk).view(bsz, seqlen, self.n_local_heads, self.head_dim)
            v = self.wv(xv).view(bsz, seqlen, self.n_local_heads, self.head_dim)

        if self.use_qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)

        q = apply_rotary_emb(q, freqs_cis)
        k = apply_rotary_emb(k, freqs_cis)

        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        if self.kv_cache is not None:
            if seqlen == 1:
                k, v = self.kv_cache.update(input_pos, k, v)
            else:
                _, _ = self.kv_cache.update(input_pos, k, v)

            if seqlen == 1:  # one-token generation
                k_mask = mask[:, :, :, : self.kv_cache.seq_length]
            else:  # prefill
                k_mask = mask[:, :, :, : k.shape[-2]]

            if self.n_local_heads != self.n_head:
                repeat = self.n_head // self.n_local_heads
                k = k.repeat_interleave(repeat, dim=1)
                v = v.repeat_interleave(repeat, dim=1)

            logits = q @ k.transpose(-2, -1) * self.scale_factor
            dtype = logits.dtype
            min_value = torch.finfo(torch.float32).min
            logits = logits.to(dtype=torch.float32)
            logits = torch.where(k_mask, logits, min_value)
            probs = logits.softmax(-1).to(dtype=dtype)
            y = probs @ v
        else:
            if self.n_local_heads != self.n_head:
                repeat = self.n_head // self.n_local_heads
                k = k.repeat_interleave(repeat, dim=1)
                v = v.repeat_interleave(repeat, dim=1)
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.scale_factor)

        y = y.transpose(1, 2).contiguous().view(bsz, seqlen, self.dim)
        y = self.wo(y)
        return y


class FeedForward(nn.Module):
    def __init__(self, config: MUDDFormerConfig, lidx: int, round128: bool = True, scale_with_layer: bool = True) -> None:
        super().__init__()
        hid_dim = config.intermediate_size
        if scale_with_layer and config.n_layer > 1:
            hid_dim = hid_dim * (lidx / (config.n_layer - 1) + 0.5)
        if round128:
            hid_dim = max(128, round(hid_dim / 128) * 128)
        else:
            hid_dim = int(round(hid_dim))
        self.w1 = nn.Linear(config.dim, hid_dim, bias=False)
        self.w3 = nn.Linear(config.dim, hid_dim, bias=False)
        self.w2 = nn.Linear(hid_dim, config.dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x: Tensor) -> Tensor:
        return x * torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps)

    def forward(self, x: Tensor) -> Tensor:
        if x.is_cuda and hasattr(F, "rms_norm"):
            return F.rms_norm(x, (x.shape[-1],), self.weight.to(x.dtype), self.eps).to(x.dtype)
        output = self._norm(x.float()).type_as(x)
        return output * self.weight.to(x.dtype)


class RMSnormNoscale(nn.Module):
    def __init__(self, epsilon: float = 1e-6, dim: int = -1):
        super().__init__()
        self.dim = dim
        self.epsilon = epsilon

    def forward(self, inputs: Tensor) -> Tensor:
        x_f32 = inputs.float()
        var = x_f32.pow(2).mean(dim=self.dim, keepdim=True)
        normed_inputs = x_f32 * torch.rsqrt(var + self.epsilon)
        return normed_inputs.type_as(inputs)


def precompute_freqs_cis(seq_len: int, n_elem: int, base: float = 10000) -> Tensor:
    freqs = 1.0 / (base ** (torch.arange(0, n_elem, 2)[: (n_elem // 2)].float() / n_elem))
    t = torch.arange(seq_len, device=freqs.device)
    freqs = torch.outer(t, freqs)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
    cache = torch.stack([freqs_cis.real, freqs_cis.imag], dim=-1)
    return cache.to(dtype=torch.float32)


def apply_rotary_emb(x: Tensor, freqs_cis: Tensor, mode: str = "half") -> Tensor:
    if mode == "half":
        xshaped = x.float().reshape(*x.shape[:-1], 2, -1).transpose(-1, -2)
    elif mode == "alternative":
        xshaped = x.float().reshape(*x.shape[:-1], -1, 2)
    else:
        raise ValueError(f"Unsupported rotary mode: {mode}")
    freqs_cis = freqs_cis.float().view(-1, xshaped.size(1), 1, xshaped.size(3), 2)
    x_out2 = torch.stack(
        [
            xshaped[..., 0] * freqs_cis[..., 0] - xshaped[..., 1] * freqs_cis[..., 1],
            xshaped[..., 1] * freqs_cis[..., 0] + xshaped[..., 0] * freqs_cis[..., 1],
        ],
        -1,
    )
    x_out2 = x_out2.flatten(3)
    return x_out2.type_as(x)


def match_weight_muddformer(model, w, strict=False):
    map_dict = {
        "wq": "query",
        "wk": "key",
        "wv": "value",
        "wo": "post",
        "w1": "ffn_layer1_gate",
        "w3": "ffn_layer1",
        "w2": "ffn_layer2",
        "weight": "w",
    }
    E, H, D = model.config.dim, model.config.n_head, model.config.head_dim
    state_dict = {}
    for k, v in model.named_parameters():
        if k == "tok_embeddings.weight":
            v = w["state.mdl_vars.params.lm.embedding_lookup.emb_var"]
        elif k == "norm.weight":
            v = w["state.mdl_vars.params.lm.final_ln.scale"]
        elif k == "output.weight":
            v = w["state.mdl_vars.params.lm.softmax.logits_ffn.linear.w"].T
        elif "dense_bs" in k:  # static dense w
            lidx = int(k.split(".")[-1])
            v = w[f"state.mdl_vars.params.lm.transformer.dense_conn_{lidx}"]
        elif "dynamic_dense" in k:
            lidx = int(k.split(".")[1])
            widx = int(k.split(".")[2][-1])  # 1 or 2 in w1, w2
            v = w[f"state.mdl_vars.params.lm.transformer.x_layers_{lidx}.dynamic_dense_conn{widx}_{lidx}"].T
        else:
            assert "layers" in k
            lidx = int(k.split(".")[1])
            if ".attention." in k:
                _, _, _, ptype, wtype = k.split(".")
                if ptype in ["wq", "wk", "wv", "wo"]:
                    v = w[
                        f"state.mdl_vars.params.lm.transformer.x_layers_{lidx}.self_attention.{map_dict.get(ptype, ptype)}.{map_dict.get(wtype, wtype)}"
                    ].reshape(E, E)
                    if ptype != "wo":
                        v = v.T
                elif ptype in ["q_norm", "k_norm"]:
                    v = w[
                        f"state.mdl_vars.params.lm.transformer.x_layers_{lidx}.self_attention.{map_dict.get(ptype, ptype)}.scale"
                    ]
            elif "feed_forward" in k:
                ptype = k.split(".")[3]  # w1, w3, w2
                v = w[f"state.mdl_vars.params.lm.transformer.x_layers_{lidx}.ff_layer.{map_dict[ptype]}.linear.w"].T
            elif "ffn_norm" in k:  # mlp layernorm
                v = w[f"state.mdl_vars.params.lm.transformer.x_layers_{lidx}.ff_layer.layer_norm.scale"]
            elif "attention_norm" in k:  # attention layernorm
                if "attention_norms" in k:
                    ln_idx = int(k.split(".")[3])
                    v = w[f"state.mdl_vars.params.lm.transformer.x_layers_{lidx}.layer_norms_{ln_idx}.scale"]
                else:
                    v = w[f"state.mdl_vars.params.lm.transformer.x_layers_{lidx}.layer_norm.scale"]
        state_dict[k] = torch.tensor(v)
    model.load_state_dict(state_dict, strict=strict)
    return model
