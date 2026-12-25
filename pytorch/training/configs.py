"""Model presets for MUDDFormer (`dense=True`) and matched Transformer++ (`dense=False`) baselines.

Model scales follow Paper Section 3.1 (Table 2), Section 3.2 (2.8B), `jax/MaxText/exp.py`,
and `pytorch/muddformer/config.json` (untied input/output embeddings):

  - `small` (`muddsmall`, `160m`):
      D=768, L=12, n=12, d=64, intermediate_size=2048, vocab_size=50304 (~162M params)
  - `medium` (`muddmedium`, `405m`; Paper Table 2 405M & `jax/MaxText/exp.py` `MUDDLlama2Medium`):
      D=1024, L=24, n=16, d=64, intermediate_size=2816, vocab_size=50432 (~414M MUDD / ~412M Transformer++)
  - `large` (`muddlarge`, `834m`; Paper Table 2 834M):
      D=1536, L=24, n=24, d=64, intermediate_size=4096, vocab_size=50432 (~838M MUDD / ~834M Transformer++)
  - `xl` (`muddxl`, `1.4b`; Paper Table 2 1.4B):
      D=2048, L=24, n=32, d=64, intermediate_size=5632, vocab_size=50432 (~1.44B params)
  - `2.8b` (`mudd2.8b`, `2p8b`; Paper Section 3.2 & `pytorch/muddformer/config.json`):
      D=2560, L=32, n=32, d=80, intermediate_size=6912, vocab_size=50432 (~2.80B params)
  - `large_deep` (`muddlarge_deep`, `797m`; Paper Table 2 DeepNarrow 797M with PrePostDANorm):
      D=1280, L=34, n=20, d=64, intermediate_size=3584, vocab_size=50432 (~826M params)
  - `xl_deep` (`muddxl_deep`, `1.34b`; Paper Table 2 DeepNarrow 1.34B with PrePostDANorm):
      D=1536, L=42, n=24, d=64, intermediate_size=4096, vocab_size=50432 (~1.35B params)
"""
from typing import Dict

from muddformer.configuration_muddformer import MUDDFormerConfig


def _build_base_config(
    mudd_enabled: bool,
    vocab_size: int,
    dim: int,
    n_layer: int,
    n_head: int,
    intermediate_size: int,
    block_size: int = 2048,
    use_qk_norm: bool = True,
    mudd_prenorm: bool = True,
    mudd_postnorm: bool = True,
    initializer_range: float = 0.006,
    **overrides,
) -> MUDDFormerConfig:
    defaults = dict(
        block_size=block_size,
        vocab_size=vocab_size,
        n_layer=n_layer,
        n_head=n_head,
        n_local_heads=n_head,
        dim=dim,
        intermediate_size=intermediate_size,
        rope_base=10000.0,
        norm_eps=1e-6,
        use_gradient_checkpointing=False,
        is_training=True,
        use_qk_norm=use_qk_norm,
        tie_word_embeddings=False,
        use_layer_cache=True,
        dense=mudd_enabled,
        dynamic_dense=mudd_enabled,
        sepln=True,
        dense_type="qkvr" if mudd_enabled else "l",
        expand_last=True,
        round64=True,
        dense_dilation=1,
        dense_period=1,
        dynamic_mlp_dim=mudd_enabled,
        mudd_prenorm=mudd_prenorm if mudd_enabled else False,
        mudd_postnorm=mudd_postnorm if mudd_enabled else False,
        initializer_range=initializer_range,
    )
    defaults.update(overrides)
    return MUDDFormerConfig(**defaults)


def build_mudd_small_config(mudd_enabled: bool = True, **overrides) -> MUDDFormerConfig:
    """MUDDFormer-Small (~163M, D=768, L=12, n=12, d=64, ffn=2048) or Transformer++ baseline."""
    return _build_base_config(
        mudd_enabled=mudd_enabled,
        vocab_size=overrides.pop("vocab_size", 50304),
        dim=overrides.pop("dim", 768),
        n_layer=overrides.pop("n_layer", 12),
        n_head=overrides.pop("n_head", 12),
        intermediate_size=overrides.pop("intermediate_size", 2048),
        mudd_prenorm=overrides.pop("mudd_prenorm", True),
        mudd_postnorm=overrides.pop("mudd_postnorm", False),
        initializer_range=overrides.pop("initializer_range", 0.02),
        **overrides,
    )


def build_mudd_medium_config(mudd_enabled: bool = True, **overrides) -> MUDDFormerConfig:
    """MUDDFormer-Medium (~414M / Paper Table 2 405M, D=1024, L=24, n=16, d=64, ffn=2816)."""
    return _build_base_config(
        mudd_enabled=mudd_enabled,
        vocab_size=overrides.pop("vocab_size", 50432),
        dim=overrides.pop("dim", 1024),
        n_layer=overrides.pop("n_layer", 24),
        n_head=overrides.pop("n_head", 16),
        intermediate_size=overrides.pop("intermediate_size", 2816),
        initializer_range=overrides.pop("initializer_range", 0.006),
        **overrides,
    )


def build_mudd_large_config(mudd_enabled: bool = True, **overrides) -> MUDDFormerConfig:
    """MUDDFormer-Large (~838M / Paper Table 2 834M, D=1536, L=24, n=24, d=64, ffn=4096)."""
    return _build_base_config(
        mudd_enabled=mudd_enabled,
        vocab_size=overrides.pop("vocab_size", 50432),
        dim=overrides.pop("dim", 1536),
        n_layer=overrides.pop("n_layer", 24),
        n_head=overrides.pop("n_head", 24),
        intermediate_size=overrides.pop("intermediate_size", 4096),
        initializer_range=overrides.pop("initializer_range", 0.006),
        **overrides,
    )


def build_mudd_xl_config(mudd_enabled: bool = True, **overrides) -> MUDDFormerConfig:
    """MUDDFormer-XL (~1.44B / Paper Table 2 1.4B, D=2048, L=24, n=32, d=64, ffn=5632)."""
    return _build_base_config(
        mudd_enabled=mudd_enabled,
        vocab_size=overrides.pop("vocab_size", 50432),
        dim=overrides.pop("dim", 2048),
        n_layer=overrides.pop("n_layer", 24),
        n_head=overrides.pop("n_head", 32),
        intermediate_size=overrides.pop("intermediate_size", 5632),
        initializer_range=overrides.pop("initializer_range", 0.006),
        **overrides,
    )


def build_mudd_2p8b_config(mudd_enabled: bool = True, **overrides) -> MUDDFormerConfig:
    """MUDDFormer-2.8B (~2.80B / Paper Section 3.2, D=2560, L=32, n=32, d=80, ffn=6912)."""
    return _build_base_config(
        mudd_enabled=mudd_enabled,
        vocab_size=overrides.pop("vocab_size", 50432),
        dim=overrides.pop("dim", 2560),
        n_layer=overrides.pop("n_layer", 32),
        n_head=overrides.pop("n_head", 32),
        intermediate_size=overrides.pop("intermediate_size", 6912),
        initializer_range=overrides.pop("initializer_range", 0.006),
        **overrides,
    )


def build_mudd_large_deep_config(mudd_enabled: bool = True, **overrides) -> MUDDFormerConfig:
    """MUDDFormer-Large-DeepNarrow (~810M / Paper Table 2 797M, D=1280, L=34, n=20, d=64, PrePostDANorm)."""
    return _build_base_config(
        mudd_enabled=mudd_enabled,
        vocab_size=overrides.pop("vocab_size", 50432),
        dim=overrides.pop("dim", 1280),
        n_layer=overrides.pop("n_layer", 34),
        n_head=overrides.pop("n_head", 20),
        intermediate_size=overrides.pop("intermediate_size", 3456),
        mudd_prenorm=overrides.pop("mudd_prenorm", True),
        mudd_postnorm=overrides.pop("mudd_postnorm", True),
        initializer_range=overrides.pop("initializer_range", 0.006),
        **overrides,
    )


def build_mudd_xl_deep_config(mudd_enabled: bool = True, **overrides) -> MUDDFormerConfig:
    """MUDDFormer-XL-DeepNarrow (~1.35B / Paper Table 2 1.34B, D=1536, L=42, n=24, d=64)."""
    return _build_base_config(
        mudd_enabled=mudd_enabled,
        vocab_size=overrides.pop("vocab_size", 50432),
        dim=overrides.pop("dim", 1536),
        n_layer=overrides.pop("n_layer", 42),
        n_head=overrides.pop("n_head", 24),
        intermediate_size=overrides.pop("intermediate_size", 4096),
        mudd_prenorm=overrides.pop("mudd_prenorm", True),
        mudd_postnorm=overrides.pop("mudd_postnorm", True),
        initializer_range=overrides.pop("initializer_range", 0.006),
        **overrides,
    )


MODEL_PRESETS = {
    "small": build_mudd_small_config,
    "medium": build_mudd_medium_config,
    "large": build_mudd_large_config,
    "xl": build_mudd_xl_config,
    "2.8b": build_mudd_2p8b_config,
    "large_deep": build_mudd_large_deep_config,
    "xl_deep": build_mudd_xl_deep_config,
}

# Case-insensitive aliases so `--preset muddsmall`, `--preset muddMedium`, `--preset muddlarge`, `--preset muddXL`, etc. all work
PRESET_ALIASES = {
    "small": "small",
    "muddsmall": "small",
    "mudd_small": "small",
    "160m": "small",
    "medium": "medium",
    "muddmedium": "medium",
    "mudd_medium": "medium",
    "405m": "medium",
    "large": "large",
    "muddlarge": "large",
    "mudd_large": "large",
    "834m": "large",
    "xl": "xl",
    "muddxl": "xl",
    "mudd_xl": "xl",
    "1.4b": "xl",
    "1p4b": "xl",
    "2.8b": "2.8b",
    "2p8b": "2.8b",
    "mudd2.8b": "2.8b",
    "mudd2p8b": "2.8b",
    "mudd_2.8b": "2.8b",
    "mudd_2p8b": "2.8b",
    "large_deep": "large_deep",
    "muddlarge_deep": "large_deep",
    "797m": "large_deep",
    "xl_deep": "xl_deep",
    "muddxl_deep": "xl_deep",
    "1.34b": "xl_deep",
}


def resolve_preset_name(preset: str) -> str:
    """Normalize a preset name or alias (case-insensitive) to a canonical key in `MODEL_PRESETS`."""
    key = preset.strip().lower().replace("-", "_")
    if key in PRESET_ALIASES:
        return PRESET_ALIASES[key]
    raise ValueError(
        f"Unknown model preset {preset!r}; expected one of {sorted(MODEL_PRESETS)} "
        f"(or aliases like muddsmall, muddMedium, muddlarge, muddXL, mudd2.8b)"
    )


def build_preset_config(preset: str, mudd_enabled: bool = True, **overrides) -> MUDDFormerConfig:
    """Build a named MUDDFormer / Transformer++ preset with optional overrides."""
    canonical = resolve_preset_name(preset)
    return MODEL_PRESETS[canonical](mudd_enabled=mudd_enabled, **overrides)


def count_parameters(model) -> Dict[str, int]:
    """Return total, trainable, embedding/head, non-embedding, and MUDD-specific parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    emb = 0
    if hasattr(model, "tok_embeddings") and model.tok_embeddings is not None:
        emb += model.tok_embeddings.weight.numel()
    if hasattr(model, "output") and model.output is not None:
        emb += model.output.weight.numel()
    mudd_params = sum(
        p.numel()
        for name, p in model.named_parameters()
        if any(tag in name for tag in ("dense_bs", "dynamic_dense", "mudd_prenorm", "mudd_postnorm"))
    )
    return {
        "total": total,
        "trainable": trainable,
        "embedding_and_head": emb,
        "non_embedding": total - emb,
        "mudd_extra": mudd_params,
    }
