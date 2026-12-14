from typing import Optional

from transformers.configuration_utils import PretrainedConfig


def find_multiple(n: int, k: int) -> int:
    if n % k == 0:
        return n
    return n + k - (n % k)


class MUDDFormerConfig(PretrainedConfig):
    model_type = "muddformer"

    """
    MUDDFormerConfig is a config class for MUDDFormer, adapted from
    https://github.com/pytorch-labs/gpt-fast/blob/main/model.py#L21
    """

    def __init__(
        self,
        block_size: int = 2048,
        vocab_size: int = 50432,
        n_layer: int = 32,
        n_head: int = 32,
        dim: int = 2560,
        intermediate_size: Optional[int] = None,
        n_local_heads: int = -1,
        head_dim: int = 64,
        rope_base: float = 10000,
        norm_eps: float = 1e-6,
        use_gradient_checkpointing: bool = False,
        is_training: bool = False,
        use_qk_norm: bool = False,
        pad_token_id: Optional[int] = None,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        tie_word_embeddings: bool = False,
        use_layer_cache: bool = True,
        dense: bool = True,
        dynamic_dense: bool = True,
        sepln: bool = True,
        dense_type: str = "qkvr",
        expand_last: bool = False,
        round64: bool = False,
        dense_dilation: int = 1,
        dense_period: int = 1,
        dynamic_mlp_dim: Optional[bool] = None,
        mudd_prenorm: bool = False,
        mudd_postnorm: bool = False,
        init_method: str = "normal",
        initializer_range: float = 0.006,
        **kwargs,
    ):
        self.block_size = block_size
        self.vocab_size = vocab_size
        self.n_layer = n_layer
        self.n_head = n_head
        self.dim = dim
        self.intermediate_size = intermediate_size
        self.n_local_heads = n_local_heads
        self.head_dim = head_dim
        self.rope_base = rope_base
        self.norm_eps = norm_eps
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.is_training = is_training
        self.use_qk_norm = use_qk_norm

        self.use_layer_cache = use_layer_cache
        self.dense = dense
        self.dynamic_dense = dynamic_dense
        self.sepln = sepln
        self.dense_type = dense_type
        self.expand_last = expand_last
        self.round64 = round64
        # Sparse MUDDFormer-k×p connectivity (Paper Section 3.5, Figure 8):
        #   - dense_dilation (k): aggregate outputs from every k-th block plus embedding & current block (default 1 = no dilation / full dense).
        #   - dense_period   (p): insert a DA module after every p blocks and after the final block (default 1 = after every block).
        if dense_dilation < 1:
            raise ValueError(f"dense_dilation ({dense_dilation}) must be >= 1")
        if dense_period < 1:
            raise ValueError(f"dense_period ({dense_period}) must be >= 1")
        self.dense_dilation = int(dense_dilation)
        self.dense_period = int(dense_period)
        self.dynamic_mlp_dim = bool(dense) if dynamic_mlp_dim is None else bool(dynamic_mlp_dim)
        self.mudd_prenorm = bool(mudd_prenorm)
        self.mudd_postnorm = bool(mudd_postnorm)
        if init_method not in ("normal", "xavier_normal"):
            raise ValueError(f"Unsupported init_method {init_method!r}; expected 'normal' or 'xavier_normal'")
        self.init_method = str(init_method)
        self.initializer_range = float(initializer_range)

        # post init
        if self.n_local_heads == -1:
            self.n_local_heads = self.n_head
        if self.intermediate_size is None:
            hidden_dim = 4 * self.dim
            n_hidden = int(2 * hidden_dim / 3)
            self.intermediate_size = find_multiple(n_hidden, 256)
        if self.dim % self.n_head != 0:
            raise ValueError(f"dim ({self.dim}) must be divisible by n_head ({self.n_head})")
        self.head_dim = self.dim // self.n_head

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )

    def has_da(self, lidx: int) -> bool:
        """Whether a Depth-wise Aggregate (DA) module is inserted after block `lidx` (0-indexed)."""
        return bool(self.dense) and ((lidx + 1) % self.dense_period == 0 or lidx == self.n_layer - 1)

    def has_multiway_input(self, lidx: int) -> bool:
        """Whether block `lidx` receives decoupled 4-way `(Q, K, V, R)` inputs from the preceding DA module."""
        return bool(self.dense) and self.dense_type == "qkvr" and lidx > 0 and self.has_da(lidx - 1)

    def persists_hidden(self, lidx: int) -> bool:
        """Whether block `lidx`'s output is persisted into the cross-layer history buffer (every `k`-th block)."""
        return bool(self.dense) and ((lidx + 1) % self.dense_dilation == 0)

    def da_num_sources(self, lidx: int) -> int:
        """Number of hidden states aggregated by DA after block `lidx` (embedding + persisted prior blocks + current)."""
        return lidx // self.dense_dilation + 2

    def num_persisted_slots(self) -> int:
        """Total number of persisted history slots (embedding slot 0 + persisted blocks)."""
        return self.n_layer // self.dense_dilation + 1
