"""TransformerConfig — centralised hyperparameters for the ToyTransformer."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TransformerConfig:
    """Holds every hyperparameter for the ToyTransformer and its sub-components.

    Uses ``frozen=True`` so configs are immutable after creation.
    ``num_kv_heads`` and ``d_ff`` default to ``num_heads`` and ``4 * d_model``
    respectively when left as ``None``.
    """

    # Core transformer params
    num_layers: int = 4
    d_model: int = 256
    num_heads: int = 4
    num_kv_heads: int | None = None  # defaults to num_heads
    d_ff: int | None = None  # defaults to 4 * d_model
    vocab_size: int = 32000
    max_seq_len: int = 2048
    dropout: float = 0.1

    # N-gram embedding params (passed to NgramEmbeddingLayer)
    n_gram_order: int = 3
    num_buckets: int = 100_000
    num_sub_tables: int = 4
    sub_table_dim: int = 64

    # RoPE
    rope_base: float = 10000.0

    def __post_init__(self) -> None:
        if self.num_kv_heads is None:
            object.__setattr__(self, "num_kv_heads", self.num_heads)
        if self.d_ff is None:
            object.__setattr__(self, "d_ff", 4 * self.d_model)
        assert self.d_model % self.num_heads == 0, (
            f"d_model ({self.d_model}) must be divisible by num_heads ({self.num_heads})"
        )
        assert self.num_heads % self.num_kv_heads == 0, (  # type: ignore[operator]
            f"num_heads ({self.num_heads}) must be divisible by num_kv_heads ({self.num_kv_heads})"
        )

    @property
    def d_head(self) -> int:
        """Per-head dimension: ``d_model // num_heads``."""
        return self.d_model // self.num_heads
