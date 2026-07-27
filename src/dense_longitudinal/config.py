"""Configuration for Longitudinal Attention on a dense Transformer."""

from __future__ import annotations

from dataclasses import dataclass

from src.longitudinal_attention.config import LongitudinalConfig

_SOURCES = (
    "ngram", "ngram_stats", "local_conv", "draft_head", "embedding", "constant",
)


@dataclass(frozen=True)
class DenseLongitudinalConfig(LongitudinalConfig):
    """``LongitudinalConfig`` plus the choice of control-signal front end.

    Every actuator field is inherited unchanged — the point of this extension
    is that the actuators and the PID controller do not need to know which
    source is driving them.

    Attributes:
        certainty_source: which ``CertaintySource`` to build. ``"ngram"``
            reproduces the paper's model through the same code path.
        local_conv_kernel: receptive field of the causal short convolution used
            by the ``local_conv`` and ``draft_head`` sources. Widths of 3-5 are
            the usual range for short convolutions in LM Transformers.
        mix_local_into_embedding: if True, the local-context vector is also
            averaged into the embedding handed to layer 0, mirroring the N-gram
            model. Default False so that any measured gain is attributable to
            control rather than to added local mixing capacity.
        draft_loss_weight: weight on the ``draft_head`` source's auxiliary
            next-token loss.
        stats_max_context: longest context length used by the ``ngram_stats``
            source; it backs off from here down to 1.
        stats_num_buckets: size of each hashed statistics table.
        stats_smoothing: add-λ mass for the smoothed conditional distribution.
            Must be > 0, otherwise singleton contexts report zero entropy and
            the rarest contexts look like the most predictable ones.
        stats_min_count: minimum observations before an order is trusted.
    """

    certainty_source: str = "local_conv"
    local_conv_kernel: int = 4
    mix_local_into_embedding: bool = False
    draft_loss_weight: float = 0.1

    stats_max_context: int = 3
    stats_num_buckets: int = 1 << 18
    stats_smoothing: float = 0.1
    stats_min_count: int = 5

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.certainty_source not in _SOURCES:
            raise ValueError(
                f"certainty_source must be one of {_SOURCES}, "
                f"got {self.certainty_source!r}"
            )
        if self.local_conv_kernel < 1:
            raise ValueError(
                f"local_conv_kernel must be >= 1, got {self.local_conv_kernel}"
            )
        if self.draft_loss_weight < 0.0:
            raise ValueError(
                f"draft_loss_weight must be >= 0, got {self.draft_loss_weight}"
            )
        if self.stats_max_context < 1:
            raise ValueError(
                f"stats_max_context must be >= 1, got {self.stats_max_context}"
            )
        if self.stats_smoothing <= 0.0:
            raise ValueError(
                f"stats_smoothing must be > 0, got {self.stats_smoothing}"
            )
