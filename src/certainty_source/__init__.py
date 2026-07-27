"""Pluggable control-signal front ends for Longitudinal Attention."""

from src.certainty_source.base import (
    CertaintySource,
    CertaintySourceOutput,
    FeatureHead,
)
from src.certainty_source.dense import (
    CausalShortConv,
    ConstantCertaintySource,
    DraftHeadCertaintySource,
    EmbeddingCertaintySource,
    LocalConvCertaintySource,
)
from src.certainty_source.ngram import NgramCertaintySource
from src.certainty_source.ngram_stats import NgramStatsCertaintySource

SOURCE_NAMES = (
    "ngram", "ngram_stats", "local_conv", "draft_head", "embedding", "constant",
)


def build_certainty_source(config) -> CertaintySource:
    """Construct the certainty source named by ``config.certainty_source``.

    Args:
        config: a ``DenseLongitudinalConfig`` (or any config carrying the same
            fields).

    Raises:
        ValueError: if ``config.certainty_source`` is not a known name.
    """
    name = config.certainty_source
    common = dict(
        vocab_size=config.vocab_size, d_model=config.d_model, d_u=config.d_u,
    )
    if name == "ngram":
        return NgramCertaintySource(
            n_gram_order=config.n_gram_order,
            num_buckets=config.num_buckets,
            num_sub_tables=config.num_sub_tables,
            sub_table_dim=config.sub_table_dim,
            **common,
        )
    if name == "ngram_stats":
        return NgramStatsCertaintySource(
            max_context=config.stats_max_context,
            num_buckets=config.stats_num_buckets,
            smoothing=config.stats_smoothing,
            min_count=config.stats_min_count,
            **common,
        )
    if name == "local_conv":
        return LocalConvCertaintySource(
            kernel_size=config.local_conv_kernel,
            mix_into_embedding=config.mix_local_into_embedding,
            **common,
        )
    if name == "draft_head":
        return DraftHeadCertaintySource(
            kernel_size=config.local_conv_kernel,
            mix_into_embedding=config.mix_local_into_embedding,
            **common,
        )
    if name == "embedding":
        return EmbeddingCertaintySource(**common)
    if name == "constant":
        return ConstantCertaintySource(**common)
    raise ValueError(
        f"unknown certainty_source {name!r}; expected one of {SOURCE_NAMES}"
    )


__all__ = [
    "CertaintySource",
    "CertaintySourceOutput",
    "FeatureHead",
    "CausalShortConv",
    "NgramCertaintySource",
    "NgramStatsCertaintySource",
    "LocalConvCertaintySource",
    "DraftHeadCertaintySource",
    "EmbeddingCertaintySource",
    "ConstantCertaintySource",
    "build_certainty_source",
    "SOURCE_NAMES",
]
