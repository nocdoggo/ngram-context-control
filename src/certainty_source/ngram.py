"""The paper's own certainty source, behind the CertaintySource interface.

Wraps ``NgramEmbeddingLayer`` + ``CertaintyController`` so the N-gram model and
the dense variants can be compared through one code path. The computation is
identical to ``LongitudinalTransformer``'s input stage: the combined embedding
is ``(token_emb + ngram_contribution) / 2`` and the controller reads the N-gram
contribution alone.
"""

from __future__ import annotations

import torch

from src.certainty_controller.controller import CertaintyController
from src.certainty_source.base import CertaintySource, CertaintySourceOutput
from src.ngram_embedding.layer import NgramEmbeddingLayer


class NgramCertaintySource(CertaintySource):
    """Certainty from the hashed N-gram branch (the paper's configuration)."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        d_u: int,
        n_gram_order: int = 3,
        num_buckets: int = 100_000,
        num_sub_tables: int = 4,
        sub_table_dim: int = 64,
    ) -> None:
        super().__init__()
        self.embedding = NgramEmbeddingLayer(
            vocab_size=vocab_size,
            d_model=d_model,
            n_gram_order=n_gram_order,
            num_buckets=num_buckets,
            num_sub_tables=num_sub_tables,
            sub_table_dim=sub_table_dim,
        )
        self.controller = CertaintyController(d_model=d_model, d_u=d_u)

    @property
    def token_embedding(self):  # type: ignore[override]
        """Expose the table so the LM head can stay weight-tied."""
        return self.embedding.token_embedding

    def forward(
        self,
        token_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> CertaintySourceOutput:
        emb_out = self.embedding(token_ids)
        ctrl = self.controller(emb_out.ngram_contribution)
        return CertaintySourceOutput(
            embedding=emb_out.combined,
            features=ctrl.features,
            certainty=ctrl.certainty,
        )
