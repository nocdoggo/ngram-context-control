"""N-gram Embedding Layer module."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from src.ngram_embedding.hash import PolynomialRollingHash
from src.ngram_embedding.over_encoding import OverEncoding


@dataclass
class NgramEmbeddingOutput:
    """Output of the NgramEmbeddingLayer forward pass.

    Attributes:
        combined: The averaged embedding (token_emb + ngram_contribution) / 2,
            shape (batch, seq_len, d_model).
        ngram_contribution: The aggregated n-gram embedding contribution,
            shape (batch, seq_len, d_model).
    """

    combined: torch.Tensor
    ngram_contribution: torch.Tensor



class NgramEmbeddingLayer(nn.Module):
    """N-gram Embedding Layer with Over-Encoding decomposition.

    Produces combined embedding = (token_emb + ngram_contribution) / 2
    and exposes ngram_contribution separately.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_gram_order: int = 3,
        num_buckets: int = 100_000,
        num_sub_tables: int = 4,
        sub_table_dim: int = 64,
        hash_base: int = 31,
    ) -> None:
        super().__init__()
        self.n_gram_order = n_gram_order
        self.d_model = d_model
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.hasher = PolynomialRollingHash(base=hash_base, num_buckets=num_buckets)
        self.over_encodings = nn.ModuleDict({
            str(n): OverEncoding(num_buckets, num_sub_tables, sub_table_dim, d_model)
            for n in range(2, n_gram_order + 1)
        })

    def _compute_ngram_indices(self, token_ids: torch.Tensor, n: int) -> torch.Tensor:
        """Compute causal n-gram hash indices for order n.

        At position i, uses tokens x_{max(0,i-n+1)} ... x_i.
        Positions with insufficient history are zero-padded on the left.

        Args:
            token_ids: (batch, seq_len)
            n: n-gram order
        Returns:
            indices: (batch, seq_len) hash bucket indices
        """
        # Left-pad with n-1 zeros for causal context
        padded = F.pad(token_ids, (n - 1, 0), value=0)  # (batch, seq_len + n - 1)

        # Extract n-gram windows: unfold last dim with size=n, step=1
        ngrams = padded.unfold(dimension=-1, size=n, step=1)  # (batch, seq_len, n)

        # Hash each n-gram window to a bucket index
        return self.hasher(ngrams)  # (batch, seq_len)

    def forward(self, token_ids: torch.Tensor) -> NgramEmbeddingOutput:
        """Compute combined embedding and n-gram contribution.

        Args:
            token_ids: (batch, seq_len) integer token IDs.

        Returns:
            NgramEmbeddingOutput with combined and ngram_contribution fields.
        """
        token_emb = self.token_embedding(token_ids)  # (batch, seq_len, d_model)

        ngram_contribution = torch.zeros_like(token_emb)
        for n in range(2, self.n_gram_order + 1):
            indices = self._compute_ngram_indices(token_ids, n)  # (batch, seq_len)
            ngram_contribution = ngram_contribution + self.over_encodings[str(n)](indices)

        combined = (token_emb + ngram_contribution) / 2

        return NgramEmbeddingOutput(
            combined=combined,
            ngram_contribution=ngram_contribution,
        )

