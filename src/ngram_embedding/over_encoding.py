"""Over-Encoding: K sub-tables with linear projection."""

import torch
import torch.nn as nn


class OverEncoding(nn.Module):
    """Over-Encoding: K sub-tables with linear projection.

    Each sub-table has shape (num_buckets, sub_table_dim).
    Concatenated output is projected to d_model via a learned linear map.
    """

    def __init__(
        self,
        num_buckets: int,
        num_sub_tables: int,
        sub_table_dim: int,
        d_model: int,
    ) -> None:
        super().__init__()
        self.sub_tables = nn.ModuleList(
            [nn.Embedding(num_buckets, sub_table_dim) for _ in range(num_sub_tables)]
        )
        self.projection = nn.Linear(
            num_sub_tables * sub_table_dim, d_model, bias=False
        )
        nn.init.xavier_uniform_(self.projection.weight)

    def forward(self, bucket_indices: torch.Tensor) -> torch.Tensor:
        """Look up each sub-table, concatenate, and project to d_model.

        Args:
            bucket_indices: shape (batch, seq_len) — hash bucket indices.

        Returns:
            embeddings: shape (batch, seq_len, d_model).
        """
        parts = [table(bucket_indices) for table in self.sub_tables]
        concatenated = torch.cat(parts, dim=-1)
        return self.projection(concatenated)
