"""Certainty-Conditioned Dense Connections (CCDC) module."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class CCDCOutput:
    """Structured output from the CertaintyConditionedDenseConnections module.

    Attributes:
        combined_input: (batch, seq_len, d_model) — weighted combination of
            all previous layer outputs, used as input to the current layer.
        dense_weights: (batch, seq_len, num_sources) — per-token weights
            over source layers, summing to 1.0 along the source dimension.
    """
    combined_input: torch.Tensor
    dense_weights: torch.Tensor


class CertaintyConditionedDenseConnections(nn.Module):
    """Certainty-Conditioned Dense Connections (CCDC).

    Computes per-token weights over all previous layer outputs conditioned
    on n-gram certainty, then produces a weighted combination as input to
    the current layer.

    Each layer l > 0 instantiates its own CCDC with num_sources=l,
    giving it independent learnable parameters (a, b) of shape (l,) each.

    Parameters
    ----------
    num_sources : int
        Number of source layers (equal to the current layer index l).
        Must be >= 1.
    """

    def __init__(self, num_sources: int) -> None:
        super().__init__()
        assert num_sources >= 1, "num_sources must be >= 1"
        self.num_sources = num_sources

        # Learnable scalars per source layer, shape (num_sources,) each
        self.a = nn.Parameter(torch.zeros(num_sources))  # certainty-independent bias
        self.b = nn.Parameter(torch.zeros(num_sources))  # certainty slope

    def forward(
        self,
        previous_outputs: list[torch.Tensor],
        certainty: torch.Tensor,
    ) -> CCDCOutput:
        """Compute certainty-conditioned dense connections.

        Parameters
        ----------
        previous_outputs:
            List of tensors [h_0, h_1, ..., h_{l-1}], each of shape
            ``(batch, seq_len, d_model)``. Length must equal num_sources.
        certainty:
            N-gram certainty signal of shape ``(batch, seq_len)``,
            values in [0, 1].

        Returns
        -------
        CCDCOutput
            Combined input and dense weights.
        """
        if len(previous_outputs) != self.num_sources:
            raise ValueError(
                f"Expected {self.num_sources} previous outputs, "
                f"got {len(previous_outputs)}"
            )

        # Logits: a_j + b_j * c_i for each source j
        # certainty: (batch, seq_len) -> (batch, seq_len, 1)
        # a, b: (num_sources,) -> broadcast to (batch, seq_len, num_sources)
        logits = self.a + self.b * certainty.unsqueeze(-1)
        # logits: (batch, seq_len, num_sources)

        # Dense weights via softmax over source dimension
        dense_weights = torch.softmax(logits, dim=-1)
        # dense_weights: (batch, seq_len, num_sources)

        # Stack previous outputs: (batch, seq_len, num_sources, d_model)
        stacked = torch.stack(previous_outputs, dim=2)

        # Weighted combination: sum over source dimension
        # dense_weights: (batch, seq_len, num_sources) -> (batch, seq_len, num_sources, 1)
        combined_input = (dense_weights.unsqueeze(-1) * stacked).sum(dim=2)
        # combined_input: (batch, seq_len, d_model)

        return CCDCOutput(
            combined_input=combined_input,
            dense_weights=dense_weights,
        )
