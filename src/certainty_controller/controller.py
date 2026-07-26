"""Certainty Controller (Shared Controller) — Module 3 of Longitudinal Attention.

Implements Eqs. 5–6 from the Longitudinal Attention paper:
  u_i = W_u · LN(e^{ng}_i)        (Eq. 5)
  c_i = σ(w_c^T u_i + b_c)        (Eq. 6)

The certainty c_i is computed once per token and shared across all layers.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class CertaintyOutput:
    """Structured output from the CertaintyController.

    Attributes:
        features:  (batch, seq_len, d_u) — intermediate features u_i.
        certainty: (batch, seq_len) — scalar certainty c_i ∈ [0, 1].
    """

    features: torch.Tensor
    certainty: torch.Tensor


class CertaintyController(nn.Module):
    """Shared controller that extracts local certainty from the N-gram branch.

    Implements Eqs. 5-6 from the Longitudinal Attention paper:
      u_i = W_u · LN(e^{ng}_i)        (Eq. 5)
      c_i = σ(w_c^T u_i + b_c)        (Eq. 6)

    The certainty c_i is computed once per token and shared across all layers.
    """

    def __init__(self, d_model: int, d_u: int) -> None:
        super().__init__()
        self.layer_norm = nn.LayerNorm(d_model)
        self.projection = nn.Linear(d_model, d_u, bias=False)
        self.certainty_head = nn.Linear(d_u, 1, bias=True)
        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize weights for neutral starting behavior.

        - Projection: Xavier uniform (good for linear projections)
        - Certainty head weight: Xavier uniform
        - Certainty head bias: 0 (sigmoid(0) = 0.5, neutral prior)
        - LayerNorm: default (weight=1, bias=0)
        """
        nn.init.xavier_uniform_(self.projection.weight)
        nn.init.xavier_uniform_(self.certainty_head.weight)
        nn.init.zeros_(self.certainty_head.bias)

    def forward(self, ngram_contribution: torch.Tensor) -> CertaintyOutput:
        """Compute intermediate features and certainty signal.

        Args:
            ngram_contribution: (batch, seq_len, d_model) — e^{ng}_i from Module 1.

        Returns:
            CertaintyOutput with:
              - features: (batch, seq_len, d_u)
              - certainty: (batch, seq_len), values in [0, 1]
        """
        normalized = self.layer_norm(ngram_contribution)  # (batch, seq_len, d_model)
        features = self.projection(normalized)  # (batch, seq_len, d_u)
        certainty = torch.sigmoid(
            self.certainty_head(features).squeeze(-1)  # (batch, seq_len)
        )
        return CertaintyOutput(features=features, certainty=certainty)
