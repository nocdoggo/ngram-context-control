"""Certainty-Conditioned Embedding Re-injection (CCEI) module."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class ReinjectionOutput:
    """Structured output from the EmbeddingReinjection module.

    Attributes:
        hidden: (batch, seq_len, d_model) — modified hidden state after
            re-injection (or unchanged if layer_idx == 0).
        injection_rate: (batch, seq_len) — per-token injection rate α(c_i),
            or zeros if layer_idx == 0.
    """
    hidden: torch.Tensor
    injection_rate: torch.Tensor


class EmbeddingReinjection(nn.Module):
    """Certainty-Conditioned Embedding Re-injection (CCEI).

    Computes a per-token injection rate conditioned on n-gram certainty
    and layer depth, then adds a scaled copy of the original embedding
    to the current hidden state.

    Each layer instantiates its own EmbeddingReinjection with independent
    learnable parameters (w_alpha, b_alpha).

    Parameters
    ----------
    alpha_max : float
        Global hyperparameter capping the maximum injection rate before
        depth decay. Stored as a non-learnable constant.
    """

    def __init__(self, alpha_max: float = 0.5) -> None:
        super().__init__()
        self.alpha_max = alpha_max

        # Per-layer learnable scalars (shape (1,) each)
        self.w_alpha = nn.Parameter(torch.tensor([0.0]))  # neutral init
        self.b_alpha = nn.Parameter(torch.tensor([0.0]))  # neutral init

    def forward(
        self,
        hidden: torch.Tensor,
        embedding: torch.Tensor,
        certainty: torch.Tensor,
        layer_idx: int,
    ) -> ReinjectionOutput:
        """Apply certainty-conditioned embedding re-injection.

        Parameters
        ----------
        hidden:
            Current hidden state of shape ``(batch, seq_len, d_model)``.
        embedding:
            Original combined embedding of shape ``(batch, seq_len, d_model)``.
        certainty:
            N-gram certainty signal of shape ``(batch, seq_len)``,
            values in [0, 1].
        layer_idx:
            0-based layer index. Layer 0 skips re-injection.

        Returns
        -------
        ReinjectionOutput
            Modified hidden state and computed injection rate.
        """
        if layer_idx == 0:
            # Layer 0: h_0 IS the embedding, skip re-injection
            return ReinjectionOutput(
                hidden=hidden,
                injection_rate=torch.zeros_like(certainty),
            )

        # Injection rate: α(c_i) = sigmoid(w_α · c_i + b_α) · α_max / l
        l = layer_idx  # 1-based depth: layer_idx 1 → l=1, etc.
        rate = torch.sigmoid(self.w_alpha * certainty + self.b_alpha) * (self.alpha_max / l)
        # rate: (batch, seq_len)

        # Re-injection: h'_l = h_l + α(c_i) · e_0
        # Broadcast rate over d_model dimension
        modified = hidden + rate.unsqueeze(-1) * embedding
        # modified: (batch, seq_len, d_model)

        return ReinjectionOutput(
            hidden=modified,
            injection_rate=rate,
        )
