"""Position-wise feed-forward network for the ToyTransformer."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.toy_transformer.config import TransformerConfig


class FeedForward(nn.Module):
    """Position-wise feed-forward network: Linear → GELU → Dropout → Linear → Dropout."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.w1 = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.w2 = nn.Linear(config.d_ff, config.d_model, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, d_model)
        Returns:
            output: (batch, seq_len, d_model)
        """
        return self.dropout(self.w2(self.dropout(F.gelu(self.w1(x)))))
