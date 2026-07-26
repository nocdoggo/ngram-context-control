"""SpanCtrl (Embedding-Aware Span Control) — Module 4 of Longitudinal Attention.

Implements Eqs. 7-9 from the Longitudinal Attention paper:
  s_{i,k} = s_min + (1 - c_i) * (s_{max,k} - s_min)     (Eq. 7)
  mask^D_{i,j,k} = -softplus((d_{i,j} - s_{i,k}) / τ)    (Eq. 8)
  ŝ_{i,k} = Quantize_S(s_{i,k})                           (Eq. 9, optional)

The output mask is additive and designed to be passed to
CausalSelfAttention's attn_mask argument.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class SpanCtrlOutput:
    """Structured output from SpanCtrl.

    Attributes:
        spans: (batch, seq_len, num_heads) — per-query, per-head span values.
        mask:  (batch, num_heads, seq_len, seq_len) — additive soft distance mask.
    """

    spans: torch.Tensor
    mask: torch.Tensor


class SpanCtrl(nn.Module):
    """Embedding-Aware Span Control.

    Implements Eqs. 7-9 from the Longitudinal Attention paper:
      s_{i,k} = s_min + (1 - c_i) * (s_{max,k} - s_min)     (Eq. 7)
      mask^D_{i,j,k} = -softplus((d_{i,j} - s_{i,k}) / τ)    (Eq. 8)
      ŝ_{i,k} = Quantize_S(s_{i,k})                           (Eq. 9, optional)

    The output mask is additive and designed to be passed to
    CausalSelfAttention's attn_mask argument.
    """

    def __init__(
        self,
        num_heads: int,
        s_min: float = 32.0,
        s_max_init: float = 2048.0,
        tau: float = 1.0,
        quantize: bool = False,
        quantize_levels: list[int] | None = None,
        learnable_max_span: bool = True,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.s_min = s_min
        self.tau = tau
        self.quantize = quantize
        self.quantize_levels = quantize_levels or [256, 1024, 4096, 16384, 65536, 262144]

        # Per-head max span: learnable parameter or fixed buffer
        s_max_data = torch.full((num_heads,), s_max_init, dtype=torch.float32)
        if learnable_max_span:
            self.s_max = nn.Parameter(s_max_data)
        else:
            self.register_buffer("s_max", s_max_data)

    def _compute_spans(self, certainty: torch.Tensor) -> torch.Tensor:
        """Compute per-query, per-head spans (Eq. 7).

        Args:
            certainty: (batch, seq_len) — c_i values in [0, 1]
        Returns:
            spans: (batch, seq_len, num_heads)
        """
        # Broadcast certainty: (batch, seq_len) -> (batch, seq_len, 1)
        c = certainty.unsqueeze(-1)
        # Clamp s_max to stay above s_min to prevent degenerate spans
        s_max_clamped = torch.clamp(self.s_max, min=self.s_min + 1.0)
        # s_{i,k} = s_min + (1 - c_i) * (s_max_k - s_min)
        spans = self.s_min + (1.0 - c) * (s_max_clamped - self.s_min)
        return spans

    def _quantize_spans(self, spans: torch.Tensor) -> torch.Tensor:
        """Quantize spans to nearest value in the discrete set S (Eq. 9).

        Args:
            spans: (batch, seq_len, num_heads)
        Returns:
            quantized_spans: same shape, values from quantize_levels
        """
        levels = torch.tensor(
            self.quantize_levels, dtype=spans.dtype, device=spans.device
        )
        # For each span value, find the nearest level
        diffs = (spans.unsqueeze(-1) - levels).abs()  # (..., L)
        indices = diffs.argmin(dim=-1)  # (...)
        return levels[indices]

    def _build_mask(self, spans: torch.Tensor) -> torch.Tensor:
        """Build the soft distance mask (Eq. 8).

        Args:
            spans: (batch, seq_len, num_heads)
        Returns:
            mask: (batch, num_heads, seq_len, seq_len)
        """
        seq_len = spans.shape[1]
        device = spans.device

        # Causal distance matrix: d_{i,j} = i - j
        # Shape: (seq_len, seq_len)
        positions = torch.arange(seq_len, device=device)
        dist = positions.unsqueeze(1) - positions.unsqueeze(0)  # (seq_len, seq_len)
        dist = dist.float()

        # Rearrange spans for broadcasting:
        # spans: (batch, seq_len, num_heads) -> (batch, num_heads, seq_len, 1)
        s = spans.permute(0, 2, 1).unsqueeze(-1)

        # dist: (seq_len, seq_len) broadcasts with s: (batch, num_heads, seq_len, 1)
        # mask = -softplus((d_{i,j} - s_{i,k}) / τ)
        mask = -F.softplus((dist - s) / self.tau)

        # Zero out positions where j > i (causal region handled by base attention)
        causal = dist >= 0  # True where j <= i (d_{i,j} >= 0)
        mask = mask * causal.float()

        return mask

    def forward(self, certainty: torch.Tensor) -> SpanCtrlOutput:
        """Compute spans and soft distance mask.

        Args:
            certainty: (batch, seq_len) — c_i values in [0, 1] from CertaintyController
        Returns:
            SpanCtrlOutput with spans and mask
        """
        spans = self._compute_spans(certainty)

        if self.quantize:
            output_spans = self._quantize_spans(spans)
        else:
            output_spans = spans

        mask = self._build_mask(output_spans)

        return SpanCtrlOutput(spans=output_spans, mask=mask)
