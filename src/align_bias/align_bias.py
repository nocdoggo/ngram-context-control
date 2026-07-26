"""AlignBias (N-gram Alignment Bias) — Module 5 of Longitudinal Attention.

Implements Eqs. 10-12 from the Longitudinal Attention paper:
  β_{i,k} = softplus(β_{0,k} + β_{1,k} * c_i)              (Eq. 10)
  bias^B_{i,j,k} = -β_{i,k} * d_{i,j},  for j ≤ i          (Eq. 11)
  bias^{B,content}_{i,j,k} = (W_{b,k} u_i)^T (W_{b,k} u_j) (Eq. 12, optional)

The output bias is additive and designed to be passed to
CausalSelfAttention's attn_bias argument.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class AlignBiasOutput:
    """Structured output from AlignBias.

    Attributes:
        bias: (batch, num_heads, seq_len, seq_len) — additive attention bias.
        effective_slopes: (batch, seq_len, num_heads) — β_{i,k} values.
    """

    bias: torch.Tensor
    effective_slopes: torch.Tensor


class AlignBias(nn.Module):
    """N-gram Alignment Bias.

    Implements Eqs. 10-12 from the Longitudinal Attention paper:
      β_{i,k} = softplus(β_{0,k} + β_{1,k} * c_i)              (Eq. 10)
      bias^B_{i,j,k} = -β_{i,k} * d_{i,j},  for j ≤ i          (Eq. 11)
      bias^{B,content}_{i,j,k} = (W_{b,k} u_i)^T (W_{b,k} u_j) (Eq. 12, optional)

    The output bias is additive and designed to be passed to
    CausalSelfAttention's attn_bias argument.
    """

    def __init__(
        self,
        num_heads: int,
        beta0_init: float = 0.0,
        beta1_init: float = 0.0,
        content_align: bool = False,
        d_u: int | None = None,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.content_align = content_align

        # Per-head learnable parameters (Eq. 10)
        self.beta0 = nn.Parameter(
            torch.full((num_heads,), beta0_init, dtype=torch.float32)
        )
        self.beta1 = nn.Parameter(
            torch.full((num_heads,), beta1_init, dtype=torch.float32)
        )

        # Optional content alignment projections (Eq. 12)
        if content_align:
            if d_u is None:
                raise ValueError("d_u must be provided when content_align=True")
            self.content_proj = nn.Parameter(torch.empty(num_heads, d_u, d_u))
            nn.init.xavier_uniform_(self.content_proj.view(num_heads * d_u, d_u))

    def _compute_slopes(self, certainty: torch.Tensor) -> torch.Tensor:
        """Compute per-query, per-head effective slopes (Eq. 10).

        Args:
            certainty: (batch, seq_len) — c_i values in [0, 1]
        Returns:
            slopes: (batch, seq_len, num_heads) — β_{i,k} ≥ 0
        """
        # c: (batch, seq_len, 1) for broadcasting with (num_heads,)
        c = certainty.unsqueeze(-1)
        # β_{i,k} = softplus(β_{0,k} + β_{1,k} * c_i)
        slopes = F.softplus(self.beta0 + self.beta1 * c)
        return slopes

    def _build_distance_bias(self, slopes: torch.Tensor) -> torch.Tensor:
        """Build the causal distance bias (Eq. 11).

        Args:
            slopes: (batch, seq_len, num_heads) — β_{i,k}
        Returns:
            bias: (batch, num_heads, seq_len, seq_len)
        """
        seq_len = slopes.shape[1]
        device = slopes.device

        # Causal distance matrix: d_{i,j} = i - j
        positions = torch.arange(seq_len, device=device)
        dist = positions.unsqueeze(1) - positions.unsqueeze(0)  # (seq_len, seq_len)
        dist = dist.float()

        # slopes: (batch, seq_len, num_heads) -> (batch, num_heads, seq_len, 1)
        s = slopes.permute(0, 2, 1).unsqueeze(-1)

        # bias = -β_{i,k} * d_{i,j}
        bias = -s * dist  # (batch, num_heads, seq_len, seq_len)

        # Zero out positions where j > i (future positions)
        causal = dist >= 0  # True where j <= i
        bias = bias * causal.float()

        return bias

    def _compute_content_bias(self, features: torch.Tensor) -> torch.Tensor:
        """Compute content alignment bias (Eq. 12).

        Args:
            features: (batch, seq_len, d_u) — u_i from CertaintyController
        Returns:
            bias: (batch, num_heads, seq_len, seq_len)
        """
        # Project features per head: W_{b,k} u_i
        # content_proj: (num_heads, d_u, d_u), features: (batch, seq_len, d_u)
        # projected: (batch, num_heads, seq_len, d_u)
        projected = torch.einsum("bsd,hdo->bhso", features, self.content_proj)

        # Dot product: (W_{b,k} u_i)^T (W_{b,k} u_j)
        bias = torch.matmul(projected, projected.transpose(-1, -2))
        # (batch, num_heads, seq_len, seq_len)

        return bias

    def forward(
        self,
        certainty: torch.Tensor,
        features: torch.Tensor | None = None,
    ) -> AlignBiasOutput:
        """Compute alignment bias.

        Args:
            certainty: (batch, seq_len) — c_i values in [0, 1] from CertaintyController
            features: (batch, seq_len, d_u) — u_i from CertaintyController
                      (required if content_align=True)
        Returns:
            AlignBiasOutput with bias and effective_slopes
        """
        if self.content_align and features is None:
            raise ValueError(
                "features (intermediate u_i from CertaintyController) must be provided "
                "when content_align=True"
            )

        slopes = self._compute_slopes(certainty)
        bias = self._build_distance_bias(slopes)

        if self.content_align and features is not None:
            content_bias = self._compute_content_bias(features)
            bias = bias + content_bias

        return AlignBiasOutput(bias=bias, effective_slopes=slopes)
