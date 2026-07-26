"""DepthGate (Anti-Drowning Residual Gate) — Module 6 of Longitudinal Attention.

Implements Eqs. 13-15 from the Longitudinal Attention paper:
  r_{l,i} = log(||AttnOut_{l,i}|| / (||h_{l,i}|| + ε))           (Eq. 13)
  g_{l,i} = g_min + (1 - g_min) * σ(θ_l - λ_r * r - λ_c * c_i)  (Eq. 14)
  h_{l+1,i} = h_{l,i} + g_{l,i} * AttnOut_{l,i}                  (Eq. 15)

The gate controls how much attention output flows into the residual
stream, preventing the depth-axis drowning failure mode.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class DepthGateOutput:
    """Structured output from DepthGate.

    Attributes:
        updated_hidden: (batch, seq_len, d_model) — gated residual update h_{l+1,i}.
        gate_values: (batch, seq_len) — per-token gate values g_{l,i}.
    """

    updated_hidden: torch.Tensor
    gate_values: torch.Tensor


class DepthGate(nn.Module):
    """Anti-Drowning Residual Gate.

    Implements Eqs. 13-15 from the Longitudinal Attention paper:
      r_{l,i} = log(||AttnOut_{l,i}|| / (||h_{l,i}|| + ε))           (Eq. 13)
      g_{l,i} = g_min + (1 - g_min) * σ(θ_l - λ_r * r - λ_c * c_i)  (Eq. 14)
      h_{l+1,i} = h_{l,i} + g_{l,i} * AttnOut_{l,i}                  (Eq. 15)

    The gate controls how much attention output flows into the residual
    stream, preventing the depth-axis drowning failure mode.
    """

    def __init__(
        self,
        d_model: int,
        g_min: float = 0.1,
        theta_init: float = 2.0,
        lambda_r_init: float = 1.0,
        lambda_c_init: float = 0.5,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.g_min = g_min
        self.eps = eps

        # Per-layer learnable parameters (Eq. 14)
        # Use 1D tensors (not scalars) for FSDP compatibility
        self.theta = nn.Parameter(torch.tensor([theta_init], dtype=torch.float32))
        self.lambda_r = nn.Parameter(torch.tensor([lambda_r_init], dtype=torch.float32))
        self.lambda_c = nn.Parameter(torch.tensor([lambda_c_init], dtype=torch.float32))

    def _compute_norm_ratio(
        self, attn_out: torch.Tensor, hidden: torch.Tensor
    ) -> torch.Tensor:
        """Compute log norm ratio (Eq. 13).

        Args:
            attn_out: (batch, seq_len, d_model)
            hidden: (batch, seq_len, d_model)
        Returns:
            r: (batch, seq_len) — log norm ratio
        """
        attn_norm = attn_out.norm(dim=-1)  # (batch, seq_len)
        hidden_norm = hidden.norm(dim=-1)  # (batch, seq_len)
        ratio = attn_norm / (hidden_norm + self.eps)
        # Clamp ratio before log to prevent -inf/+inf and gradient explosion
        r = torch.log(ratio.clamp(min=self.eps))
        r = r.clamp(-10.0, 10.0)
        return r

    def _compute_gate(
        self, norm_ratio: torch.Tensor, certainty: torch.Tensor
    ) -> torch.Tensor:
        """Compute gate values (Eq. 14).

        Args:
            norm_ratio: (batch, seq_len) — r_{l,i}
            certainty: (batch, seq_len) — c_i in [0, 1]
        Returns:
            gate: (batch, seq_len) — g_{l,i} in [g_min, 1]
        """
        logit = self.theta - self.lambda_r * norm_ratio - self.lambda_c * certainty
        gate = self.g_min + (1.0 - self.g_min) * torch.sigmoid(logit)
        return gate

    def forward(
        self,
        attn_out: torch.Tensor,
        hidden: torch.Tensor,
        certainty: torch.Tensor,
    ) -> DepthGateOutput:
        """Compute gated residual update.

        Args:
            attn_out: (batch, seq_len, d_model) — attention output
            hidden: (batch, seq_len, d_model) — current residual stream
            certainty: (batch, seq_len) — certainty signal from CertaintyController
        Returns:
            DepthGateOutput with updated_hidden and gate_values
        """
        # Eq. 13: log norm ratio
        norm_ratio = self._compute_norm_ratio(attn_out, hidden)

        # Eq. 14: gate computation
        gate = self._compute_gate(norm_ratio, certainty)

        # Eq. 15: gated residual update
        # gate: (batch, seq_len) -> (batch, seq_len, 1) for broadcasting
        updated_hidden = hidden + gate.unsqueeze(-1) * attn_out

        return DepthGateOutput(updated_hidden=updated_hidden, gate_values=gate)
