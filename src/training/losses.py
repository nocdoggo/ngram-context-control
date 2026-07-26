"""Loss modules for the Longitudinal Attention training objective (Eqs. 16–18).

BudgetLoss  — L_budget (Eq. 17): penalizes large normalized spans.
GateLoss    — L_gate   (Eq. 18): prevents DepthGate collapse.
CombinedLoss — L       (Eq. 16): L_LM + λ_budget * L_budget + λ_gate * L_gate.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class CombinedLossOutput:
    """Output from CombinedLoss containing all loss components.

    Attributes:
        loss: scalar — L_combined (Eq. 16), used for backward().
        lm_loss: scalar — L_LM (passed through).
        budget_loss: scalar — L_budget (Eq. 17).
        gate_loss: scalar — L_gate (Eq. 18).
    """

    loss: torch.Tensor
    lm_loss: torch.Tensor
    budget_loss: torch.Tensor
    gate_loss: torch.Tensor


class BudgetLoss(nn.Module):
    """Budget regularization loss (Eq. 17).

    Penalizes large normalized spans to encourage compact receptive fields.
    L_budget = mean( s_{i,k} / s_{max,k} )
    """

    def __init__(self, eps: float = 1e-8) -> None:
        super().__init__()
        self.eps = eps

    def forward(
        self, span_values: torch.Tensor, s_max: torch.Tensor,
    ) -> torch.Tensor:
        """Compute L_budget.

        Args:
            span_values: (batch, seq_len, num_heads) — per-head span values.
            s_max: (num_heads,) — per-head maximum span.
        Returns:
            Scalar tensor — L_budget.
        """
        normalized = span_values / (s_max.unsqueeze(0).unsqueeze(0) + self.eps)
        return normalized.mean()


class GateLoss(nn.Module):
    """Gate regularization loss (Eq. 18).

    Prevents DepthGate from collapsing to g_min everywhere.
    L_gate = mean( (g_{l,i} - g_target)^2 )
    """

    def forward(
        self, gate_values: list[torch.Tensor], g_target: float,
    ) -> torch.Tensor:
        """Compute L_gate.

        Args:
            gate_values: list of L tensors, each (batch, seq_len).
            g_target: scalar target for gate values.
        Returns:
            Scalar tensor — L_gate.
        """
        stacked = torch.stack(gate_values, dim=0)
        return ((stacked - g_target) ** 2).mean()


class CombinedLoss(nn.Module):
    """Combined training loss (Eq. 16).

    L = L_LM + λ_budget * L_budget + λ_gate * L_gate
    """

    def __init__(
        self,
        lambda_budget: float = 0.0,
        lambda_gate: float = 0.0,
        budget_eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.lambda_budget = lambda_budget
        self.lambda_gate = lambda_gate
        self.budget_loss = BudgetLoss(eps=budget_eps)
        self.gate_loss = GateLoss()

    def forward(
        self,
        lm_loss: torch.Tensor,
        span_values: torch.Tensor,
        s_max: torch.Tensor,
        gate_values: list[torch.Tensor],
        g_target: float,
    ) -> CombinedLossOutput:
        """Compute L_combined.

        Args:
            lm_loss: scalar — standard LM loss.
            span_values: (batch, seq_len, num_heads).
            s_max: (num_heads,).
            gate_values: list of (batch, seq_len) tensors.
            g_target: scalar gate target.
        Returns:
            CombinedLossOutput with all loss components.
        """
        # Short-circuit BudgetLoss when its weight is zero — lets callers
        # opt out of the span-normalization path (which requires a readable
        # ``s_max`` tensor) without paying the division either.
        if self.lambda_budget > 0.0:
            l_budget = self.budget_loss(span_values, s_max)
        else:
            l_budget = torch.zeros((), device=lm_loss.device, dtype=lm_loss.dtype)
        l_gate = self.gate_loss(gate_values, g_target)
        loss = lm_loss + self.lambda_budget * l_budget + self.lambda_gate * l_gate
        return CombinedLossOutput(
            loss=loss,
            lm_loss=lm_loss,
            budget_loss=l_budget,
            gate_loss=l_gate,
        )
