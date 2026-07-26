"""PID Attention Controller — drop-in replacement for the AEC.

Implements a full PID (Proportional-Integral-Derivative) controller that
replaces the AEC's 3-parameter enrichment formula with a 5-parameter PID
formula using a zero-cost LSE spread proxy instead of Shannon entropy.

Each layer instantiates its own PIDAttentionController with independent
learnable parameters (wP, wI, wD, wc, b).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class PIDState:
    """Lightweight container for PID state threaded across layers.

    Attributes:
        i_prev: (batch, seq_len) — I-term accumulator from previous layer.
        p_prev: (batch, seq_len) — P-term from previous layer.
    """

    i_prev: torch.Tensor
    p_prev: torch.Tensor


@dataclass
class PIDOutput:
    """Structured output from PIDAttentionController.

    Attributes:
        enriched_certainty: (batch, seq_len) — final c'_{l,i} in [0, 1].
        h_proxy: (batch, seq_len) — normalized, head-averaged LSE spread.
        p_term: (batch, seq_len) — proportional term.
        i_term: (batch, seq_len) — integral term.
        d_term: (batch, seq_len) — derivative term.
        pid_state: Updated PIDState for next layer.
    """

    enriched_certainty: torch.Tensor
    h_proxy: torch.Tensor
    p_term: torch.Tensor
    i_term: torch.Tensor
    d_term: torch.Tensor
    pid_state: PIDState


class PIDAttentionController(nn.Module):
    """PID Attention Controller — drop-in replacement for AEC.

    Upgrades the AEC's ``c' = σ(w₁·c + w₂·H̄ + b)`` to a 5-parameter
    PID formula ``c' = σ(wP·P + wI·I + wD·D + wc·c + b)`` where:

    - **P** = current layer's entropy proxy (how confused now?)
    - **I** = accumulated entropy deviation across layers (persistently confused?)
    - **D** = entropy change between adjacent layers (getting worse or better?)

    The entropy proxy is derived from the LSE spread already computed
    during softmax, eliminating the per-head Shannon entropy loop.

    Parameters
    ----------
    h_target : float
        Target entropy level for the I-term accumulator. Default 0.5.
    i_max : float
        Anti-windup clamp bound for the I-term. Default 5.0.
    """

    def __init__(self, h_target: float = 0.5, i_max: float = 5.0) -> None:
        super().__init__()
        self.h_target = h_target
        self.i_max = i_max

        # Per-layer learnable scalars — passthrough initialization
        self.wP = nn.Parameter(torch.tensor([0.0]))
        self.wI = nn.Parameter(torch.tensor([0.0]))
        self.wD = nn.Parameter(torch.tensor([0.0]))
        self.wc = nn.Parameter(torch.tensor([1.0]))
        self.bias = nn.Parameter(torch.tensor([0.0]))

    def forward(
        self,
        lse: torch.Tensor,
        certainty: torch.Tensor,
        seq_len: int,
        pid_state: PIDState | None = None,
    ) -> PIDOutput:
        """Compute PID-enriched certainty from an attention entropy signal.

        Parameters
        ----------
        lse : torch.Tensor
            Per-head, per-position attention entropy signal of shape
            ``(B, H, T)``. Either log-sum-exp spread (``entropy_mode=
            "lse_proxy"``, ~0% overhead) or exact Shannon entropy
            (``entropy_mode="exact"``, ~2-5% overhead). Both signals share
            the same ``signal / log(min(i+1, T))`` normalization, which
            maps to ~[0,1] at max entropy in either case.
        certainty : torch.Tensor
            N-gram certainty signal, shape ``(B, T)``, values in [0, 1].
        seq_len : int
            Sequence length T, used for normalization denominator.
        pid_state : PIDState or None
            State from previous layer. None for layer 0 (uses zero defaults).

        Returns
        -------
        PIDOutput
            Structured output with enriched certainty, PID terms, and
            updated state for the next layer.
        """
        B, H, T = lse.shape

        # --- 1. Normalize entropy signal → H_proxy ---
        # Position i attends to min(i+1, T) positions under causal masking.
        # Denominator: log(min(i+1, T))
        positions = torch.arange(T, device=lse.device, dtype=lse.dtype)
        denom = torch.log((positions + 1).clamp(max=float(T)))
        # Position 0: log(1) = 0 → avoid division by zero
        denom[0] = 1.0

        # Normalize and average across heads: (B, H, T) → (B, T)
        h_proxy = (lse / denom.unsqueeze(0).unsqueeze(0)).mean(dim=1)
        # Position 0: single attendable position → no spread
        h_proxy[:, 0] = 0.0

        # --- 2. PID terms ---
        # Initialize state for layer 0
        if pid_state is None:
            i_prev = torch.zeros(B, T, device=lse.device, dtype=lse.dtype)
            p_prev = torch.zeros(B, T, device=lse.device, dtype=lse.dtype)
        else:
            i_prev = pid_state.i_prev
            p_prev = pid_state.p_prev

        # P-term: current confusion
        p_term = h_proxy

        # I-term: accumulated deviation with anti-windup clamping
        i_term = torch.clamp(
            i_prev + p_term - self.h_target, -self.i_max, self.i_max,
        )

        # D-term: confusion trend
        d_term = p_term - p_prev

        # --- 3. Enrichment formula ---
        enriched = torch.sigmoid(
            self.wP * p_term + self.wI * i_term + self.wD * d_term
            + self.wc * certainty + self.bias
        )

        return PIDOutput(
            enriched_certainty=enriched,
            h_proxy=h_proxy,
            p_term=p_term,
            i_term=i_term,
            d_term=d_term,
            pid_state=PIDState(i_prev=i_term, p_prev=p_term),
        )
