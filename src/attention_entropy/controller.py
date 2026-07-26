from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class AECOutput:
    """Structured output from the AttentionEntropyController.

    Attributes:
        enriched_certainty: (batch, seq_len) — combined certainty c'_i in [0, 1].
        averaged_entropy:   (batch, seq_len) — head-averaged normalized entropy h_avg(i).
        attention_entropy:  (batch, num_heads, seq_len) — raw per-head entropy H_k(i).
    """

    enriched_certainty: torch.Tensor
    averaged_entropy: torch.Tensor
    attention_entropy: torch.Tensor


class AttentionEntropyController(nn.Module):
    """Attention Entropy Controller (AEC).

    Computes per-head attention entropy, normalizes to [0, 1], averages
    across heads, and combines with n-gram certainty via a learned linear
    combination passed through sigmoid.

    Each layer instantiates its own AEC with independent learnable
    parameters (w_1, w_2, b).

    Parameters
    ----------
    eps : float
        Small constant added inside log to prevent log(0). Default 1e-8.
    """

    def __init__(self, eps: float = 1e-8) -> None:
        super().__init__()
        self.eps = eps

        # Per-layer learnable scalars (shape (1,) each)
        self.w1 = nn.Parameter(torch.tensor([1.0]))  # passthrough init
        self.w2 = nn.Parameter(torch.tensor([0.0]))  # no entropy effect init
        self.bias = nn.Parameter(torch.tensor([0.0]))

    def forward(
        self,
        attention_entropy_or_weights: torch.Tensor,
        certainty: torch.Tensor,
        seq_len: int | None = None,
    ) -> AECOutput:
        """Compute enriched certainty from attention entropy and n-gram certainty.

        Accepts either pre-computed per-head entropy (memory-efficient path)
        or full attention weights (legacy path for backward compatibility).

        Parameters
        ----------
        attention_entropy_or_weights:
            Either pre-computed per-head entropy of shape
            ``(batch, num_heads, seq_len)`` (preferred, memory-efficient),
            or full post-softmax attention weights of shape
            ``(batch, num_heads, seq_len, seq_len)`` (legacy).
        certainty:
            N-gram certainty signal of shape ``(batch, seq_len)``,
            values in [0, 1].
        seq_len:
            Sequence length for entropy normalization. Required when
            passing pre-computed entropy. Inferred from attention weights
            when using the legacy path.

        Returns
        -------
        AECOutput
            Structured output with enriched_certainty, averaged_entropy,
            and raw attention_entropy.
        """
        if attention_entropy_or_weights.dim() == 4:
            # Legacy path: full attention weights (B, H, T, T)
            attention_weights = attention_entropy_or_weights
            raw_entropy = -(attention_weights * torch.log(attention_weights + self.eps)).sum(dim=-1)
            T = attention_weights.shape[-1]
        elif attention_entropy_or_weights.dim() == 3:
            # Memory-efficient path: pre-computed entropy (B, H, T)
            raw_entropy = attention_entropy_or_weights
            T = seq_len if seq_len is not None else certainty.shape[-1]
        else:
            raise ValueError(
                f"Expected 3D (pre-computed entropy) or 4D (attention weights) tensor, "
                f"got {attention_entropy_or_weights.dim()}D"
            )

        # Normalize  h_k(i) = H_k(i) / log(T)
        log_T = torch.log(torch.tensor(T, dtype=raw_entropy.dtype, device=raw_entropy.device))
        if T == 1:
            normalized = torch.zeros_like(raw_entropy)
        else:
            normalized = raw_entropy / log_T
        # normalized: (batch, num_heads, seq_len)

        # Head averaging  h_avg(i) = mean_k(h_k(i))
        averaged = normalized.mean(dim=1)
        # averaged: (batch, seq_len)

        # Combination  c_prime_i = sigma(w_1 * c_i + w_2 * h_avg(i) + b)
        enriched = torch.sigmoid(self.w1 * certainty + self.w2 * averaged + self.bias)
        # enriched: (batch, seq_len)

        return AECOutput(
            enriched_certainty=enriched,
            averaged_entropy=averaged,
            attention_entropy=raw_entropy,
        )
