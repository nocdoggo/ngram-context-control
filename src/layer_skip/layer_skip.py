"""LayerSkipController — per-layer skip decision module.

Computes skip_score = w_skip * enriched_certainty + w_I_skip * I_term + b_skip
and produces a boolean skip_mask based on tau_skip threshold.

Instantiated per-layer when use_layer_skip=True, each with independent
learnable parameters. Inference-only: never invoked during training.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class LayerSkipOutput:
    """Structured output from LayerSkipController."""

    skip_score: torch.Tensor  # (batch, seq_len) — raw skip scores
    skip_mask: torch.Tensor   # (batch, seq_len) — boolean, True = skip
    skip_rate: float          # scalar — fraction of tokens skipped


class LayerSkipController(nn.Module):
    """Per-layer skip decision module.

    Computes skip_score = w_skip * enriched_certainty + w_I_skip * I_term + b_skip
    and produces a boolean skip_mask based on tau_skip threshold.

    Parameters
    ----------
    skip_block_size : int
        Block size for GPU-efficient block-level skipping.
        0 = per-token skipping (default).
        >0 = group tokens into blocks; skip entire block if >90% of
        tokens would individually skip.
    """

    def __init__(self, skip_block_size: int = 0) -> None:
        super().__init__()
        self.skip_block_size = skip_block_size

        # Per-layer learnable scalars
        self.w_skip = nn.Parameter(torch.tensor([1.0]))
        self.w_I_skip = nn.Parameter(torch.tensor([-1.0]))
        self.b_skip = nn.Parameter(torch.tensor([0.0]))

    def forward(
        self,
        enriched_certainty: torch.Tensor,  # (B, T)
        i_term: torch.Tensor,              # (B, T)
        tau_skip: float,                    # threshold
    ) -> LayerSkipOutput:
        """Compute skip decision for each token.

        Parameters
        ----------
        enriched_certainty : torch.Tensor
            PID-enriched certainty signal, shape (B, T), values in [0, 1].
        i_term : torch.Tensor
            PID I-term accumulator from previous layer, shape (B, T).
        tau_skip : float
            Skip threshold in (0, 1). Tokens with skip_score > tau_skip
            are skipped.

        Returns
        -------
        LayerSkipOutput
            skip_score, skip_mask, and skip_rate.
        """
        # 1. Compute skip score
        skip_score = (
            self.w_skip * enriched_certainty
            + self.w_I_skip * i_term
            + self.b_skip
        )

        # 2. Per-token mask
        token_mask = skip_score > tau_skip

        # 3. Block-level aggregation (optional)
        if self.skip_block_size > 0:
            skip_mask = self._block_aggregate(token_mask)
        else:
            skip_mask = token_mask

        # 4. Skip rate
        skip_rate = skip_mask.float().mean().item()

        return LayerSkipOutput(
            skip_score=skip_score,
            skip_mask=skip_mask,
            skip_rate=skip_rate,
        )

    def _block_aggregate(self, token_mask: torch.Tensor) -> torch.Tensor:
        """Aggregate per-token mask into block-level decisions.

        A block is skipped if >90% of its tokens would individually skip.
        Handles partial final blocks with the same threshold.
        """
        B, T = token_mask.shape
        bs = self.skip_block_size
        n_full = T // bs
        remainder = T % bs

        parts: list[torch.Tensor] = []

        if n_full > 0:
            # Reshape full blocks: (B, n_full, bs)
            full_blocks = token_mask[:, : n_full * bs].view(B, n_full, bs)
            # Block skips if >90% of tokens would skip
            block_skip = full_blocks.float().mean(dim=-1) > 0.9  # (B, n_full)
            # Expand back to token level
            block_mask = (
                block_skip.unsqueeze(-1).expand(-1, -1, bs).reshape(B, n_full * bs)
            )
            parts.append(block_mask)

        if remainder > 0:
            # Partial block: same threshold
            partial = token_mask[:, n_full * bs :]  # (B, remainder)
            partial_skip = partial.float().mean(dim=-1, keepdim=True) > 0.9  # (B, 1)
            partial_mask = partial_skip.expand(-1, remainder)  # (B, remainder)
            parts.append(partial_mask)

        return torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]
