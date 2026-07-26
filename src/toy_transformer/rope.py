"""Rotary Position Embedding (RoPE) for the ToyTransformer.

Precomputes cos/sin frequency tensors and applies rotary embeddings
to query and key tensors, encoding relative positional information
without learned position embeddings.
"""

from __future__ import annotations

import torch
from torch import nn


class RotaryPositionEmbedding(nn.Module):
    """Rotary Position Embedding (RoPE).

    Precomputes cos/sin frequency tensors for positions ``0`` through
    ``max_seq_len - 1`` and applies the rotation to Q and K tensors.

    Parameters
    ----------
    d_head:
        Per-head dimension.  Must be even.
    max_seq_len:
        Maximum sequence length the cache covers.
    base:
        Frequency base (default 10 000).
    """

    def __init__(self, d_head: int, max_seq_len: int, base: float = 10000.0) -> None:
        super().__init__()
        assert d_head % 2 == 0, f"d_head must be even, got {d_head}"

        # freq_i = 1 / (base^(2i / d_head))  for i in 0 .. d_head//2 - 1
        freqs = 1.0 / (base ** (torch.arange(0, d_head, 2).float() / d_head))

        # Position indices: 0 .. max_seq_len-1
        t = torch.arange(max_seq_len, dtype=torch.float32)

        # Outer product → (max_seq_len, d_head // 2)
        freqs_matrix = torch.outer(t, freqs)

        # Interleave each frequency to fill d_head: (max_seq_len, d_head)
        # [f0, f0, f1, f1, ...] so pairs of dimensions share the same angle
        cos_cache = torch.cos(freqs_matrix).repeat_interleave(2, dim=-1)
        sin_cache = torch.sin(freqs_matrix).repeat_interleave(2, dim=-1)

        # Register as buffers so they move with the model but aren't parameters
        self.register_buffer("cos_cache", cos_cache, persistent=False)
        self.register_buffer("sin_cache", sin_cache, persistent=False)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        """Rotate pairs of dimensions: ``[-x2, x1, -x4, x3, ...]``.

        Given ``x = [x1, x2, x3, x4, ...]`` (last dim), returns
        ``[-x2, x1, -x4, x3, ...]``.
        """
        x1 = x[..., 0::2]
        x2 = x[..., 1::2]
        return torch.stack((-x2, x1), dim=-1).flatten(-2)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        seq_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply RoPE to query and key tensors.

        Parameters
        ----------
        q:
            Query tensor of shape ``(batch, num_heads, seq_len, d_head)``.
        k:
            Key tensor of shape ``(batch, num_kv_heads, seq_len, d_head)``.
        seq_len:
            Current sequence length (must be ≤ ``max_seq_len``).

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            ``(q_rotated, k_rotated)`` with the same shapes as the inputs.
        """
        # Slice cached cos/sin to current seq_len → (seq_len, d_head)
        cos = self.cos_cache[:seq_len]  # type: ignore[index]
        sin = self.sin_cache[:seq_len]  # type: ignore[index]

        # Reshape for broadcasting: (1, 1, seq_len, d_head)
        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)

        # x_rotated = x * cos + rotate_half(x) * sin
        q_rotated = q * cos + self._rotate_half(q) * sin
        k_rotated = k * cos + self._rotate_half(k) * sin

        return q_rotated, k_rotated
