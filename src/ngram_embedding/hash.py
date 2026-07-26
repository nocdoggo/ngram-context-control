"""Polynomial rolling hash for n-gram token sequences."""

import torch


class PolynomialRollingHash:
    """Computes polynomial rolling hash for n-gram token sequences.

    Hash formula: h = (sum_{j=0}^{n-1} x_j * base^{n-1-j}) mod num_buckets
    Uses Horner's method with iterative modular arithmetic to prevent overflow.
    """

    def __init__(self, base: int = 31, num_buckets: int = 100_000) -> None:
        self.base = base
        self.num_buckets = num_buckets

    def __call__(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Compute polynomial rolling hash over the last dimension.

        Args:
            token_ids: shape (..., n) — last dim is the n-gram token sequence.

        Returns:
            hash indices: shape (...) — one index per n-gram, in [0, num_buckets).
        """
        n = token_ids.shape[-1]
        h = torch.zeros(
            token_ids.shape[:-1], dtype=torch.long, device=token_ids.device
        )
        for j in range(n):
            h = (h * self.base + token_ids[..., j]) % self.num_buckets
        return h
