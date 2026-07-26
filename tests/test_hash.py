"""Property-based tests for PolynomialRollingHash.

# Feature: ngram-embedding, Property 1: Hash correctness against reference implementation
# Validates: Requirements 1.1, 1.2
"""

import torch
from hypothesis import given, settings, assume
import hypothesis.strategies as st

from src.ngram_embedding.hash import PolynomialRollingHash


# ---------------------------------------------------------------------------
# Reference implementation (pure-Python, arbitrary-precision)
# ---------------------------------------------------------------------------

def reference_hash(tokens: list[int], base: int, num_buckets: int) -> int:
    """Pure-Python polynomial rolling hash using Horner's method."""
    h = 0
    for x in tokens:
        h = (h * base + x) % num_buckets
    return h


# ---------------------------------------------------------------------------
# Hypothesis strategies
# ---------------------------------------------------------------------------

token_ids_strategy = st.lists(
    st.integers(min_value=0, max_value=10_000),
    min_size=1,
    max_size=10,
)
base_strategy = st.integers(min_value=2, max_value=127)
num_buckets_strategy = st.integers(min_value=1, max_value=200_000)


# ---------------------------------------------------------------------------
# Property 1: Hash correctness against reference implementation
# ---------------------------------------------------------------------------

class TestHashCorrectnessProperty:
    """**Validates: Requirements 1.1, 1.2**"""

    @given(
        tokens=token_ids_strategy,
        base=base_strategy,
        num_buckets=num_buckets_strategy,
    )
    @settings(max_examples=200)
    def test_hash_matches_reference(self, tokens, base, num_buckets):
        """PolynomialRollingHash output matches pure-Python reference for
        arbitrary token sequences, bases, and bucket counts."""
        hasher = PolynomialRollingHash(base=base, num_buckets=num_buckets)
        tensor = torch.tensor([tokens], dtype=torch.long)  # shape (1, n)
        result = hasher(tensor).item()

        expected = reference_hash(tokens, base, num_buckets)
        assert result == expected, (
            f"Mismatch: tokens={tokens}, base={base}, num_buckets={num_buckets} "
            f"→ got {result}, expected {expected}"
        )

    @given(
        tokens=token_ids_strategy,
        base=base_strategy,
        num_buckets=st.integers(min_value=100_000, max_value=200_000),
    )
    @settings(max_examples=200)
    def test_hash_matches_reference_large_buckets(self, tokens, base, num_buckets):
        """Same correctness property, but restricted to large num_buckets
        (100,000+) to exercise overflow-prevention paths."""
        hasher = PolynomialRollingHash(base=base, num_buckets=num_buckets)
        tensor = torch.tensor([tokens], dtype=torch.long)
        result = hasher(tensor).item()

        expected = reference_hash(tokens, base, num_buckets)
        assert result == expected

    @given(
        token=st.integers(min_value=0, max_value=10_000),
        base=base_strategy,
        num_buckets=num_buckets_strategy,
    )
    @settings(max_examples=200)
    def test_hash_matches_reference_single_token(self, token, base, num_buckets):
        """Single-token sequences: hash should equal token % num_buckets."""
        hasher = PolynomialRollingHash(base=base, num_buckets=num_buckets)
        tensor = torch.tensor([[token]], dtype=torch.long)
        result = hasher(tensor).item()

        expected = reference_hash([token], base, num_buckets)
        assert result == expected
