"""Tests for the return_lse path in CausalSelfAttention.

Covers property-based tests (Properties 1, 2, 9) and unit tests for
the LSE extraction, mutual exclusivity, and edge cases.
"""

from __future__ import annotations

import math

import torch
import pytest
from hypothesis import given, settings
import hypothesis.strategies as st

from src.toy_transformer.config import TransformerConfig
from src.toy_transformer.attention import CausalSelfAttention
from src.attention_entropy.pid_controller import PIDAttentionController


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_attention(d_model: int, num_heads: int) -> CausalSelfAttention:
    """Create a CausalSelfAttention with the given dimensions."""
    config = TransformerConfig(
        vocab_size=100,
        d_model=d_model,
        num_heads=num_heads,
        num_kv_heads=num_heads,
        d_ff=d_model * 4,
        num_layers=1,
        max_seq_len=64,
    )
    return CausalSelfAttention(config)


# ---------------------------------------------------------------------------
# Property-based tests
# ---------------------------------------------------------------------------


# Feature: pid-attention-controller, Property 1: return_lse output shape and type
# Validates: Requirements 1.1, 1.3
@given(
    batch_size=st.integers(min_value=1, max_value=4),
    seq_len=st.integers(min_value=1, max_value=32),
    d_model=st.sampled_from([16, 32, 64]),
    num_heads=st.sampled_from([1, 2, 4]),
)
@settings(max_examples=200, deadline=None)
def test_property_return_lse_output_shape(
    batch_size: int,
    seq_len: int,
    d_model: int,
    num_heads: int,
) -> None:
    """Property 1: return_lse output shape and type.

    return_lse=True returns (attn_output, lse) with correct shapes;
    return_lse=False returns a single tensor.
    """
    attn = _make_attention(d_model, num_heads)
    x = torch.randn(batch_size, seq_len, d_model)

    with torch.no_grad():
        # return_lse=True → tuple
        result_lse = attn(x, return_lse=True)
        assert isinstance(result_lse, tuple)
        attn_out, lse = result_lse
        assert attn_out.shape == (batch_size, seq_len, d_model)
        assert lse.shape == (batch_size, num_heads, seq_len)

        # return_lse=False → single tensor
        result_no_lse = attn(x, return_lse=False)
        assert isinstance(result_no_lse, torch.Tensor)
        assert result_no_lse.shape == (batch_size, seq_len, d_model)


# Feature: pid-attention-controller, Property 2: LSE values match logsumexp
# Validates: Requirements 1.5
@given(
    batch_size=st.integers(min_value=1, max_value=2),
    seq_len=st.integers(min_value=2, max_value=16),
    d_model=st.sampled_from([16, 32]),
    num_heads=st.sampled_from([1, 2, 4]),
)
@settings(max_examples=200, deadline=None)
def test_property_lse_matches_logsumexp(
    batch_size: int,
    seq_len: int,
    d_model: int,
    num_heads: int,
) -> None:
    """Property 2: LSE values match logsumexp of attention scores.

    The lse values returned by return_lse=True shall match
    scores.logsumexp(dim=-1) computed from the pre-softmax logits.
    """
    attn = _make_attention(d_model, num_heads)
    x = torch.randn(batch_size, seq_len, d_model)

    with torch.no_grad():
        # Get LSE from the return_lse path
        _, lse = attn(x, return_lse=True)

        # Manually compute scores to verify
        B, T, _ = x.shape
        q = attn.q_proj(x).view(B, T, attn.num_heads, attn.d_head).transpose(1, 2)
        k = attn.k_proj(x).view(B, T, attn.num_kv_heads, attn.d_head).transpose(1, 2)
        q, k = attn.rope(q, k, T)
        if attn.num_kv_heads < attn.num_heads:
            repeats = attn.num_heads // attn.num_kv_heads
            k = k.repeat_interleave(repeats, dim=1)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(attn.d_head)
        causal_mask = torch.triu(
            torch.full((T, T), float("-inf"), device=x.device, dtype=x.dtype),
            diagonal=1,
        )
        scores = scores + causal_mask
        expected_lse = scores.logsumexp(dim=-1)

    assert torch.allclose(lse, expected_lse, atol=1e-5, rtol=1e-5), (
        f"LSE mismatch: max diff={(lse - expected_lse).abs().max().item()}"
    )


# Feature: pid-attention-controller, Property 9: LSE spread monotonicity at extremes
# Validates: Requirements 15.2, 15.3
@given(
    seq_len=st.integers(min_value=2, max_value=32),
    num_heads=st.sampled_from([1, 2, 4]),
)
@settings(max_examples=200, deadline=None)
def test_property_lse_spread_monotonicity(
    seq_len: int,
    num_heads: int,
) -> None:
    """Property 9: LSE spread monotonicity at extremes.

    Uniform attention scores → H_proxy ≈ 1.0.
    Near-one-hot attention scores → H_proxy ≈ 0.0.
    """
    pid = PIDAttentionController()
    batch_size = 1

    # Uniform scores: all logits equal → LSE = log(num_attendable)
    # For position i: LSE = log(i+1) (causal masking)
    uniform_lse = torch.zeros(batch_size, num_heads, seq_len)
    for i in range(seq_len):
        uniform_lse[:, :, i] = math.log(max(i + 1, 1))

    with torch.no_grad():
        uniform_out = pid(uniform_lse, torch.zeros(batch_size, seq_len), seq_len)

    # For positions > 0, H_proxy should be ≈ 1.0 (uniform = max spread)
    if seq_len > 1:
        assert (uniform_out.h_proxy[:, 1:] >= 0.95).all(), (
            f"Uniform H_proxy not near 1.0: {uniform_out.h_proxy}"
        )

    # Near-one-hot: one logit dominates → LSE ≈ max_logit ≈ 0 spread
    # When one logit is much larger, logsumexp ≈ max_logit, and
    # after subtracting max (which is implicit), spread → 0
    onehot_lse = torch.zeros(batch_size, num_heads, seq_len)
    # LSE near 0 means near-one-hot (all mass on one token)

    with torch.no_grad():
        onehot_out = pid(onehot_lse, torch.zeros(batch_size, seq_len), seq_len)

    # H_proxy should be ≈ 0.0 for near-one-hot
    assert (onehot_out.h_proxy <= 0.05).all(), (
        f"One-hot H_proxy not near 0.0: {onehot_out.h_proxy}"
    )


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------


class TestReturnLSEUnit:
    """Unit tests for return_lse path edge cases and mutual exclusivity."""

    def test_mutual_exclusivity_lse_entropy(self) -> None:
        """return_lse and return_entropy cannot both be True."""
        attn = _make_attention(32, 4)
        x = torch.randn(1, 4, 32)
        with pytest.raises(ValueError, match="At most one"):
            attn(x, return_lse=True, return_entropy=True)

    def test_mutual_exclusivity_lse_weights(self) -> None:
        """return_lse and return_weights cannot both be True."""
        attn = _make_attention(32, 4)
        x = torch.randn(1, 4, 32)
        with pytest.raises(ValueError, match="At most one"):
            attn(x, return_lse=True, return_weights=True)

    def test_mutual_exclusivity_all_three(self) -> None:
        """All three return flags cannot be True simultaneously."""
        attn = _make_attention(32, 4)
        x = torch.randn(1, 4, 32)
        with pytest.raises(ValueError, match="At most one"):
            attn(x, return_lse=True, return_entropy=True, return_weights=True)

    def test_return_entropy_still_works(self) -> None:
        """Existing return_entropy path is unchanged."""
        attn = _make_attention(32, 4)
        x = torch.randn(1, 4, 32)
        with torch.no_grad():
            result = attn(x, return_entropy=True)
        assert isinstance(result, tuple)
        attn_out, entropy = result
        assert attn_out.shape == (1, 4, 32)
        assert entropy.shape == (1, 4, 4)  # (B, H, T)

    def test_return_weights_still_works(self) -> None:
        """Existing return_weights path is unchanged."""
        attn = _make_attention(32, 4)
        x = torch.randn(1, 4, 32)
        with torch.no_grad():
            result = attn(x, return_weights=True)
        assert isinstance(result, tuple)
        attn_out, weights = result
        assert attn_out.shape == (1, 4, 32)
        assert weights.shape == (1, 4, 4, 4)  # (B, H, T, T)

    def test_lse_values_finite(self) -> None:
        """LSE values should be finite for valid inputs."""
        attn = _make_attention(32, 4)
        x = torch.randn(2, 8, 32)
        with torch.no_grad():
            _, lse = attn(x, return_lse=True)
        assert torch.isfinite(lse).all()

    def test_seq_len_one(self) -> None:
        """Sequence length 1 should work with return_lse."""
        attn = _make_attention(32, 4)
        x = torch.randn(1, 1, 32)
        with torch.no_grad():
            result = attn(x, return_lse=True)
        assert isinstance(result, tuple)
        attn_out, lse = result
        assert attn_out.shape == (1, 1, 32)
        assert lse.shape == (1, 4, 1)

    def test_lse_gradient_flow(self) -> None:
        """Gradients should flow through LSE values."""
        attn = _make_attention(32, 4)
        x = torch.randn(1, 4, 32, requires_grad=True)
        attn_out, lse = attn(x, return_lse=True)
        loss = lse.sum()
        loss.backward()
        assert x.grad is not None
        assert (x.grad != 0).any()
