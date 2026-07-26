"""Tests for the LayerSkipController module.

Covers property-based tests (Properties 1, 2, 5, 6, 7, 11) and unit tests
for LayerSkipController, LayerSkipOutput, and config validation.
"""

from __future__ import annotations

import torch
import pytest
from hypothesis import given, settings
import hypothesis.strategies as st

from src.layer_skip.layer_skip import LayerSkipController, LayerSkipOutput
from src.longitudinal_attention.config import LongitudinalConfig


# ---------------------------------------------------------------------------
# Property-based tests
# ---------------------------------------------------------------------------


# Feature: certainty-layer-skip, Property 1: Skip score formula correctness
# Validates: Requirements 1.2
@given(
    batch_size=st.integers(min_value=1, max_value=4),
    seq_len=st.integers(min_value=1, max_value=32),
    w_skip=st.floats(min_value=-5.0, max_value=5.0, allow_nan=False),
    w_I_skip=st.floats(min_value=-5.0, max_value=5.0, allow_nan=False),
    b_skip=st.floats(min_value=-5.0, max_value=5.0, allow_nan=False),
)
@settings(max_examples=200)
def test_property_skip_score_formula(
    batch_size: int,
    seq_len: int,
    w_skip: float,
    w_I_skip: float,
    b_skip: float,
) -> None:
    """Property 1: skip_score = w_skip * enriched_certainty + w_I_skip * i_term + b_skip."""
    controller = LayerSkipController()
    # Override parameters
    controller.w_skip.data.fill_(w_skip)
    controller.w_I_skip.data.fill_(w_I_skip)
    controller.b_skip.data.fill_(b_skip)

    enriched_certainty = torch.rand(batch_size, seq_len)
    i_term = torch.rand(batch_size, seq_len) * 10.0 - 5.0  # [-5, 5]

    with torch.no_grad():
        out = controller(enriched_certainty, i_term, tau_skip=0.5)

    expected = w_skip * enriched_certainty + w_I_skip * i_term + b_skip
    assert torch.allclose(out.skip_score, expected, atol=1e-5), (
        f"Skip score mismatch: max diff={( out.skip_score - expected).abs().max().item()}"
    )


# Feature: certainty-layer-skip, Property 2: Skip mask and rate derivation from score
# Validates: Requirements 1.4, 1.5
@given(
    batch_size=st.integers(min_value=1, max_value=4),
    seq_len=st.integers(min_value=1, max_value=32),
    tau=st.floats(min_value=0.01, max_value=0.99, allow_nan=False),
)
@settings(max_examples=200)
def test_property_skip_mask_and_rate(
    batch_size: int,
    seq_len: int,
    tau: float,
) -> None:
    """Property 2: skip_mask == (skip_score > tau) and skip_rate == skip_mask.float().mean()."""
    controller = LayerSkipController()
    enriched_certainty = torch.rand(batch_size, seq_len)
    i_term = torch.rand(batch_size, seq_len) * 10.0 - 5.0

    with torch.no_grad():
        out = controller(enriched_certainty, i_term, tau_skip=tau)

    expected_mask = out.skip_score > tau
    expected_rate = expected_mask.float().mean().item()

    assert torch.equal(out.skip_mask, expected_mask), "Skip mask mismatch"
    assert abs(out.skip_rate - expected_rate) < 1e-6, (
        f"Skip rate mismatch: {out.skip_rate} vs {expected_rate}"
    )


# Feature: certainty-layer-skip, Property 5: Output shape invariance
# Validates: Requirements 3.4
@given(
    batch_size=st.integers(min_value=1, max_value=4),
    seq_len=st.integers(min_value=1, max_value=32),
    tau=st.floats(min_value=0.01, max_value=0.99, allow_nan=False),
)
@settings(max_examples=200)
def test_property_output_shape_invariance(
    batch_size: int,
    seq_len: int,
    tau: float,
) -> None:
    """Property 5: Output shapes are always (B, T) regardless of skip pattern."""
    controller = LayerSkipController()
    enriched_certainty = torch.rand(batch_size, seq_len)
    i_term = torch.rand(batch_size, seq_len) * 10.0 - 5.0

    with torch.no_grad():
        out = controller(enriched_certainty, i_term, tau_skip=tau)

    assert out.skip_score.shape == (batch_size, seq_len)
    assert out.skip_mask.shape == (batch_size, seq_len)
    assert isinstance(out.skip_rate, float)


# Feature: certainty-layer-skip, Property 6: Block-level skip threshold
# Validates: Requirements 5.1, 5.2, 5.3
@given(
    batch_size=st.integers(min_value=1, max_value=4),
    seq_len=st.integers(min_value=1, max_value=32),
    block_size=st.integers(min_value=1, max_value=16),
)
@settings(max_examples=200)
def test_property_block_skip_threshold(
    batch_size: int,
    seq_len: int,
    block_size: int,
) -> None:
    """Property 6: Block skip only when >90% of tokens in block would skip."""
    controller = LayerSkipController(skip_block_size=block_size)
    # Use extreme params to get a known per-token mask
    controller.w_skip.data.fill_(1.0)
    controller.w_I_skip.data.fill_(0.0)
    controller.b_skip.data.fill_(0.0)

    enriched_certainty = torch.rand(batch_size, seq_len)
    i_term = torch.zeros(batch_size, seq_len)
    tau = 0.5

    with torch.no_grad():
        out = controller(enriched_certainty, i_term, tau_skip=tau)

    # Verify block aggregation manually
    token_mask = (enriched_certainty > tau)
    n_full = seq_len // block_size
    remainder = seq_len % block_size

    for b in range(batch_size):
        for blk in range(n_full):
            start = blk * block_size
            end = start + block_size
            frac = token_mask[b, start:end].float().mean().item()
            block_should_skip = frac > 0.9
            assert (out.skip_mask[b, start:end] == block_should_skip).all(), (
                f"Block {blk} mismatch: frac={frac}, expected_skip={block_should_skip}"
            )
        if remainder > 0:
            start = n_full * block_size
            frac = token_mask[b, start:].float().mean().item()
            block_should_skip = frac > 0.9
            assert (out.skip_mask[b, start:] == block_should_skip).all(), (
                f"Partial block mismatch: frac={frac}, expected_skip={block_should_skip}"
            )


# Feature: certainty-layer-skip, Property 7: Config validation rejects invalid parameters
# Validates: Requirements 6.5, 6.6
@given(
    tau=st.one_of(
        st.floats(max_value=0.0, allow_nan=False, allow_infinity=False),
        st.floats(min_value=1.0, allow_nan=False, allow_infinity=False),
    ),
)
@settings(max_examples=100)
def test_property_config_invalid_tau(tau: float) -> None:
    """Property 7a: Config rejects skip_tau outside (0, 1)."""
    with pytest.raises(ValueError, match="skip_tau must be in"):
        LongitudinalConfig(
            vocab_size=100, d_model=32, num_heads=4, num_kv_heads=4,
            d_ff=64, num_layers=2, max_seq_len=32, d_u=16,
            use_pid_controller=True, use_layer_skip=True,
            skip_tau=tau,
        )


@given(
    block_size=st.integers(max_value=-1),
)
@settings(max_examples=100)
def test_property_config_invalid_block_size(block_size: int) -> None:
    """Property 7b: Config rejects negative skip_block_size."""
    with pytest.raises(ValueError, match="skip_block_size must be >= 0"):
        LongitudinalConfig(
            vocab_size=100, d_model=32, num_heads=4, num_kv_heads=4,
            d_ff=64, num_layers=2, max_seq_len=32, d_u=16,
            use_pid_controller=True, use_layer_skip=True,
            skip_block_size=block_size,
        )


# Feature: certainty-layer-skip, Property 11: Skip decision determinism
# Validates: Requirements 11.1, 11.2
@given(
    batch_size=st.integers(min_value=1, max_value=4),
    seq_len=st.integers(min_value=1, max_value=32),
    tau=st.floats(min_value=0.01, max_value=0.99, allow_nan=False),
)
@settings(max_examples=200)
def test_property_skip_determinism(
    batch_size: int,
    seq_len: int,
    tau: float,
) -> None:
    """Property 11: Identical inputs produce identical outputs."""
    controller = LayerSkipController()
    enriched_certainty = torch.rand(batch_size, seq_len)
    i_term = torch.rand(batch_size, seq_len) * 10.0 - 5.0

    with torch.no_grad():
        out1 = controller(enriched_certainty, i_term, tau_skip=tau)
        out2 = controller(enriched_certainty, i_term, tau_skip=tau)

    assert torch.equal(out1.skip_score, out2.skip_score)
    assert torch.equal(out1.skip_mask, out2.skip_mask)
    assert out1.skip_rate == out2.skip_rate


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------


class TestLayerSkipControllerUnit:
    """Unit tests for LayerSkipController."""

    def test_parameter_initialization(self) -> None:
        """Req 1.1: w_skip=1.0, w_I_skip=-1.0, b_skip=0.0."""
        controller = LayerSkipController()
        assert controller.w_skip.item() == pytest.approx(1.0)
        assert controller.w_I_skip.item() == pytest.approx(-1.0)
        assert controller.b_skip.item() == pytest.approx(0.0)

    def test_is_nn_module(self) -> None:
        controller = LayerSkipController()
        assert isinstance(controller, torch.nn.Module)

    def test_parameter_count(self) -> None:
        """3 scalar parameters per controller."""
        controller = LayerSkipController()
        params = list(controller.parameters())
        assert len(params) == 3
        assert all(p.numel() == 1 for p in params)

    def test_output_is_layer_skip_output(self) -> None:
        controller = LayerSkipController()
        out = controller(torch.rand(1, 4), torch.zeros(1, 4), tau_skip=0.5)
        assert isinstance(out, LayerSkipOutput)

    def test_seq_len_one(self) -> None:
        """Edge case: single token."""
        controller = LayerSkipController()
        out = controller(torch.rand(1, 1), torch.zeros(1, 1), tau_skip=0.5)
        assert out.skip_score.shape == (1, 1)
        assert out.skip_mask.shape == (1, 1)

    def test_batch_size_one(self) -> None:
        """Edge case: single batch."""
        controller = LayerSkipController()
        out = controller(torch.rand(1, 8), torch.zeros(1, 8), tau_skip=0.5)
        assert out.skip_score.shape == (1, 8)

    def test_all_tokens_skip(self) -> None:
        """All tokens have high certainty → all skip."""
        controller = LayerSkipController()
        # enriched_certainty=1.0, i_term=0 → skip_score=1.0, tau=0.5 → all skip
        out = controller(torch.ones(2, 4), torch.zeros(2, 4), tau_skip=0.5)
        assert out.skip_mask.all()
        assert out.skip_rate == pytest.approx(1.0)

    def test_no_tokens_skip(self) -> None:
        """All tokens have low certainty → none skip."""
        controller = LayerSkipController()
        # enriched_certainty=0.0, i_term=5.0 → skip_score = 0 + (-5) + 0 = -5, tau=0.5 → none skip
        out = controller(torch.zeros(2, 4), torch.full((2, 4), 5.0), tau_skip=0.5)
        assert not out.skip_mask.any()
        assert out.skip_rate == pytest.approx(0.0)

    def test_block_size_larger_than_seq(self) -> None:
        """Edge case: block_size > T → entire sequence is one partial block."""
        controller = LayerSkipController(skip_block_size=100)
        out = controller(torch.ones(1, 4), torch.zeros(1, 4), tau_skip=0.5)
        # All tokens skip → partial block fraction = 1.0 > 0.9 → block skips
        assert out.skip_mask.all()

    def test_block_size_zero_means_per_token(self) -> None:
        """skip_block_size=0 means per-token skipping (no block aggregation)."""
        controller = LayerSkipController(skip_block_size=0)
        assert controller.skip_block_size == 0


class TestLayerSkipConfigValidation:
    """Unit tests for LongitudinalConfig layer skip validation."""

    def test_config_defaults(self) -> None:
        """Req 6.1, 6.2, 6.3: Default values."""
        cfg = LongitudinalConfig(
            vocab_size=100, d_model=32, num_heads=4, num_kv_heads=4,
            d_ff=64, num_layers=2, max_seq_len=32, d_u=16,
        )
        assert cfg.use_layer_skip is False
        assert cfg.skip_tau == 0.8
        assert cfg.skip_block_size == 0

    def test_layer_skip_requires_pid(self) -> None:
        """Req 6.4: use_layer_skip=True + use_pid_controller=False raises ValueError."""
        with pytest.raises(ValueError, match="use_layer_skip requires use_pid_controller"):
            LongitudinalConfig(
                vocab_size=100, d_model=32, num_heads=4, num_kv_heads=4,
                d_ff=64, num_layers=2, max_seq_len=32, d_u=16,
                use_layer_skip=True, use_pid_controller=False,
            )

    def test_valid_layer_skip_config(self) -> None:
        """Valid config with layer skip enabled."""
        cfg = LongitudinalConfig(
            vocab_size=100, d_model=32, num_heads=4, num_kv_heads=4,
            d_ff=64, num_layers=2, max_seq_len=32, d_u=16,
            use_pid_controller=True, use_layer_skip=True,
            skip_tau=0.7, skip_block_size=4,
        )
        assert cfg.use_layer_skip is True
        assert cfg.skip_tau == 0.7
        assert cfg.skip_block_size == 4
