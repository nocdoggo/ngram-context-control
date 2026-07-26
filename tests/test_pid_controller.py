"""Tests for the PID Attention Controller module.

Covers property-based tests (Properties 3–6, 10) and unit tests for
PIDState, PIDOutput, and PIDAttentionController.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import pytest
from hypothesis import given, settings, assume
import hypothesis.strategies as st

from src.attention_entropy.pid_controller import (
    PIDAttentionController,
    PIDOutput,
    PIDState,
)


# ---------------------------------------------------------------------------
# Property-based tests
# ---------------------------------------------------------------------------


# Feature: pid-attention-controller, Property 3: H_proxy normalization and range
# Validates: Requirements 2.1, 2.2, 2.3, 2.4
@given(
    batch_size=st.integers(min_value=1, max_value=4),
    num_heads=st.integers(min_value=1, max_value=8),
    seq_len=st.integers(min_value=1, max_value=32),
)
@settings(max_examples=200)
def test_property_h_proxy_normalization_and_range(
    batch_size: int,
    num_heads: int,
    seq_len: int,
) -> None:
    """Property 3: H_proxy normalization and range.

    For any raw LSE tensor of shape (B, H, T), the PID controller's H_proxy
    shall have shape (B, T), position 0 is 0.0, and all values in [0, 1].
    """
    controller = PIDAttentionController()
    # Generate per-position LSE values bounded by log(min(i+1, T)) to simulate
    # valid causal attention distributions. Position i attends to i+1 tokens,
    # so the maximum LSE at position i is log(min(i+1, T)).
    positions = torch.arange(seq_len, dtype=torch.float32)
    per_pos_max = torch.log((positions + 1).clamp(max=float(seq_len)).clamp(min=1.0))
    per_pos_max[0] = 0.0  # position 0: log(1) = 0
    # Shape: (1, 1, T) for broadcasting
    lse = torch.rand(batch_size, num_heads, seq_len) * per_pos_max.unsqueeze(0).unsqueeze(0)
    certainty = torch.rand(batch_size, seq_len)

    with torch.no_grad():
        output = controller(lse, certainty, seq_len)

    # Shape check
    assert output.h_proxy.shape == (batch_size, seq_len)

    # Position 0 is 0.0
    assert torch.allclose(output.h_proxy[:, 0], torch.zeros(batch_size)), (
        f"Position 0 H_proxy not zero: {output.h_proxy[:, 0]}"
    )

    # Range [0, 1] — allow small tolerance for floating point
    assert (output.h_proxy >= -1e-6).all(), (
        f"H_proxy below 0: min={output.h_proxy.min().item()}"
    )
    assert (output.h_proxy <= 1.0 + 1e-6).all(), (
        f"H_proxy above 1: max={output.h_proxy.max().item()}"
    )


# Feature: pid-attention-controller, Property 4: PID formula correctness
# Validates: Requirements 3.1, 3.2, 3.3, 3.4, 3.5, 7.2, 7.3
@given(
    batch_size=st.integers(min_value=1, max_value=4),
    seq_len=st.integers(min_value=2, max_value=16),
    h_target=st.floats(min_value=0.1, max_value=0.9, allow_nan=False),
    i_max=st.floats(min_value=1.0, max_value=10.0, allow_nan=False),
)
@settings(max_examples=200)
def test_property_pid_formula_correctness(
    batch_size: int,
    seq_len: int,
    h_target: float,
    i_max: float,
) -> None:
    """Property 4: PID formula correctness.

    For any inputs, the PID controller shall compute P, I, D terms and
    enriched certainty matching the formulas exactly.
    """
    controller = PIDAttentionController(h_target=h_target, i_max=i_max)
    # Set non-trivial parameters for testing
    with torch.no_grad():
        controller.wP.fill_(0.5)
        controller.wI.fill_(0.3)
        controller.wD.fill_(0.2)
        controller.wc.fill_(0.8)
        controller.bias.fill_(0.1)

    num_heads = 4
    max_lse = math.log(max(seq_len, 2))
    lse = torch.rand(batch_size, num_heads, seq_len) * max_lse
    certainty = torch.rand(batch_size, seq_len)
    i_prev = torch.randn(batch_size, seq_len) * 0.5
    p_prev = torch.rand(batch_size, seq_len)
    pid_state = PIDState(i_prev=i_prev, p_prev=p_prev)

    with torch.no_grad():
        output = controller(lse, certainty, seq_len, pid_state)

    # Manual computation of H_proxy
    positions = torch.arange(seq_len, dtype=lse.dtype)
    denom = torch.log((positions + 1).clamp(max=float(seq_len)))
    denom[0] = 1.0
    expected_h_proxy = (lse / denom.unsqueeze(0).unsqueeze(0)).mean(dim=1)
    expected_h_proxy[:, 0] = 0.0

    # P = H_proxy
    expected_p = expected_h_proxy
    # I = clamp(I_prev + P - h_target, -i_max, i_max)
    expected_i = torch.clamp(i_prev + expected_p - h_target, -i_max, i_max)
    # D = P - P_prev
    expected_d = expected_p - p_prev
    # c' = σ(wP·P + wI·I + wD·D + wc·c + b)
    expected_enriched = torch.sigmoid(
        0.5 * expected_p + 0.3 * expected_i + 0.2 * expected_d
        + 0.8 * certainty + 0.1
    )

    assert torch.allclose(output.p_term, expected_p, atol=1e-5), (
        f"P-term mismatch: max diff={( output.p_term - expected_p).abs().max().item()}"
    )
    assert torch.allclose(output.i_term, expected_i, atol=1e-5), (
        f"I-term mismatch: max diff={(output.i_term - expected_i).abs().max().item()}"
    )
    assert torch.allclose(output.d_term, expected_d, atol=1e-5), (
        f"D-term mismatch: max diff={(output.d_term - expected_d).abs().max().item()}"
    )
    assert torch.allclose(output.enriched_certainty, expected_enriched, atol=1e-5), (
        f"Enriched certainty mismatch: max diff="
        f"{(output.enriched_certainty - expected_enriched).abs().max().item()}"
    )


# Feature: pid-attention-controller, Property 5: I-term anti-windup invariant
# Validates: Requirements 4.1, 4.3
@given(
    batch_size=st.integers(min_value=1, max_value=4),
    seq_len=st.integers(min_value=2, max_value=16),
    num_layers=st.integers(min_value=2, max_value=6),
    i_max=st.floats(min_value=1.0, max_value=10.0, allow_nan=False),
)
@settings(max_examples=200)
def test_property_i_term_anti_windup(
    batch_size: int,
    seq_len: int,
    num_layers: int,
    i_max: float,
) -> None:
    """Property 5: I-term anti-windup invariant.

    For any sequence of PID controller invocations across layers,
    the I-term shall satisfy -i_max <= I_l(i) <= i_max.
    """
    controller = PIDAttentionController(i_max=i_max)
    num_heads = 4
    max_lse = math.log(max(seq_len, 2))

    pid_state = None
    for _ in range(num_layers):
        lse = torch.rand(batch_size, num_heads, seq_len) * max_lse
        certainty = torch.rand(batch_size, seq_len)

        with torch.no_grad():
            output = controller(lse, certainty, seq_len, pid_state)

        assert (output.i_term >= -i_max - 1e-6).all(), (
            f"I-term below -i_max: min={output.i_term.min().item()}, i_max={i_max}"
        )
        assert (output.i_term <= i_max + 1e-6).all(), (
            f"I-term above i_max: max={output.i_term.max().item()}, i_max={i_max}"
        )
        pid_state = output.pid_state


# Feature: pid-attention-controller, Property 6: Passthrough initialization
# Validates: Requirements 6.1, 6.2, 6.3, 6.4, 6.5, 6.6
@given(
    batch_size=st.integers(min_value=1, max_value=4),
    num_heads=st.integers(min_value=1, max_value=8),
    seq_len=st.integers(min_value=1, max_value=32),
)
@settings(max_examples=200)
def test_property_passthrough_initialization(
    batch_size: int,
    num_heads: int,
    seq_len: int,
) -> None:
    """Property 6: Passthrough initialization.

    When parameters are at init values (wP=0, wI=0, wD=0, wc=1, b=0),
    enriched certainty shall equal σ(c) regardless of LSE input.
    """
    controller = PIDAttentionController()
    max_lse = math.log(max(seq_len, 2))
    lse = torch.rand(batch_size, num_heads, seq_len) * max_lse
    certainty = torch.rand(batch_size, seq_len)

    with torch.no_grad():
        output = controller(lse, certainty, seq_len)

    expected = torch.sigmoid(certainty)
    assert torch.allclose(output.enriched_certainty, expected, atol=1e-6), (
        f"Passthrough mismatch: max diff="
        f"{(output.enriched_certainty - expected).abs().max().item()}"
    )


# Feature: pid-attention-controller, Property 10: Finite output invariant
# Validates: Requirements 15.5
@given(
    batch_size=st.integers(min_value=1, max_value=4),
    num_heads=st.integers(min_value=1, max_value=8),
    seq_len=st.integers(min_value=1, max_value=32),
)
@settings(max_examples=200)
def test_property_finite_output_invariant(
    batch_size: int,
    num_heads: int,
    seq_len: int,
) -> None:
    """Property 10: Finite output invariant.

    For any valid inputs, all output fields shall be finite (no NaN or Inf).
    """
    controller = PIDAttentionController()
    max_lse = math.log(max(seq_len, 2))
    lse = torch.rand(batch_size, num_heads, seq_len) * max_lse
    certainty = torch.rand(batch_size, seq_len)
    i_prev = torch.randn(batch_size, seq_len)
    p_prev = torch.rand(batch_size, seq_len)
    pid_state = PIDState(i_prev=i_prev, p_prev=p_prev)

    with torch.no_grad():
        output = controller(lse, certainty, seq_len, pid_state)

    assert torch.isfinite(output.enriched_certainty).all(), "enriched_certainty has non-finite values"
    assert torch.isfinite(output.h_proxy).all(), "h_proxy has non-finite values"
    assert torch.isfinite(output.p_term).all(), "p_term has non-finite values"
    assert torch.isfinite(output.i_term).all(), "i_term has non-finite values"
    assert torch.isfinite(output.d_term).all(), "d_term has non-finite values"


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------


class TestPIDControllerUnit:
    """Unit tests for PIDAttentionController structure, init, and edge cases."""

    def test_is_nn_module(self) -> None:
        controller = PIDAttentionController()
        assert isinstance(controller, nn.Module)

    def test_parameter_initialization(self) -> None:
        """Verify passthrough initialization values."""
        controller = PIDAttentionController()
        assert torch.allclose(controller.wP.data, torch.tensor([0.0]))
        assert torch.allclose(controller.wI.data, torch.tensor([0.0]))
        assert torch.allclose(controller.wD.data, torch.tensor([0.0]))
        assert torch.allclose(controller.wc.data, torch.tensor([1.0]))
        assert torch.allclose(controller.bias.data, torch.tensor([0.0]))

    def test_parameter_count(self) -> None:
        """5 scalar parameters per layer."""
        controller = PIDAttentionController()
        params = list(controller.parameters())
        assert len(params) == 5
        for p in params:
            assert p.shape == (1,)

    def test_config_defaults(self) -> None:
        controller = PIDAttentionController()
        assert controller.h_target == 0.5
        assert controller.i_max == 5.0

    def test_config_custom(self) -> None:
        controller = PIDAttentionController(h_target=0.3, i_max=10.0)
        assert controller.h_target == 0.3
        assert controller.i_max == 10.0

    def test_seq_len_one(self) -> None:
        """Sequence length 1: H_proxy is 0, enriched = σ(wc·c + b)."""
        controller = PIDAttentionController()
        lse = torch.rand(1, 4, 1)
        certainty = torch.tensor([[0.7]])

        with torch.no_grad():
            output = controller(lse, certainty, seq_len=1)

        assert output.h_proxy.shape == (1, 1)
        assert output.h_proxy.item() == 0.0
        expected = torch.sigmoid(torch.tensor(0.7))
        assert abs(output.enriched_certainty.item() - expected.item()) < 1e-6

    def test_output_is_pid_output(self) -> None:
        controller = PIDAttentionController()
        lse = torch.rand(2, 4, 8)
        certainty = torch.rand(2, 8)

        with torch.no_grad():
            output = controller(lse, certainty, seq_len=8)

        assert isinstance(output, PIDOutput)
        assert isinstance(output.pid_state, PIDState)

    def test_pid_state_none_defaults_to_zeros(self) -> None:
        """When pid_state=None (layer 0), I_prev and P_prev default to 0."""
        controller = PIDAttentionController()
        lse = torch.zeros(1, 2, 4)
        certainty = torch.rand(1, 4)

        with torch.no_grad():
            output = controller(lse, certainty, seq_len=4, pid_state=None)

        # With zero LSE, H_proxy is 0, P=0, I=clamp(0+0-0.5)=-0.5, D=0-0=0
        assert torch.allclose(output.p_term, torch.zeros(1, 4))

    def test_enriched_certainty_in_zero_one(self) -> None:
        """Enriched certainty is always in [0, 1] (sigmoid output)."""
        controller = PIDAttentionController()
        with torch.no_grad():
            controller.wP.fill_(10.0)
            controller.wI.fill_(10.0)
            controller.wD.fill_(10.0)

        lse = torch.rand(2, 4, 8) * 5.0
        certainty = torch.rand(2, 8)

        with torch.no_grad():
            output = controller(lse, certainty, seq_len=8)

        assert (output.enriched_certainty >= 0.0).all()
        assert (output.enriched_certainty <= 1.0).all()

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_cuda_device_placement(self) -> None:
        controller = PIDAttentionController().cuda()
        lse = torch.rand(2, 4, 8, device="cuda")
        certainty = torch.rand(2, 8, device="cuda")

        with torch.no_grad():
            output = controller(lse, certainty, seq_len=8)

        assert output.enriched_certainty.device.type == "cuda"
        assert output.h_proxy.device.type == "cuda"
