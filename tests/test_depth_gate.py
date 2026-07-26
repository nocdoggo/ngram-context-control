"""Tests for the DepthGate module (Module 6).

Covers property-based tests and unit tests for DepthGateOutput / DepthGate.
"""

import math

import torch
import torch.nn as nn
import pytest
from hypothesis import given, settings, assume
import hypothesis.strategies as st

# Package-level import to verify the package is importable.
import src.depth_gate

from src.depth_gate.depth_gate import DepthGate, DepthGateOutput


# ---------------------------------------------------------------------------
# Property-based tests
# ---------------------------------------------------------------------------


# Feature: depth-gate, Property 1: Output shape and type correctness
# Validates: Requirements 1.2, 2.2, 3.2, 4.1
@given(
    d_model=st.sampled_from([16, 32, 64, 128]),
    batch_size=st.integers(min_value=1, max_value=4),
    seq_len=st.integers(min_value=1, max_value=32),
    g_min=st.floats(min_value=0.01, max_value=0.5, allow_nan=False),
    theta_init=st.floats(min_value=-2.0, max_value=4.0, allow_nan=False),
    lambda_r_init=st.floats(min_value=0.0, max_value=3.0, allow_nan=False),
    lambda_c_init=st.floats(min_value=0.0, max_value=3.0, allow_nan=False),
)
@settings(max_examples=200)
def test_property_output_shape_and_type(
    d_model: int,
    batch_size: int,
    seq_len: int,
    g_min: float,
    theta_init: float,
    lambda_r_init: float,
    lambda_c_init: float,
) -> None:
    """**Validates: Requirements 1.2, 2.2, 3.2, 4.1**

    For any valid configuration, the forward pass returns a DepthGateOutput
    with updated_hidden of shape (batch, seq_len, d_model) and gate_values
    of shape (batch, seq_len).
    """
    module = DepthGate(
        d_model=d_model,
        g_min=g_min,
        theta_init=theta_init,
        lambda_r_init=lambda_r_init,
        lambda_c_init=lambda_c_init,
    )
    attn_out = torch.randn(batch_size, seq_len, d_model) * 2.0
    hidden = torch.randn(batch_size, seq_len, d_model) * 2.0
    certainty = torch.rand(batch_size, seq_len)

    with torch.no_grad():
        output = module(attn_out, hidden, certainty)

    assert isinstance(output, DepthGateOutput)
    assert output.updated_hidden.shape == (batch_size, seq_len, d_model)
    assert output.gate_values.shape == (batch_size, seq_len)


# Feature: depth-gate, Property 2: Gate value bounds invariant
# Validates: Requirements 2.6
@given(
    d_model=st.sampled_from([16, 32, 64, 128]),
    batch_size=st.integers(min_value=1, max_value=4),
    seq_len=st.integers(min_value=1, max_value=32),
    g_min=st.floats(min_value=0.01, max_value=0.5, allow_nan=False),
    theta_init=st.floats(min_value=-2.0, max_value=4.0, allow_nan=False),
    lambda_r_init=st.floats(min_value=0.0, max_value=3.0, allow_nan=False),
    lambda_c_init=st.floats(min_value=0.0, max_value=3.0, allow_nan=False),
)
@settings(max_examples=200)
def test_property_gate_value_bounds(
    d_model: int,
    batch_size: int,
    seq_len: int,
    g_min: float,
    theta_init: float,
    lambda_r_init: float,
    lambda_c_init: float,
) -> None:
    """**Validates: Requirements 2.6**

    For any inputs and configuration with g_min in (0, 0.5], all gate_values
    satisfy g_min <= gate_values <= 1.0.
    """
    module = DepthGate(
        d_model=d_model,
        g_min=g_min,
        theta_init=theta_init,
        lambda_r_init=lambda_r_init,
        lambda_c_init=lambda_c_init,
    )
    attn_out = torch.randn(batch_size, seq_len, d_model) * 5.0
    hidden = torch.randn(batch_size, seq_len, d_model) * 5.0
    certainty = torch.rand(batch_size, seq_len)

    with torch.no_grad():
        output = module(attn_out, hidden, certainty)

    assert (output.gate_values >= g_min - 1e-7).all(), (
        f"Gate below g_min: min={output.gate_values.min().item()}, g_min={g_min}"
    )
    assert (output.gate_values <= 1.0 + 1e-7).all(), (
        f"Gate above 1.0: max={output.gate_values.max().item()}"
    )


# Feature: depth-gate, Property 3: Norm ratio and gate formula correctness (Eqs. 13 + 14)
# Validates: Requirements 1.1, 2.1
@given(
    d_model=st.sampled_from([16, 32, 64, 128]),
    batch_size=st.integers(min_value=1, max_value=4),
    seq_len=st.integers(min_value=1, max_value=32),
    g_min=st.floats(min_value=0.01, max_value=0.5, allow_nan=False),
    theta_init=st.floats(min_value=-2.0, max_value=4.0, allow_nan=False),
    lambda_r_init=st.floats(min_value=0.0, max_value=3.0, allow_nan=False),
    lambda_c_init=st.floats(min_value=0.0, max_value=3.0, allow_nan=False),
)
@settings(max_examples=200)
def test_property_norm_ratio_and_gate_formula(
    d_model: int,
    batch_size: int,
    seq_len: int,
    g_min: float,
    theta_init: float,
    lambda_r_init: float,
    lambda_c_init: float,
) -> None:
    """**Validates: Requirements 1.1, 2.1**

    The gate_values output matches the manual computation of Eqs. 13 + 14
    within floating-point tolerance.
    """
    module = DepthGate(
        d_model=d_model,
        g_min=g_min,
        theta_init=theta_init,
        lambda_r_init=lambda_r_init,
        lambda_c_init=lambda_c_init,
    )
    attn_out = torch.randn(batch_size, seq_len, d_model) * 2.0
    hidden = torch.randn(batch_size, seq_len, d_model) * 2.0
    certainty = torch.rand(batch_size, seq_len)

    with torch.no_grad():
        output = module(attn_out, hidden, certainty)

    # Manual computation
    eps = module.eps
    theta = module.theta.detach()
    lr = module.lambda_r.detach()
    lc = module.lambda_c.detach()

    attn_norm = attn_out.norm(dim=-1)
    hidden_norm = hidden.norm(dim=-1)
    r = torch.log(attn_norm / (hidden_norm + eps))
    logit = theta - lr * r - lc * certainty
    expected_gate = g_min + (1.0 - g_min) * torch.sigmoid(logit)

    assert torch.allclose(output.gate_values, expected_gate, atol=1e-6, rtol=1e-5), (
        f"Gate formula mismatch: max abs diff = "
        f"{(output.gate_values - expected_gate).abs().max().item()}"
    )


# Feature: depth-gate, Property 4: Gated residual update formula correctness (Eq. 15)
# Validates: Requirements 3.1
@given(
    d_model=st.sampled_from([16, 32, 64, 128]),
    batch_size=st.integers(min_value=1, max_value=4),
    seq_len=st.integers(min_value=1, max_value=32),
    g_min=st.floats(min_value=0.01, max_value=0.5, allow_nan=False),
    theta_init=st.floats(min_value=-2.0, max_value=4.0, allow_nan=False),
    lambda_r_init=st.floats(min_value=0.0, max_value=3.0, allow_nan=False),
    lambda_c_init=st.floats(min_value=0.0, max_value=3.0, allow_nan=False),
)
@settings(max_examples=200)
def test_property_gated_residual_update_formula(
    d_model: int,
    batch_size: int,
    seq_len: int,
    g_min: float,
    theta_init: float,
    lambda_r_init: float,
    lambda_c_init: float,
) -> None:
    """**Validates: Requirements 3.1**

    The updated_hidden output matches hidden + gate_values.unsqueeze(-1) * attn_out
    within floating-point tolerance.
    """
    module = DepthGate(
        d_model=d_model,
        g_min=g_min,
        theta_init=theta_init,
        lambda_r_init=lambda_r_init,
        lambda_c_init=lambda_c_init,
    )
    attn_out = torch.randn(batch_size, seq_len, d_model) * 2.0
    hidden = torch.randn(batch_size, seq_len, d_model) * 2.0
    certainty = torch.rand(batch_size, seq_len)

    with torch.no_grad():
        output = module(attn_out, hidden, certainty)

    # Manual: h_{l+1} = h + g * attn_out
    expected = hidden + output.gate_values.unsqueeze(-1) * attn_out

    assert torch.allclose(output.updated_hidden, expected, atol=1e-6, rtol=1e-5), (
        f"Residual update mismatch: max abs diff = "
        f"{(output.updated_hidden - expected).abs().max().item()}"
    )


# Feature: depth-gate, Property 5: All parameters receive gradients
# Validates: Requirements 5.3
@given(
    d_model=st.sampled_from([16, 32, 64, 128]),
    batch_size=st.integers(min_value=1, max_value=4),
    seq_len=st.integers(min_value=1, max_value=32),
)
@settings(max_examples=200, deadline=None)
def test_property_all_parameters_receive_gradients(
    d_model: int,
    batch_size: int,
    seq_len: int,
) -> None:
    """**Validates: Requirements 5.3**

    Computing the sum of updated_hidden and calling .backward() produces
    non-None gradients on every parameter returned by module.parameters().
    """
    module = DepthGate(d_model=d_model)
    attn_out = torch.randn(batch_size, seq_len, d_model)
    hidden = torch.randn(batch_size, seq_len, d_model)
    certainty = torch.rand(batch_size, seq_len)

    output = module(attn_out, hidden, certainty)
    loss = output.updated_hidden.sum()
    loss.backward()

    for name, param in module.named_parameters():
        assert param.grad is not None, (
            f"Parameter '{name}' has None gradient after backward pass"
        )


# Feature: depth-gate, Property 6: Gate decreases for large norm ratios
# Validates: Requirements 7.3
@given(
    d_model=st.sampled_from([16, 32, 64, 128]),
    batch_size=st.integers(min_value=1, max_value=4),
    seq_len=st.integers(min_value=1, max_value=32),
    scale=st.floats(min_value=1.5, max_value=5.0, allow_nan=False),
    lambda_r_init=st.floats(min_value=0.1, max_value=3.0, allow_nan=False),
)
@settings(max_examples=200)
def test_property_gate_decreases_for_large_norm_ratios(
    d_model: int,
    batch_size: int,
    seq_len: int,
    scale: float,
    lambda_r_init: float,
) -> None:
    """**Validates: Requirements 7.3**

    If attn_out_large has strictly larger L2 norm than attn_out_small at every
    position, then gate_values with attn_out_large <= gate_values with
    attn_out_small (when lambda_r > 0).
    """
    module = DepthGate(d_model=d_model, lambda_r_init=lambda_r_init)

    # Generate attn_out_small with guaranteed non-zero norms
    attn_out_small = torch.rand(batch_size, seq_len, d_model) * 4.0 + 0.1
    attn_out_large = attn_out_small * scale  # strictly larger norms

    hidden = torch.randn(batch_size, seq_len, d_model) * 2.0
    certainty = torch.rand(batch_size, seq_len)

    with torch.no_grad():
        out_small = module(attn_out_small, hidden, certainty)
        out_large = module(attn_out_large, hidden, certainty)

    assert (out_large.gate_values <= out_small.gate_values + 1e-6).all(), (
        f"Gate did not decrease for larger norms: "
        f"max violation = {(out_large.gate_values - out_small.gate_values).max().item()}"
    )


# ---------------------------------------------------------------------------
# Unit tests for module structure, initialization, and edge cases (Task 2.8)
# ---------------------------------------------------------------------------


class TestDepthGateUnit:
    """Unit tests for DepthGate module structure, initialization, and edge cases."""

    # --- Requirement 5.1: isinstance(module, nn.Module) ---

    def test_is_nn_module(self) -> None:
        """DepthGate is a subclass of nn.Module."""
        module = DepthGate(d_model=64)
        assert isinstance(module, nn.Module)

    # --- Requirements 2.3, 2.4, 2.5: theta, lambda_r, lambda_c are nn.Parameter and scalar ---

    def test_theta_is_scalar_parameter(self) -> None:
        module = DepthGate(d_model=64)
        assert isinstance(module.theta, nn.Parameter)
        assert module.theta.shape == (1,)  # 1D for FSDP compatibility

    def test_lambda_r_is_scalar_parameter(self) -> None:
        module = DepthGate(d_model=64)
        assert isinstance(module.lambda_r, nn.Parameter)
        assert module.lambda_r.shape == (1,)  # 1D for FSDP compatibility

    def test_lambda_c_is_scalar_parameter(self) -> None:
        module = DepthGate(d_model=64)
        assert isinstance(module.lambda_c, nn.Parameter)
        assert module.lambda_c.shape == (1,)  # 1D for FSDP compatibility

    # --- Requirements 6.1, 6.2, 6.3: initialization values ---

    def test_theta_initialized_to_theta_init(self) -> None:
        module = DepthGate(d_model=64, theta_init=3.5)
        assert torch.allclose(module.theta.data, torch.tensor([3.5]))

    def test_lambda_r_initialized_to_lambda_r_init(self) -> None:
        module = DepthGate(d_model=64, lambda_r_init=2.0)
        assert torch.allclose(module.lambda_r.data, torch.tensor([2.0]))

    def test_lambda_c_initialized_to_lambda_c_init(self) -> None:
        module = DepthGate(d_model=64, lambda_c_init=0.8)
        assert torch.allclose(module.lambda_c.data, torch.tensor([0.8]))

    # --- Requirement 6.4: theta_init=2.0 yields gate ≈ 0.89 for zero inputs ---

    def test_default_init_gate_value(self) -> None:
        """With theta_init=2.0, g_min=0.1, zero norm ratio and zero certainty,
        gate ≈ g_min + (1 - g_min) * σ(2.0) ≈ 0.1 + 0.9 * 0.8808 ≈ 0.8927."""
        module = DepthGate(d_model=64, g_min=0.1, theta_init=2.0)
        # Use equal-norm attn_out and hidden so r = log(1) = 0
        attn_out = torch.ones(1, 1, 64)
        hidden = torch.ones(1, 1, 64)
        certainty = torch.zeros(1, 1)

        with torch.no_grad():
            output = module(attn_out, hidden, certainty)

        expected = 0.1 + 0.9 * torch.sigmoid(torch.tensor(2.0)).item()
        assert abs(output.gate_values.item() - expected) < 1e-5, (
            f"Expected gate ≈ {expected:.4f}, got {output.gate_values.item():.4f}"
        )

    # --- Requirements 1.4, 7.4: zero-norm hidden produces finite output ---

    def test_zero_norm_hidden_finite_output(self) -> None:
        module = DepthGate(d_model=32)
        attn_out = torch.randn(1, 4, 32)
        hidden = torch.zeros(1, 4, 32)
        certainty = torch.rand(1, 4)

        with torch.no_grad():
            output = module(attn_out, hidden, certainty)

        assert torch.isfinite(output.updated_hidden).all()
        assert torch.isfinite(output.gate_values).all()

    # --- Requirement 7.5: all-zero inputs produce finite output ---

    def test_all_zero_inputs_finite_output(self) -> None:
        module = DepthGate(d_model=32)
        attn_out = torch.zeros(1, 4, 32)
        hidden = torch.zeros(1, 4, 32)
        certainty = torch.zeros(1, 4)

        with torch.no_grad():
            output = module(attn_out, hidden, certainty)

        assert torch.isfinite(output.updated_hidden).all()
        assert torch.isfinite(output.gate_values).all()

    # --- Requirement 5.2: forward returns DepthGateOutput with correct fields ---

    def test_forward_returns_depth_gate_output(self) -> None:
        module = DepthGate(d_model=64)
        attn_out = torch.randn(2, 8, 64)
        hidden = torch.randn(2, 8, 64)
        certainty = torch.rand(2, 8)

        with torch.no_grad():
            output = module(attn_out, hidden, certainty)

        assert isinstance(output, DepthGateOutput)
        assert hasattr(output, "updated_hidden")
        assert hasattr(output, "gate_values")

    # --- Requirement 7.1: CUDA device placement ---

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_cuda_device_placement(self) -> None:
        module = DepthGate(d_model=64).cuda()
        attn_out = torch.randn(2, 8, 64, device="cuda")
        hidden = torch.randn(2, 8, 64, device="cuda")
        certainty = torch.rand(2, 8, device="cuda")

        with torch.no_grad():
            output = module(attn_out, hidden, certainty)

        assert output.updated_hidden.device.type == "cuda"
        assert output.gate_values.device.type == "cuda"

    # --- Requirement 7.2: sequence length 1 edge case ---

    def test_seq_len_one(self) -> None:
        module = DepthGate(d_model=32)
        attn_out = torch.randn(1, 1, 32)
        hidden = torch.randn(1, 1, 32)
        certainty = torch.rand(1, 1)

        with torch.no_grad():
            output = module(attn_out, hidden, certainty)

        assert output.updated_hidden.shape == (1, 1, 32)
        assert output.gate_values.shape == (1, 1)

    # --- Requirement 1.3: eps configurability ---

    def test_eps_default(self) -> None:
        module = DepthGate(d_model=64)
        assert module.eps == 1e-6

    def test_eps_custom(self) -> None:
        module = DepthGate(d_model=64, eps=1e-8)
        assert module.eps == 1e-8
