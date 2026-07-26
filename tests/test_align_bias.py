"""Tests for the AlignBias module (Module 5).

Covers property-based tests and unit tests for AlignBiasOutput / AlignBias.
"""

import torch
import pytest
from hypothesis import given, settings
import hypothesis.strategies as st

# Package-level import to verify the package is importable.
import src.align_bias

from src.align_bias.align_bias import AlignBias, AlignBiasOutput


# Feature: align-bias, Property 1: Output shape, type, and slope non-negativity
# Validates: Requirements 1.2, 2.4, 4.1
@given(
    num_heads=st.sampled_from([1, 2, 4, 8]),
    batch_size=st.integers(min_value=1, max_value=4),
    seq_len=st.integers(min_value=1, max_value=64),
    beta0_init=st.floats(min_value=-2.0, max_value=2.0, allow_nan=False),
    beta1_init=st.floats(min_value=-2.0, max_value=2.0, allow_nan=False),
)
@settings(max_examples=200)
def test_property_output_shape_type_slope_nonneg(
    num_heads: int,
    batch_size: int,
    seq_len: int,
    beta0_init: float,
    beta1_init: float,
) -> None:
    """**Validates: Requirements 1.2, 2.4, 4.1**

    For any valid configuration, the forward pass returns an AlignBiasOutput
    with correct shapes and non-negative effective slopes.
    """
    module = AlignBias(num_heads=num_heads, beta0_init=beta0_init, beta1_init=beta1_init)
    certainty = torch.rand(batch_size, seq_len)

    with torch.no_grad():
        output = module(certainty)

    # Return type
    assert isinstance(output, AlignBiasOutput)

    # Bias shape: (batch, num_heads, seq_len, seq_len)
    assert output.bias.shape == (batch_size, num_heads, seq_len, seq_len)

    # Effective slopes shape: (batch, seq_len, num_heads)
    assert output.effective_slopes.shape == (batch_size, seq_len, num_heads)

    # All effective slopes are non-negative (softplus guarantee)
    assert (output.effective_slopes >= 0).all()


# Feature: align-bias, Property 2: Slope formula correctness (Eq. 10)
# Validates: Requirements 1.1, 4.3
@given(
    num_heads=st.sampled_from([1, 2, 4, 8]),
    batch_size=st.integers(min_value=1, max_value=4),
    seq_len=st.integers(min_value=1, max_value=64),
    beta0_init=st.floats(min_value=-2.0, max_value=2.0, allow_nan=False),
    beta1_init=st.floats(min_value=-2.0, max_value=2.0, allow_nan=False),
)
@settings(max_examples=200)
def test_property_slope_formula_correctness(
    num_heads: int,
    batch_size: int,
    seq_len: int,
    beta0_init: float,
    beta1_init: float,
) -> None:
    """**Validates: Requirements 1.1, 4.3**

    For any certainty tensor of shape (batch, seq_len) with values in [0, 1],
    the AlignBias effective_slopes output SHALL satisfy
    effective_slopes[b, i, k] = softplus(β_{0,k} + β_{1,k} * certainty[b, i])
    for all batch indices b, positions i, and heads k.
    """
    module = AlignBias(num_heads=num_heads, beta0_init=beta0_init, beta1_init=beta1_init)
    certainty = torch.rand(batch_size, seq_len)

    with torch.no_grad():
        output = module(certainty)

    # Manually compute expected slopes using the module's actual parameters
    # certainty: (batch, seq_len) -> (batch, seq_len, 1)
    c = certainty.unsqueeze(-1)
    # beta0, beta1: (num_heads,) broadcast with (batch, seq_len, 1)
    expected_slopes = torch.nn.functional.softplus(
        module.beta0.detach() + module.beta1.detach() * c
    )
    # expected_slopes: (batch, seq_len, num_heads)

    assert torch.allclose(output.effective_slopes, expected_slopes, atol=1e-6, rtol=1e-5), (
        f"Slope mismatch: max abs diff = {(output.effective_slopes - expected_slopes).abs().max().item()}"
    )


# Feature: align-bias, Property 3: Distance bias formula correctness (Eq. 11)
# Validates: Requirements 2.1, 2.2, 2.3, 3.4
@given(
    num_heads=st.sampled_from([1, 2, 4, 8]),
    batch_size=st.integers(min_value=1, max_value=4),
    seq_len=st.integers(min_value=1, max_value=64),
    beta0_init=st.floats(min_value=-2.0, max_value=2.0, allow_nan=False),
    beta1_init=st.floats(min_value=-2.0, max_value=2.0, allow_nan=False),
)
@settings(max_examples=200)
def test_property_distance_bias_formula_correctness(
    num_heads: int,
    batch_size: int,
    seq_len: int,
    beta0_init: float,
    beta1_init: float,
) -> None:
    """**Validates: Requirements 2.1, 2.2, 2.3, 3.4**

    For any certainty tensor of shape (batch, seq_len) with values in [0, 1]
    and content_align=False, the AlignBias bias output SHALL satisfy:
    - For positions where j <= i: bias[b, k, i, j] = -beta_{i,k} * (i - j)
    - For positions where j > i: bias[b, k, i, j] = 0
    computed independently from the module's internal state.
    """
    module = AlignBias(num_heads=num_heads, beta0_init=beta0_init, beta1_init=beta1_init)
    certainty = torch.rand(batch_size, seq_len)

    with torch.no_grad():
        output = module(certainty)

    # --- Manually compute expected bias ---

    # Step 1: slopes = softplus(beta0 + beta1 * c_i) -> (batch, seq_len, num_heads)
    c = certainty.unsqueeze(-1)  # (batch, seq_len, 1)
    slopes = torch.nn.functional.softplus(
        module.beta0.detach() + module.beta1.detach() * c
    )  # (batch, seq_len, num_heads)

    # Step 2: distance matrix d_{i,j} = i - j -> (seq_len, seq_len)
    positions = torch.arange(seq_len)
    dist = positions.unsqueeze(1) - positions.unsqueeze(0)  # (seq_len, seq_len)

    # Step 3: reshape slopes for broadcasting -> (batch, num_heads, seq_len, 1)
    s = slopes.permute(0, 2, 1).unsqueeze(-1)

    # Step 4: expected_bias = -s * dist
    expected_bias = -s * dist.float()  # (batch, num_heads, seq_len, seq_len)

    # Step 5: causal mask — zero out j > i (dist < 0 means j > i)
    causal = (dist >= 0).float()  # (seq_len, seq_len)
    expected_bias = expected_bias * causal

    assert torch.allclose(output.bias, expected_bias, atol=1e-5, rtol=1e-4), (
        f"Distance bias mismatch: max abs diff = "
        f"{(output.bias - expected_bias).abs().max().item()}"
    )


# Feature: align-bias, Property 4: Content alignment bias correctness (Eq. 12)
# Validates: Requirements 3.1, 3.3
@given(
    num_heads=st.sampled_from([1, 2, 4, 8]),
    batch_size=st.integers(min_value=1, max_value=4),
    seq_len=st.integers(min_value=1, max_value=32),
    d_u=st.sampled_from([8, 16, 32]),
    beta0_init=st.floats(min_value=-2.0, max_value=2.0, allow_nan=False),
    beta1_init=st.floats(min_value=-2.0, max_value=2.0, allow_nan=False),
)
@settings(max_examples=200)
def test_property_content_alignment_bias_correctness(
    num_heads: int,
    batch_size: int,
    seq_len: int,
    d_u: int,
    beta0_init: float,
    beta1_init: float,
) -> None:
    """**Validates: Requirements 3.1, 3.3**

    For any certainty tensor, intermediate features tensor of shape
    (batch, seq_len, d_u), and content_align=True, the AlignBias bias output
    SHALL equal the sum of the distance bias (Property 3) and the content
    alignment bias (W_{b,k} u_i)^T (W_{b,k} u_j), computed independently
    using the module's content_proj parameter.
    """
    module = AlignBias(
        num_heads=num_heads,
        beta0_init=beta0_init,
        beta1_init=beta1_init,
        content_align=True,
        d_u=d_u,
    )
    certainty = torch.rand(batch_size, seq_len)
    features = torch.randn(batch_size, seq_len, d_u) * 2.0  # values in roughly [-5, 5]

    with torch.no_grad():
        output = module(certainty, features=features)

    # --- Manually compute expected bias ---

    # Step 1: slopes = softplus(beta0 + beta1 * c_i) -> (batch, seq_len, num_heads)
    c = certainty.unsqueeze(-1)  # (batch, seq_len, 1)
    slopes = torch.nn.functional.softplus(
        module.beta0.detach() + module.beta1.detach() * c
    )  # (batch, seq_len, num_heads)

    # Step 2: distance bias (same as Property 3)
    positions = torch.arange(seq_len)
    dist = positions.unsqueeze(1) - positions.unsqueeze(0)  # (seq_len, seq_len)
    s = slopes.permute(0, 2, 1).unsqueeze(-1)  # (batch, num_heads, seq_len, 1)
    distance_bias = -s * dist.float()  # (batch, num_heads, seq_len, seq_len)
    causal = (dist >= 0).float()
    distance_bias = distance_bias * causal

    # Step 3: content bias = (W_{b,k} u_i)^T (W_{b,k} u_j)
    # content_proj: (num_heads, d_u, d_u), features: (batch, seq_len, d_u)
    # projected: (batch, num_heads, seq_len, d_u)
    projected = torch.einsum("bsd,hdo->bhso", features, module.content_proj.detach())
    # content_bias: (batch, num_heads, seq_len, seq_len)
    content_bias = torch.matmul(projected, projected.transpose(-1, -2))

    # Step 4: expected = distance_bias + content_bias
    expected_bias = distance_bias + content_bias

    assert torch.allclose(output.bias, expected_bias, atol=1e-4, rtol=1e-3), (
        f"Content alignment bias mismatch: max abs diff = "
        f"{(output.bias - expected_bias).abs().max().item()}"
    )


# Feature: align-bias, Property 5: All parameters receive gradients
# Validates: Requirements 5.3
@given(
    num_heads=st.sampled_from([1, 2, 4, 8]),
    batch_size=st.integers(min_value=1, max_value=4),
    seq_len=st.integers(min_value=1, max_value=32),
    content_align=st.sampled_from([True, False]),
    d_u=st.sampled_from([8, 16, 32]),
)
@settings(max_examples=200, deadline=None)
def test_property_all_parameters_receive_gradients(
    num_heads: int,
    batch_size: int,
    seq_len: int,
    content_align: bool,
    d_u: int,
) -> None:
    """**Validates: Requirements 5.3**

    For any AlignBias configuration and any certainty tensor with seq_len >= 1,
    computing the sum of the bias output and calling .backward() SHALL produce
    non-None gradients on every parameter returned by module.parameters().
    """
    if content_align:
        module = AlignBias(
            num_heads=num_heads,
            content_align=True,
            d_u=d_u,
        )
    else:
        module = AlignBias(num_heads=num_heads)

    certainty = torch.rand(batch_size, seq_len)

    if content_align:
        features = torch.randn(batch_size, seq_len, d_u)
        output = module(certainty, features=features)
    else:
        output = module(certainty)

    loss = output.bias.sum()
    loss.backward()

    for name, param in module.named_parameters():
        assert param.grad is not None, (
            f"Parameter '{name}' has None gradient after backward pass "
            f"(content_align={content_align}, num_heads={num_heads}, seq_len={seq_len})"
        )


# ---------------------------------------------------------------------------
# Unit tests for module structure, initialization, and edge cases (Task 2.7)
# ---------------------------------------------------------------------------

import math
import torch.nn as nn


class TestAlignBiasUnit:
    """Unit tests for AlignBias module structure, initialization, and edge cases."""

    # --- Requirement 5.1: isinstance(module, nn.Module) ---

    def test_is_nn_module(self) -> None:
        """AlignBias is a subclass of nn.Module."""
        module = AlignBias(num_heads=4)
        assert isinstance(module, nn.Module)

    # --- Requirements 1.3, 1.4: beta0 and beta1 are nn.Parameter of shape (num_heads,) ---

    def test_beta0_is_parameter_with_correct_shape(self) -> None:
        module = AlignBias(num_heads=6)
        assert isinstance(module.beta0, nn.Parameter)
        assert module.beta0.shape == (6,)

    def test_beta1_is_parameter_with_correct_shape(self) -> None:
        module = AlignBias(num_heads=6)
        assert isinstance(module.beta1, nn.Parameter)
        assert module.beta1.shape == (6,)

    # --- Requirements 6.1, 6.2: initialization values ---

    def test_beta0_initialized_to_beta0_init(self) -> None:
        module = AlignBias(num_heads=4, beta0_init=1.5)
        assert torch.allclose(module.beta0.data, torch.full((4,), 1.5))

    def test_beta1_initialized_to_beta1_init(self) -> None:
        module = AlignBias(num_heads=4, beta1_init=-0.3)
        assert torch.allclose(module.beta1.data, torch.full((4,), -0.3))

    # --- Requirement 3.2: content_proj shape ---

    def test_content_proj_shape(self) -> None:
        module = AlignBias(num_heads=4, content_align=True, d_u=16)
        assert module.content_proj.shape == (4, 16, 16)

    # --- Requirement 6.4: Xavier uniform initialization ---

    def test_content_proj_xavier_uniform_init(self) -> None:
        """content_proj values lie within Xavier uniform bounds.

        Xavier uniform for view(num_heads * d_u, d_u) gives
        bound = sqrt(6 / (d_u + d_u)) = sqrt(3 / d_u).
        """
        d_u = 16
        module = AlignBias(num_heads=4, content_align=True, d_u=d_u)
        bound = math.sqrt(3.0 / d_u)
        tolerance = 1e-6
        assert module.content_proj.data.min().item() >= -(bound + tolerance)
        assert module.content_proj.data.max().item() <= (bound + tolerance)

    # --- Requirement 3.5: content_align=True without features raises ValueError ---

    def test_content_align_without_features_raises(self) -> None:
        module = AlignBias(num_heads=4, content_align=True, d_u=8)
        certainty = torch.rand(2, 10)
        with pytest.raises(ValueError, match="features"):
            module(certainty)

    # --- Requirement 5.1: content_align=True without d_u raises ValueError ---

    def test_content_align_without_d_u_raises(self) -> None:
        with pytest.raises(ValueError, match="d_u"):
            AlignBias(num_heads=4, content_align=True)

    # --- Requirement 5.2: forward returns AlignBiasOutput with correct fields ---

    def test_forward_returns_align_bias_output(self) -> None:
        module = AlignBias(num_heads=4)
        certainty = torch.rand(2, 8)
        with torch.no_grad():
            output = module(certainty)
        assert isinstance(output, AlignBiasOutput)
        assert hasattr(output, "bias")
        assert hasattr(output, "effective_slopes")

    # --- Requirement 7.1: CUDA device placement ---

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_cuda_device_placement(self) -> None:
        module = AlignBias(num_heads=4).cuda()
        certainty = torch.rand(2, 8, device="cuda")
        with torch.no_grad():
            output = module(certainty)
        assert output.bias.device.type == "cuda"
        assert output.effective_slopes.device.type == "cuda"

    # --- Requirement 7.2: sequence length 1 edge case ---

    def test_seq_len_one(self) -> None:
        module = AlignBias(num_heads=4)
        certainty = torch.rand(1, 1)
        with torch.no_grad():
            output = module(certainty)
        assert output.bias.shape == (1, 4, 1, 1)
        assert output.effective_slopes.shape == (1, 1, 4)

    # --- Requirement 7.3: large softplus arguments produce finite slopes ---

    def test_large_softplus_args_finite(self) -> None:
        module = AlignBias(num_heads=2, beta0_init=80.0, beta1_init=80.0)
        certainty = torch.ones(1, 4)  # c_i = 1 → arg = 80 + 80*1 = 160
        with torch.no_grad():
            output = module(certainty)
        assert torch.isfinite(output.effective_slopes).all()

    # --- Requirement 7.4: large slope × distance produces finite bias ---

    def test_large_slope_distance_finite_bias(self) -> None:
        module = AlignBias(num_heads=2, beta0_init=50.0)
        certainty = torch.ones(1, 128)  # large seq_len, large slope
        with torch.no_grad():
            output = module(certainty)
        assert torch.isfinite(output.bias).all()
