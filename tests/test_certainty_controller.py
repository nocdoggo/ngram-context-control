"""Tests for the CertaintyController module (Module 3).

Covers property-based tests and unit tests for CertaintyOutput / CertaintyController.
"""

import torch
import pytest
from hypothesis import given, settings
import hypothesis.strategies as st

# Package-level import to verify the package is importable.
import src.certainty_controller

from src.certainty_controller.controller import CertaintyController, CertaintyOutput


# ---------------------------------------------------------------------------
# Hypothesis strategies for CertaintyController property tests
# ---------------------------------------------------------------------------

_D_MODEL_VALUES = st.sampled_from([64, 128, 256, 512])
_D_U_VALUES = st.sampled_from([8, 16, 32, 64])


@st.composite
def certainty_controller_inputs(draw):
    """Draw a random (CertaintyController, input_tensor, expected dims) tuple.

    Ensures d_u < d_model and generates a float32 input tensor in [-10, 10].
    """
    d_model = draw(_D_MODEL_VALUES)
    d_u = draw(_D_U_VALUES.filter(lambda u: u < d_model))
    batch_size = draw(st.integers(min_value=1, max_value=8))
    seq_len = draw(st.integers(min_value=1, max_value=128))

    module = CertaintyController(d_model=d_model, d_u=d_u)
    module.eval()

    input_tensor = torch.randn(batch_size, seq_len, d_model) * 10.0

    return module, input_tensor, batch_size, seq_len, d_u


# ---------------------------------------------------------------------------
# Property 1: Output shape and certainty range
# ---------------------------------------------------------------------------


# Feature: certainty-controller, Property 1: Output shape and certainty range
# Validates: Requirements 1.2, 2.2, 3.1, 3.2, 3.3, 4.3
@given(data=certainty_controller_inputs())
@settings(max_examples=200)
def test_output_shape_and_certainty_range(data):
    """**Validates: Requirements 1.2, 2.2, 3.1, 3.2, 3.3, 4.3**

    For any valid batch size (1-8), sequence length (1-128), d_model (64-512),
    and d_u (8-64 where d_u < d_model), the CertaintyController forward pass
    SHALL return a CertaintyOutput where features has shape (batch, seq_len, d_u)
    and certainty has shape (batch, seq_len) with all values in [0, 1].
    """
    module, input_tensor, batch_size, seq_len, d_u = data

    with torch.no_grad():
        output = module(input_tensor)

    # Return type is CertaintyOutput
    assert isinstance(output, CertaintyOutput), (
        f"Expected CertaintyOutput, got {type(output).__name__}"
    )

    # Features shape: (batch, seq_len, d_u)
    assert output.features.shape == (batch_size, seq_len, d_u), (
        f"Expected features shape ({batch_size}, {seq_len}, {d_u}), "
        f"got {tuple(output.features.shape)}"
    )

    # Certainty shape: (batch, seq_len)
    assert output.certainty.shape == (batch_size, seq_len), (
        f"Expected certainty shape ({batch_size}, {seq_len}), "
        f"got {tuple(output.certainty.shape)}"
    )

    # All certainty values in [0, 1]
    assert output.certainty.min().item() >= 0.0, (
        f"Certainty min {output.certainty.min().item()} < 0"
    )
    assert output.certainty.max().item() <= 1.0, (
        f"Certainty max {output.certainty.max().item()} > 1"
    )


# ---------------------------------------------------------------------------
# Property 2: Forward computation matches Eq. 5–6
# ---------------------------------------------------------------------------


# Feature: certainty-controller, Property 2: Forward computation matches Eq. 5–6
# Validates: Requirements 1.1, 2.1
@given(data=certainty_controller_inputs())
@settings(max_examples=200)
def test_forward_computation_matches_equations(data):
    """**Validates: Requirements 1.1, 2.1**

    For any input tensor of shape (batch, seq_len, d_model), the
    CertaintyController output SHALL satisfy:
      - features equals projection(layer_norm(input))  (Eq. 5)
      - certainty equals sigmoid(certainty_head(features)).squeeze(-1)  (Eq. 6)
    where layer_norm, projection, and certainty_head are the module's internal
    sub-layers applied independently.
    """
    module, input_tensor, batch_size, seq_len, d_u = data

    with torch.no_grad():
        output = module(input_tensor)

        # Manually replicate Eq. 5: u_i = W_u · LN(e^{ng}_i)
        expected_normalized = module.layer_norm(input_tensor)
        expected_features = module.projection(expected_normalized)

        # Manually replicate Eq. 6: c_i = σ(w_c^T u_i + b_c)
        expected_certainty = torch.sigmoid(
            module.certainty_head(expected_features).squeeze(-1)
        )

    # Features must match Eq. 5
    assert torch.allclose(output.features, expected_features, atol=1e-6, rtol=1e-5), (
        f"Features mismatch: max abs diff = "
        f"{(output.features - expected_features).abs().max().item():.2e}"
    )

    # Certainty must match Eq. 6
    assert torch.allclose(output.certainty, expected_certainty, atol=1e-6, rtol=1e-5), (
        f"Certainty mismatch: max abs diff = "
        f"{(output.certainty - expected_certainty).abs().max().item():.2e}"
    )


# ---------------------------------------------------------------------------
# Property 3: All parameters receive gradients
# ---------------------------------------------------------------------------


# Feature: certainty-controller, Property 3: All parameters receive gradients
# Validates: Requirements 4.2
@given(data=certainty_controller_inputs())
@settings(max_examples=200, deadline=None)
def test_all_parameters_receive_gradients(data):
    """**Validates: Requirements 4.2**

    For any input tensor of shape (batch, seq_len, d_model) with seq_len >= 1,
    computing the sum of the certainty output and calling .backward() SHALL
    produce non-None gradients on every parameter returned by module.parameters().
    """
    module, input_tensor, batch_size, seq_len, d_u = data

    # Strategy sets module.eval(); switch to train mode for gradient computation
    module.train()
    module.zero_grad()

    output = module(input_tensor)
    loss = output.certainty.sum()
    loss.backward()

    for name, param in module.named_parameters():
        assert param.grad is not None, (
            f"Parameter '{name}' has None gradient after backward pass"
        )


# ---------------------------------------------------------------------------
# Unit Tests: Module structure and initialization (Task 2.5)
# ---------------------------------------------------------------------------

# Fixed dimensions matching the design doc example
_D_MODEL = 256
_D_U = 32


class TestModuleStructure:
    """Unit tests for CertaintyController module structure and initialization.

    Validates: Requirements 1.3, 2.3, 4.1, 5.1, 5.2, 5.3, 6.1, 6.2, 6.3
    """

    @pytest.fixture()
    def module(self):
        """Create a CertaintyController with fixed d_model=256, d_u=32."""
        return CertaintyController(d_model=_D_MODEL, d_u=_D_U)

    # -- Requirement 4.1: nn.Module subclass --

    def test_is_nn_module(self, module):
        assert isinstance(module, torch.nn.Module)

    # -- Requirement 1.3: projection has no bias --

    def test_projection_has_no_bias(self, module):
        assert module.projection.bias is None

    # -- Requirement 2.3: certainty head has bias --

    def test_certainty_head_has_bias(self, module):
        assert module.certainty_head.bias is not None

    # -- Requirement 1.3: projection weight shape --

    def test_projection_weight_shape(self, module):
        assert module.projection.weight.shape == (_D_U, _D_MODEL)

    # -- Requirement 2.3: certainty head weight and bias shapes --

    def test_certainty_head_weight_shape(self, module):
        assert module.certainty_head.weight.shape == (1, _D_U)

    def test_certainty_head_bias_shape(self, module):
        assert module.certainty_head.bias.shape == (1,)

    # -- Requirement 5.2: certainty head bias initialized to zero --

    def test_certainty_head_bias_initialized_to_zero(self, module):
        assert torch.all(module.certainty_head.bias == 0.0)

    # -- Requirement 5.3: LayerNorm default initialization --

    def test_layer_norm_weight_initialized_to_ones(self, module):
        assert torch.allclose(module.layer_norm.weight, torch.ones(_D_MODEL))

    def test_layer_norm_bias_initialized_to_zeros(self, module):
        assert torch.allclose(module.layer_norm.bias, torch.zeros(_D_MODEL))

    # -- Requirement 6.1: CUDA device placement --

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_cuda_device_placement(self):
        module = CertaintyController(d_model=_D_MODEL, d_u=_D_U).cuda()
        x = torch.randn(2, 4, _D_MODEL, device="cuda")
        output = module(x)
        assert output.features.device.type == "cuda"
        assert output.certainty.device.type == "cuda"

    # -- Requirement 6.2: sequence length 1 edge case --

    def test_sequence_length_one(self, module):
        x = torch.randn(1, 1, _D_MODEL)
        output = module(x)
        assert output.features.shape == (1, 1, _D_U)
        assert output.certainty.shape == (1, 1)
        assert 0.0 <= output.certainty.item() <= 1.0

    # -- Requirement 6.3: extreme input values produce finite outputs in [0, 1] --

    def test_extreme_input_values(self, module):
        x = torch.full((1, 4, _D_MODEL), 1e6)
        x[:, 1, :] = -1e6
        x[:, 2, :] = 0.0
        x[:, 3, :].uniform_(-1e6, 1e6)

        with torch.no_grad():
            output = module(x)

        assert torch.isfinite(output.features).all(), "Features contain non-finite values"
        assert torch.isfinite(output.certainty).all(), "Certainty contains non-finite values"
        assert output.certainty.min().item() >= 0.0
        assert output.certainty.max().item() <= 1.0
