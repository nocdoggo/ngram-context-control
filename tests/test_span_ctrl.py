"""Tests for the SpanCtrl module (Module 4).

Covers property-based tests and unit tests for SpanCtrlOutput / SpanCtrl.
"""

import torch
import torch.nn.functional as F
import pytest
from hypothesis import given, settings
import hypothesis.strategies as st

# Package-level import to verify the package is importable.
import src.span_ctrl
from src.span_ctrl.span_ctrl import SpanCtrl, SpanCtrlOutput


# ---------------------------------------------------------------------------
# Hypothesis composite strategy for generating SpanCtrl inputs
# ---------------------------------------------------------------------------

@st.composite
def span_ctrl_inputs(draw):
    """Generate a random SpanCtrl module (eval mode) and matching certainty tensor."""
    num_heads = draw(st.sampled_from([1, 2, 4, 8]))
    s_min = draw(st.floats(1.0, 128.0, allow_nan=False, allow_infinity=False))
    s_max_init = draw(st.floats(256.0, 4096.0, allow_nan=False, allow_infinity=False))
    tau = draw(st.floats(0.1, 10.0, allow_nan=False, allow_infinity=False))
    batch_size = draw(st.integers(1, 4))
    seq_len = draw(st.integers(1, 64))

    module = SpanCtrl(
        num_heads=num_heads,
        s_min=s_min,
        s_max_init=s_max_init,
        tau=tau,
    ).eval()

    certainty = torch.rand(batch_size, seq_len)

    return module, certainty, batch_size, seq_len, num_heads, s_min, s_max_init, tau


# ---------------------------------------------------------------------------
# Property 1: Output shape and type consistency
# ---------------------------------------------------------------------------

# Feature: span-ctrl, Property 1: Output shape and type consistency
# Validates: Requirements 2.4, 4.2, 5.1
@given(data=span_ctrl_inputs())
@settings(max_examples=200)
def test_output_shape_and_type_consistency(data):
    """**Validates: Requirements 2.4, 4.2, 5.1**

    For any valid num_heads, batch_size, seq_len, s_min, s_max_init (with
    s_max_init > s_min), the SpanCtrl forward pass SHALL return a
    SpanCtrlOutput where spans has shape (batch, seq_len, num_heads) and mask
    has shape (batch, num_heads, seq_len, seq_len).
    """
    module, certainty, batch_size, seq_len, num_heads, s_min, s_max_init, tau = data

    with torch.no_grad():
        output = module(certainty)

    # Return type check
    assert isinstance(output, SpanCtrlOutput), (
        f"Expected SpanCtrlOutput, got {type(output)}"
    )

    # Spans shape: (batch, seq_len, num_heads)
    assert output.spans.shape == (batch_size, seq_len, num_heads), (
        f"spans shape {output.spans.shape} != expected ({batch_size}, {seq_len}, {num_heads})"
    )

    # Mask shape: (batch, num_heads, seq_len, seq_len)
    assert output.mask.shape == (batch_size, num_heads, seq_len, seq_len), (
        f"mask shape {output.mask.shape} != expected ({batch_size}, {num_heads}, {seq_len}, {seq_len})"
    )


# ---------------------------------------------------------------------------
# Property 2: Mask formula correctness
# ---------------------------------------------------------------------------

# Feature: span-ctrl, Property 2: Mask formula correctness
# Validates: Requirements 2.2, 2.3
@given(data=span_ctrl_inputs())
@settings(max_examples=200)
def test_mask_formula_correctness(data):
    """**Validates: Requirements 2.2, 2.3**

    For any certainty tensor of shape (batch, seq_len) with values in [0, 1],
    the SpanCtrl mask output SHALL satisfy:
    - For positions where j <= i: mask[b, k, i, j] = -softplus((d_{i,j} - s_{i,k}) / tau)
    - For positions where j > i: mask[b, k, i, j] = 0
    computed independently from the module's internal state.
    """
    module, certainty, batch_size, seq_len, num_heads, s_min, s_max_init, tau = data

    with torch.no_grad():
        output = module(certainty)

    # --- Manual computation independent of module internals ---

    # 1. Recompute spans via Eq. 7
    c = certainty.unsqueeze(-1)  # (batch, seq_len, 1)
    s_max = module.s_max.detach()  # (num_heads,)
    manual_spans = s_min + (1.0 - c) * (s_max - s_min)  # (batch, seq_len, num_heads)

    # 2. Build distance matrix: d[i, j] = i - j
    positions = torch.arange(seq_len)
    dist = (positions.unsqueeze(1) - positions.unsqueeze(0)).float()  # (seq_len, seq_len)

    # 3. Rearrange spans: (batch, seq_len, num_heads) -> (batch, num_heads, seq_len, 1)
    s = manual_spans.permute(0, 2, 1).unsqueeze(-1)

    # 4. Compute expected mask = -softplus((dist - s) / tau)
    expected_mask = -F.softplus((dist - s) / tau)

    # 5. Apply causal zeroing: zero out where j > i (dist < 0)
    expected_mask = expected_mask * (dist >= 0).float()

    # 6. Compare with module output mask
    assert torch.allclose(output.mask, expected_mask, atol=1e-5, rtol=1e-5), (
        f"Mask mismatch: max abs diff = {(output.mask - expected_mask).abs().max().item()}"
    )


# ---------------------------------------------------------------------------
# Property 3: Span formula correctness
# ---------------------------------------------------------------------------

# Feature: span-ctrl, Property 3: Span formula correctness
# Validates: Requirements 1.1
@given(data=span_ctrl_inputs())
@settings(max_examples=200)
def test_span_formula_correctness(data):
    """**Validates: Requirements 1.1**

    For any certainty tensor of shape (batch, seq_len) with values in [0, 1],
    the SpanCtrl spans output SHALL satisfy
    spans[b, i, k] = s_min + (1 - certainty[b, i]) * (s_max[k] - s_min)
    for all batch indices b, positions i, and heads k, computed independently
    using the module's s_min and s_max parameters.
    """
    module, certainty, batch_size, seq_len, num_heads, s_min, s_max_init, tau = data

    with torch.no_grad():
        output = module(certainty)

    # --- Manual computation independent of module internals ---
    c = certainty.unsqueeze(-1)  # (batch, seq_len, 1)
    s_max = module.s_max.detach()  # (num_heads,)
    expected_spans = s_min + (1.0 - c) * (s_max - s_min)  # (batch, seq_len, num_heads)

    assert torch.allclose(output.spans, expected_spans, atol=1e-5, rtol=1e-5), (
        f"Span mismatch: max abs diff = {(output.spans - expected_spans).abs().max().item()}"
    )


# ---------------------------------------------------------------------------
# Hypothesis composite strategy for quantization tests
# ---------------------------------------------------------------------------

@st.composite
def quantized_span_ctrl_inputs(draw):
    """Generate a quantized SpanCtrl module and a matching non-quantized one."""
    num_heads = draw(st.sampled_from([1, 2, 4, 8]))
    s_min = draw(st.floats(1.0, 128.0, allow_nan=False, allow_infinity=False))
    s_max_init = draw(st.floats(256.0, 4096.0, allow_nan=False, allow_infinity=False))
    tau = draw(st.floats(0.1, 10.0, allow_nan=False, allow_infinity=False))
    batch_size = draw(st.integers(1, 4))
    seq_len = draw(st.integers(1, 64))

    quantize_levels = [256, 1024, 4096, 16384, 65536, 262144]

    module_q = SpanCtrl(
        num_heads=num_heads,
        s_min=s_min,
        s_max_init=s_max_init,
        tau=tau,
        quantize=True,
        quantize_levels=quantize_levels,
    ).eval()

    module_cont = SpanCtrl(
        num_heads=num_heads,
        s_min=s_min,
        s_max_init=s_max_init,
        tau=tau,
        quantize=False,
    ).eval()

    # Ensure both modules share the same s_max values
    with torch.no_grad():
        module_cont.s_max.copy_(module_q.s_max)

    certainty = torch.rand(batch_size, seq_len)

    return module_q, module_cont, certainty, quantize_levels, tau


# ---------------------------------------------------------------------------
# Property 4: Quantization nearest-neighbor correctness
# ---------------------------------------------------------------------------

# Feature: span-ctrl, Property 4: Quantization nearest-neighbor correctness
# Validates: Requirements 3.1, 3.2
@given(data=quantized_span_ctrl_inputs())
@settings(max_examples=200)
def test_quantization_nearest_neighbor(data):
    """**Validates: Requirements 3.1, 3.2**

    For any continuous span value and any set of quantization levels, when
    quantization is enabled, the quantized span SHALL equal the level in the
    set that minimizes the absolute difference with the continuous span.
    Furthermore, the mask SHALL be computed using the quantized spans (not the
    continuous spans).
    """
    module_q, module_cont, certainty, quantize_levels, tau = data

    with torch.no_grad():
        out_q = module_q(certainty)
        out_cont = module_cont(certainty)

    levels_t = torch.tensor(quantize_levels, dtype=torch.float32)

    # --- Assertion 1: every quantized span value is a member of quantize_levels ---
    unique_vals = out_q.spans.unique()
    for v in unique_vals:
        assert v.item() in quantize_levels, (
            f"Quantized span value {v.item()} not in quantize_levels {quantize_levels}"
        )

    # --- Assertion 2: each quantized span is the nearest level to the continuous span ---
    continuous_spans = out_cont.spans  # (batch, seq_len, num_heads)
    diffs = (continuous_spans.unsqueeze(-1) - levels_t).abs()  # (..., L)
    expected_indices = diffs.argmin(dim=-1)
    expected_quantized = levels_t[expected_indices]

    assert torch.allclose(out_q.spans, expected_quantized, atol=1e-5), (
        f"Quantized spans don't match nearest-neighbor: "
        f"max diff = {(out_q.spans - expected_quantized).abs().max().item()}"
    )

    # --- Assertion 3: mask is built from quantized spans, not continuous spans ---
    # Recompute mask manually from quantized spans
    seq_len = certainty.shape[1]
    positions = torch.arange(seq_len)
    dist = (positions.unsqueeze(1) - positions.unsqueeze(0)).float()

    s = out_q.spans.permute(0, 2, 1).unsqueeze(-1)  # (batch, heads, seq_len, 1)
    expected_mask = -F.softplus((dist - s) / tau)
    expected_mask = expected_mask * (dist >= 0).float()

    assert torch.allclose(out_q.mask, expected_mask, atol=1e-5, rtol=1e-5), (
        f"Mask not built from quantized spans: "
        f"max diff = {(out_q.mask - expected_mask).abs().max().item()}"
    )


# ---------------------------------------------------------------------------
# Property 5: All parameters receive gradients
# ---------------------------------------------------------------------------

# Feature: span-ctrl, Property 5: All parameters receive gradients
# Validates: Requirements 4.3
@given(data=span_ctrl_inputs())
@settings(max_examples=200, deadline=None)
def test_all_parameters_receive_gradients(data):
    """**Validates: Requirements 4.3**

    For any SpanCtrl configuration with learnable_max_span=True and any
    certainty tensor with seq_len >= 1, computing the sum of the mask output
    and calling .backward() SHALL produce non-None gradients on every
    parameter returned by module.parameters().
    """
    module, certainty, batch_size, seq_len, num_heads, s_min, s_max_init, tau = data

    # Strategy creates module in eval mode; switch to train for gradient computation
    module.train()

    # Zero any existing gradients
    module.zero_grad()

    # Forward pass (no torch.no_grad — we need the graph)
    output = module(certainty)

    # Backward through sum of mask
    loss = output.mask.sum()
    loss.backward()

    # Assert every parameter has a non-None gradient
    for name, param in module.named_parameters():
        assert param.grad is not None, (
            f"Parameter '{name}' has None gradient after backward"
        )


# ---------------------------------------------------------------------------
# Hypothesis composite strategy for small-temperature numerical stability
# ---------------------------------------------------------------------------

@st.composite
def small_tau_inputs(draw):
    """Generate a SpanCtrl module with small tau and matching certainty tensor."""
    num_heads = draw(st.sampled_from([1, 2, 4, 8]))
    s_min = draw(st.floats(1.0, 128.0, allow_nan=False, allow_infinity=False))
    s_max_init = draw(st.floats(256.0, 4096.0, allow_nan=False, allow_infinity=False))
    tau = draw(st.floats(0.001, 0.1, allow_nan=False, allow_infinity=False))
    batch_size = draw(st.integers(1, 4))
    seq_len = draw(st.integers(1, 64))

    module = SpanCtrl(
        num_heads=num_heads,
        s_min=s_min,
        s_max_init=s_max_init,
        tau=tau,
    ).eval()

    certainty = torch.rand(batch_size, seq_len)

    return module, certainty, seq_len


# ---------------------------------------------------------------------------
# Property 6: Numerical stability with small temperature
# ---------------------------------------------------------------------------

# Feature: span-ctrl, Property 6: Numerical stability with small temperature
# Validates: Requirements 7.3, 7.4
@given(data=small_tau_inputs())
@settings(max_examples=200)
def test_numerical_stability_small_temperature(data):
    """**Validates: Requirements 7.3, 7.4**

    For any certainty tensor and tau values in [0.001, 0.1], the SpanCtrl mask
    output SHALL contain no NaN or Inf values in the causal region (positions
    where j <= i).
    """
    module, certainty, seq_len = data

    with torch.no_grad():
        output = module(certainty)

    mask = output.mask  # (batch, num_heads, seq_len, seq_len)

    # Build causal distance matrix to identify causal region (dist >= 0 means j <= i)
    positions = torch.arange(seq_len)
    dist = (positions.unsqueeze(1) - positions.unsqueeze(0)).float()  # (seq_len, seq_len)
    causal = dist >= 0  # True where j <= i

    # Extract causal region values from the mask
    causal_mask = mask[:, :, causal]  # (batch, num_heads, num_causal_positions)

    assert not torch.isnan(causal_mask).any(), (
        f"NaN found in causal region of mask with tau={module.tau}"
    )
    assert not torch.isinf(causal_mask).any(), (
        f"Inf found in causal region of mask with tau={module.tau}"
    )


# ---------------------------------------------------------------------------
# Unit tests: module structure, initialization, and edge cases (Task 2.8)
# ---------------------------------------------------------------------------

class TestModuleStructure:
    """Unit tests for SpanCtrl module structure, initialization, and edge cases."""

    NUM_HEADS = 4
    S_MIN = 32.0
    S_MAX_INIT = 2048.0
    TAU = 1.0

    def _make_module(self, **overrides):
        """Create a SpanCtrl module with default test parameters."""
        kwargs = dict(
            num_heads=self.NUM_HEADS,
            s_min=self.S_MIN,
            s_max_init=self.S_MAX_INIT,
            tau=self.TAU,
        )
        kwargs.update(overrides)
        return SpanCtrl(**kwargs)

    # -- Requirement 4.1: isinstance(module, nn.Module) --

    def test_is_nn_module(self):
        """SpanCtrl SHALL be a subclass of torch.nn.Module."""
        import torch.nn as nn

        module = self._make_module()
        assert isinstance(module, nn.Module)

    # -- Requirement 1.4: s_max is nn.Parameter when learnable_max_span=True --

    def test_s_max_is_parameter_when_learnable(self):
        """s_max SHALL be an nn.Parameter of shape (num_heads,) when learnable_max_span=True."""
        import torch.nn as nn

        module = self._make_module(learnable_max_span=True)
        assert isinstance(module.s_max, nn.Parameter)
        assert module.s_max.shape == (self.NUM_HEADS,)
        # Must appear in parameters()
        param_names = {n for n, _ in module.named_parameters()}
        assert "s_max" in param_names

    # -- Requirement 1.5: s_max is buffer when learnable_max_span=False --

    def test_s_max_is_buffer_when_not_learnable(self):
        """s_max SHALL be a buffer (not in parameters()) when learnable_max_span=False."""
        module = self._make_module(learnable_max_span=False)
        # Should NOT appear in parameters()
        param_names = {n for n, _ in module.named_parameters()}
        assert "s_max" not in param_names
        # Should appear in buffers
        buffer_names = {n for n, _ in module.named_buffers()}
        assert "s_max" in buffer_names
        assert module.s_max.shape == (self.NUM_HEADS,)

    # -- Requirement 6.1: s_max initialized to s_max_init for all heads --

    def test_s_max_initialized_to_s_max_init(self):
        """s_max SHALL be initialized to s_max_init for all heads."""
        module = self._make_module()
        expected = torch.full((self.NUM_HEADS,), self.S_MAX_INIT)
        assert torch.allclose(module.s_max.data, expected)

    # -- Requirement 4.4: tau mutability --

    def test_tau_mutability_changes_mask(self):
        """Setting module.tau to a new value SHALL change the mask output."""
        # Use small spans so the span boundary falls within the sequence length,
        # making the mask sensitive to tau changes near the boundary.
        module = self._make_module(s_min=2.0, s_max_init=8.0, tau=1.0)
        module.eval()
        certainty = torch.rand(2, 16)

        with torch.no_grad():
            mask_tau1 = module(certainty).mask.clone()

        module.tau = 0.5

        with torch.no_grad():
            mask_tau05 = module(certainty).mask.clone()

        assert not torch.allclose(mask_tau1, mask_tau05), (
            "Mask should change when tau is mutated"
        )

    # -- Requirement 3.4: custom quantize_levels accepted --

    def test_custom_quantize_levels_accepted(self):
        """SpanCtrl SHALL accept a configurable quantize_levels set."""
        custom_levels = [64, 512, 2048]
        module = self._make_module(quantize=True, quantize_levels=custom_levels)
        module.eval()
        certainty = torch.rand(1, 8)

        with torch.no_grad():
            output = module(certainty)

        # Every quantized span value must be in the custom levels
        unique_vals = output.spans.unique().tolist()
        for v in unique_vals:
            assert v in custom_levels, (
                f"Quantized span {v} not in custom levels {custom_levels}"
            )

    # -- Requirements 1.2, 1.3: certainty=0 → span ≈ s_max, certainty=1 → span ≈ s_min --

    def test_certainty_zero_gives_max_span(self):
        """When certainty is 0 (low certainty), spans SHALL ≈ s_max_init for all heads."""
        module = self._make_module()
        module.eval()
        certainty = torch.zeros(1, 4)

        with torch.no_grad():
            output = module(certainty)

        expected = torch.full((1, 4, self.NUM_HEADS), self.S_MAX_INIT)
        assert torch.allclose(output.spans, expected, atol=1e-5), (
            f"Spans with certainty=0 should be s_max_init={self.S_MAX_INIT}, "
            f"got {output.spans}"
        )

    def test_certainty_one_gives_min_span(self):
        """When certainty is 1 (high certainty), spans SHALL ≈ s_min for all heads."""
        module = self._make_module()
        module.eval()
        certainty = torch.ones(1, 4)

        with torch.no_grad():
            output = module(certainty)

        expected = torch.full((1, 4, self.NUM_HEADS), self.S_MIN)
        assert torch.allclose(output.spans, expected, atol=1e-5), (
            f"Spans with certainty=1 should be s_min={self.S_MIN}, "
            f"got {output.spans}"
        )

    # -- Requirement 6.2: certainty=0.5 → span = s_min + 0.5 * (s_max_init - s_min) --

    def test_certainty_half_gives_midpoint_span(self):
        """When certainty is 0.5, spans SHALL = s_min + 0.5 * (s_max_init - s_min)."""
        module = self._make_module()
        module.eval()
        certainty = torch.full((1, 4), 0.5)

        with torch.no_grad():
            output = module(certainty)

        expected_val = self.S_MIN + 0.5 * (self.S_MAX_INIT - self.S_MIN)
        expected = torch.full((1, 4, self.NUM_HEADS), expected_val)
        assert torch.allclose(output.spans, expected, atol=1e-5), (
            f"Spans with certainty=0.5 should be {expected_val}, "
            f"got {output.spans}"
        )

    # -- Requirement 7.1: CUDA device placement --

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_cuda_device_placement(self):
        """When inputs are on CUDA, outputs SHALL be on the same CUDA device."""
        module = self._make_module().cuda()
        module.eval()
        certainty = torch.rand(1, 8, device="cuda")

        with torch.no_grad():
            output = module(certainty)

        assert output.spans.is_cuda, "spans should be on CUDA"
        assert output.mask.is_cuda, "mask should be on CUDA"
        assert output.spans.device == certainty.device
        assert output.mask.device == certainty.device

    # -- Requirement 7.2: sequence length 1 edge case --

    def test_sequence_length_one(self):
        """SpanCtrl SHALL produce valid outputs for sequence length 1."""
        module = self._make_module()
        module.eval()
        certainty = torch.rand(1, 1)

        with torch.no_grad():
            output = module(certainty)

        assert output.spans.shape == (1, 1, self.NUM_HEADS)
        assert output.mask.shape == (1, self.NUM_HEADS, 1, 1)
        # No NaN or Inf
        assert not torch.isnan(output.spans).any()
        assert not torch.isnan(output.mask).any()
        assert not torch.isinf(output.spans).any()
        assert not torch.isinf(output.mask).any()
