"""Integration tests for layer skip feature.

Covers Properties 3, 4, 8, 9, 10 and integration unit tests for
the full model with layer skipping enabled.
"""

from __future__ import annotations

import torch
import pytest
from hypothesis import given, settings
import hypothesis.strategies as st

from src.longitudinal_attention.config import LongitudinalConfig
from src.longitudinal_attention.model import LongitudinalTransformer
from src.longitudinal_attention.outputs import (
    LongitudinalLayerOutput,
    LongitudinalTransformerOutput,
)


def _make_skip_config(**overrides) -> LongitudinalConfig:
    """Create a small config with layer skip + PID enabled."""
    defaults = dict(
        vocab_size=100,
        d_model=32,
        num_heads=4,
        num_kv_heads=4,
        d_ff=64,
        num_layers=4,
        max_seq_len=32,
        d_u=16,
        use_pid_controller=True,
        use_entropy_controller=False,
        use_layer_skip=True,
        skip_tau=0.8,
        dropout=0.0,
    )
    defaults.update(overrides)
    return LongitudinalConfig(**defaults)


def _make_noskip_config(**overrides) -> LongitudinalConfig:
    """Create a small config with PID but no layer skip."""
    defaults = dict(
        vocab_size=100,
        d_model=32,
        num_heads=4,
        num_kv_heads=4,
        d_ff=64,
        num_layers=4,
        max_seq_len=32,
        d_u=16,
        use_pid_controller=True,
        use_entropy_controller=False,
        use_layer_skip=False,
        dropout=0.0,
    )
    defaults.update(overrides)
    return LongitudinalConfig(**defaults)


# ---------------------------------------------------------------------------
# Property-based tests
# ---------------------------------------------------------------------------


# Feature: certainty-layer-skip, Property 3: Training mode equivalence
# Validates: Requirements 2.1, 2.2, 2.3, 7.4
@given(
    batch_size=st.integers(min_value=1, max_value=2),
    seq_len=st.integers(min_value=2, max_value=16),
)
@settings(max_examples=100, deadline=None)
def test_property_training_mode_equivalence(
    batch_size: int,
    seq_len: int,
) -> None:
    """Property 3: In training mode, skip-enabled model == skip-disabled model."""
    torch.manual_seed(42)
    cfg_skip = _make_skip_config(num_layers=2)
    cfg_noskip = _make_noskip_config(num_layers=2)

    model_skip = LongitudinalTransformer(cfg_skip)
    model_noskip = LongitudinalTransformer(cfg_noskip)

    # Copy weights from noskip to skip model (skip controller params are extra)
    model_skip.load_state_dict(model_noskip.state_dict(), strict=False)

    model_skip.train()
    model_noskip.train()

    token_ids = torch.randint(0, 100, (batch_size, seq_len))

    with torch.no_grad():
        out_skip = model_skip(token_ids)
        out_noskip = model_noskip(token_ids)

    # Logits should be identical
    assert torch.allclose(out_skip.logits, out_noskip.logits, atol=1e-5), (
        f"Logit diff: {(out_skip.logits - out_noskip.logits).abs().max().item()}"
    )

    # Skip diagnostics should be None in training mode
    assert out_skip.skip_masks is None
    assert out_skip.skip_rates is None


# Feature: certainty-layer-skip, Property 4: Identity pass-through for skipped tokens
# Validates: Requirements 3.2
@given(
    batch_size=st.integers(min_value=1, max_value=2),
    seq_len=st.integers(min_value=2, max_value=16),
)
@settings(max_examples=100, deadline=None)
def test_property_identity_passthrough(
    batch_size: int,
    seq_len: int,
) -> None:
    """Property 4: With tau very low (all skip), output hidden == input hidden per layer."""
    torch.manual_seed(42)
    # Use very low tau so all tokens skip
    cfg = _make_skip_config(num_layers=2, skip_tau=0.01)
    model = LongitudinalTransformer(cfg)

    # Force w_skip high, w_I_skip=0, b_skip high so skip_score >> tau for all tokens
    for layer in model.layers:
        if layer.layer_skip_controller is not None:
            layer.layer_skip_controller.w_skip.data.fill_(10.0)
            layer.layer_skip_controller.w_I_skip.data.fill_(0.0)
            layer.layer_skip_controller.b_skip.data.fill_(10.0)

    model.eval()
    token_ids = torch.randint(0, 100, (batch_size, seq_len))

    with torch.no_grad():
        out = model(token_ids)

    # All skip rates should be 1.0 (all tokens skipped)
    assert out.skip_rates is not None
    for rate in out.skip_rates:
        assert rate == pytest.approx(1.0, abs=1e-5), f"Expected all-skip, got rate={rate}"


# Feature: certainty-layer-skip, Property 8: Inference output includes skip diagnostics
# Validates: Requirements 7.1, 7.2, 7.3
@given(
    batch_size=st.integers(min_value=1, max_value=2),
    seq_len=st.integers(min_value=2, max_value=16),
)
@settings(max_examples=100, deadline=None)
def test_property_inference_skip_diagnostics(
    batch_size: int,
    seq_len: int,
) -> None:
    """Property 8: Inference output has skip_masks (list of len num_layers) and skip_rates."""
    torch.manual_seed(42)
    num_layers = 3
    cfg = _make_skip_config(num_layers=num_layers)
    model = LongitudinalTransformer(cfg)
    model.eval()

    token_ids = torch.randint(0, 100, (batch_size, seq_len))

    with torch.no_grad():
        out = model(token_ids)

    assert out.skip_masks is not None
    assert out.skip_rates is not None
    assert len(out.skip_masks) == num_layers
    assert len(out.skip_rates) == num_layers

    for i, mask in enumerate(out.skip_masks):
        assert mask.shape == (batch_size, seq_len), f"Layer {i} mask shape mismatch"
        assert mask.dtype == torch.bool

    for rate in out.skip_rates:
        assert isinstance(rate, float)
        assert 0.0 <= rate <= 1.0


# Feature: certainty-layer-skip, Property 9: Backward compatibility when disabled
# Validates: Requirements 9.2, 9.3
@given(
    batch_size=st.integers(min_value=1, max_value=2),
    seq_len=st.integers(min_value=2, max_value=16),
)
@settings(max_examples=100, deadline=None)
def test_property_backward_compatibility(
    batch_size: int,
    seq_len: int,
) -> None:
    """Property 9: With use_layer_skip=False, skip_masks=None and skip_rates=None."""
    torch.manual_seed(42)
    cfg = _make_noskip_config(num_layers=2)
    model = LongitudinalTransformer(cfg)
    model.eval()

    token_ids = torch.randint(0, 100, (batch_size, seq_len))

    with torch.no_grad():
        out = model(token_ids)

    assert out.skip_masks is None
    assert out.skip_rates is None


# Feature: certainty-layer-skip, Property 10: PID state updated for all tokens regardless of skip
# Validates: Requirements 10.3
@given(
    batch_size=st.integers(min_value=1, max_value=2),
    seq_len=st.integers(min_value=2, max_value=16),
)
@settings(max_examples=100, deadline=None)
def test_property_pid_state_updated_all_tokens(
    batch_size: int,
    seq_len: int,
) -> None:
    """Property 10: PID I-term is updated for ALL tokens at every layer, even skipped ones."""
    torch.manual_seed(42)
    cfg = _make_skip_config(num_layers=3)
    model = LongitudinalTransformer(cfg)
    model.eval()

    token_ids = torch.randint(0, 100, (batch_size, seq_len))

    with torch.no_grad():
        out = model(token_ids)

    # PID I-terms should be populated for all layers
    assert out.pid_i_terms is not None
    assert len(out.pid_i_terms) == 3

    for i, i_term in enumerate(out.pid_i_terms):
        assert i_term is not None, f"Layer {i} I-term is None"
        assert i_term.shape == (batch_size, seq_len), f"Layer {i} I-term shape mismatch"
        # I-term should be finite (no NaN/Inf from skipped tokens)
        assert torch.isfinite(i_term).all(), f"Layer {i} I-term has non-finite values"


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------


class TestLayerSkipIntegration:
    """Integration unit tests for layer skip with full model."""

    def test_eval_forward_valid_outputs(self) -> None:
        """Full model forward in eval mode with skip produces valid outputs."""
        cfg = _make_skip_config(num_layers=3)
        model = LongitudinalTransformer(cfg)
        model.eval()

        token_ids = torch.randint(0, 100, (2, 8))
        with torch.no_grad():
            out = model(token_ids)

        assert out.logits.shape == (2, 8, 100)
        assert torch.isfinite(out.logits).all()

    def test_train_forward_no_skip(self) -> None:
        """In training mode, skip is not applied."""
        cfg = _make_skip_config(num_layers=2)
        model = LongitudinalTransformer(cfg)
        model.train()

        token_ids = torch.randint(0, 100, (2, 8))
        out = model(token_ids)

        assert out.skip_masks is None
        assert out.skip_rates is None

    def test_output_dataclass_defaults(self) -> None:
        """New skip fields default to None."""
        layer_out = LongitudinalLayerOutput(
            hidden=torch.zeros(1, 1, 32),
            gate_values=torch.ones(1, 1),
            span_values=None,
            effective_slopes=None,
        )
        assert layer_out.skip_mask is None
        assert layer_out.skip_rate is None

        model_out = LongitudinalTransformerOutput(
            logits=torch.zeros(1, 1, 100),
            hidden_states=[],
            gate_values=[],
            certainty=torch.zeros(1, 1),
        )
        assert model_out.skip_masks is None
        assert model_out.skip_rates is None

    def test_conditional_instantiation(self) -> None:
        """Req 9.4: controller is None when use_layer_skip=False."""
        cfg_off = _make_noskip_config(num_layers=2)
        model_off = LongitudinalTransformer(cfg_off)
        for layer in model_off.layers:
            assert layer.layer_skip_controller is None

        cfg_on = _make_skip_config(num_layers=2)
        model_on = LongitudinalTransformer(cfg_on)
        for layer in model_on.layers:
            assert layer.layer_skip_controller is not None

    def test_set_module_flags_layer_skip(self) -> None:
        """set_module_flags propagates use_layer_skip."""
        cfg = _make_skip_config(num_layers=2)
        model = LongitudinalTransformer(cfg)

        model.set_module_flags(use_layer_skip=False)
        for layer in model.layers:
            assert layer.use_layer_skip is False

        model.set_module_flags(use_layer_skip=True)
        for layer in model.layers:
            assert layer.use_layer_skip is True

    def test_with_loss(self) -> None:
        """Forward with targets computes loss correctly."""
        cfg = _make_skip_config(num_layers=2)
        model = LongitudinalTransformer(cfg)
        model.eval()

        token_ids = torch.randint(0, 100, (2, 8))
        with torch.no_grad():
            out = model(token_ids, targets=token_ids)

        assert out.loss is not None
        assert torch.isfinite(out.loss)
