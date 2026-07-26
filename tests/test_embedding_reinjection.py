"""Tests for the Certainty-Conditioned Embedding Re-injection (CCEI) module.

Covers property-based tests and unit tests for EmbeddingReinjection,
ReinjectionOutput, and CCEI integration into the Longitudinal Attention pipeline.
"""

import torch
import torch.nn as nn
import pytest
from hypothesis import given, settings, assume
import hypothesis.strategies as st

from src.embedding_reinjection.reinjection import EmbeddingReinjection, ReinjectionOutput
from src.longitudinal_attention.config import LongitudinalConfig
from src.longitudinal_attention.outputs import LongitudinalLayerOutput, LongitudinalTransformerOutput
from src.longitudinal_attention.layer import LongitudinalAttentionLayer
from src.longitudinal_attention.model import LongitudinalTransformer


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_config(**overrides) -> LongitudinalConfig:
    """Create a small LongitudinalConfig suitable for fast CPU tests."""
    defaults = dict(
        num_layers=2, d_model=64, num_heads=2, vocab_size=100,
        max_seq_len=64, dropout=0.0, d_u=16,
        n_gram_order=2, num_buckets=500, num_sub_tables=2, sub_table_dim=16,
    )
    defaults.update(overrides)
    return LongitudinalConfig(**defaults)


# ---------------------------------------------------------------------------
# Property Tests: CCEI Module (Tasks 2.2 - 2.9)
# ---------------------------------------------------------------------------


# Feature: certainty-conditioned-embedding-reinjection, Property 1: Output shapes, types, and value ranges
# Validates: Requirements 1.3, 2.2
@given(
    batch_size=st.integers(min_value=1, max_value=4),
    seq_len=st.integers(min_value=1, max_value=16),
    d_model=st.sampled_from([16, 32, 64]),
    layer_idx=st.integers(min_value=0, max_value=12),
    alpha_max=st.floats(min_value=0.0, max_value=2.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=200, deadline=None)
def test_property_output_shapes_types_ranges(
    batch_size: int, seq_len: int, d_model: int, layer_idx: int, alpha_max: float,
) -> None:
    """Property 1: Output shapes, types, and value ranges."""
    module = EmbeddingReinjection(alpha_max=alpha_max)
    hidden = torch.randn(batch_size, seq_len, d_model)
    embedding = torch.randn(batch_size, seq_len, d_model)
    certainty = torch.rand(batch_size, seq_len)

    with torch.no_grad():
        out = module(hidden, embedding, certainty, layer_idx)

    assert isinstance(out, ReinjectionOutput)
    assert out.hidden.shape == (batch_size, seq_len, d_model)
    assert out.hidden.dtype == hidden.dtype
    assert out.injection_rate.shape == (batch_size, seq_len)
    # Rate should be in [0, alpha_max / max(l, 1)]
    max_rate = alpha_max / max(layer_idx, 1)
    assert (out.injection_rate >= -1e-7).all(), f"Negative rate: {out.injection_rate.min()}"
    assert (out.injection_rate <= max_rate + 1e-7).all(), f"Rate exceeds max: {out.injection_rate.max()} > {max_rate}"


# Feature: certainty-conditioned-embedding-reinjection, Property 2: Injection rate formula correctness
# Validates: Requirements 1.1, 3.3, 5.3
@given(
    batch_size=st.integers(min_value=1, max_value=4),
    seq_len=st.integers(min_value=1, max_value=16),
    d_model=st.sampled_from([16, 32, 64]),
    layer_idx=st.integers(min_value=1, max_value=12),
)
@settings(max_examples=200, deadline=None)
def test_property_injection_rate_formula(
    batch_size: int, seq_len: int, d_model: int, layer_idx: int,
) -> None:
    """Property 2: Injection rate formula correctness."""
    module = EmbeddingReinjection(alpha_max=0.5)
    # Randomize parameters
    with torch.no_grad():
        module.w_alpha.fill_(0.3)
        module.b_alpha.fill_(-0.1)

    hidden = torch.randn(batch_size, seq_len, d_model)
    embedding = torch.randn(batch_size, seq_len, d_model)
    certainty = torch.rand(batch_size, seq_len)

    with torch.no_grad():
        out = module(hidden, embedding, certainty, layer_idx)

    # Compute expected rate independently
    expected_rate = torch.sigmoid(0.3 * certainty + (-0.1)) * (0.5 / layer_idx)
    assert torch.allclose(out.injection_rate, expected_rate, atol=1e-6), (
        f"Max diff: {(out.injection_rate - expected_rate).abs().max().item()}"
    )


# Feature: certainty-conditioned-embedding-reinjection, Property 3: Re-injection formula correctness
# Validates: Requirements 2.1, 5.2
@given(
    batch_size=st.integers(min_value=1, max_value=4),
    seq_len=st.integers(min_value=1, max_value=16),
    d_model=st.sampled_from([16, 32, 64]),
    layer_idx=st.integers(min_value=1, max_value=12),
)
@settings(max_examples=200, deadline=None)
def test_property_reinjection_formula(
    batch_size: int, seq_len: int, d_model: int, layer_idx: int,
) -> None:
    """Property 3: Re-injection formula correctness."""
    module = EmbeddingReinjection(alpha_max=0.5)
    hidden = torch.randn(batch_size, seq_len, d_model)
    embedding = torch.randn(batch_size, seq_len, d_model)
    certainty = torch.rand(batch_size, seq_len)

    with torch.no_grad():
        out = module(hidden, embedding, certainty, layer_idx)

    # Compute expected: h' = h + rate.unsqueeze(-1) * embedding
    expected_hidden = hidden + out.injection_rate.unsqueeze(-1) * embedding
    assert torch.allclose(out.hidden, expected_hidden, atol=1e-5), (
        f"Max diff: {(out.hidden - expected_hidden).abs().max().item()}"
    )


# Feature: certainty-conditioned-embedding-reinjection, Property 4: No in-place modification of inputs
# Validates: Requirements 2.3
@given(
    batch_size=st.integers(min_value=1, max_value=4),
    seq_len=st.integers(min_value=1, max_value=16),
    d_model=st.sampled_from([16, 32, 64]),
    layer_idx=st.integers(min_value=0, max_value=6),
)
@settings(max_examples=200, deadline=None)
def test_property_no_inplace_modification(
    batch_size: int, seq_len: int, d_model: int, layer_idx: int,
) -> None:
    """Property 4: No in-place modification of inputs."""
    module = EmbeddingReinjection(alpha_max=0.5)
    hidden = torch.randn(batch_size, seq_len, d_model)
    embedding = torch.randn(batch_size, seq_len, d_model)
    certainty = torch.rand(batch_size, seq_len)

    hidden_clone = hidden.clone()
    embedding_clone = embedding.clone()
    certainty_clone = certainty.clone()

    with torch.no_grad():
        _ = module(hidden, embedding, certainty, layer_idx)

    assert torch.equal(hidden, hidden_clone), "hidden was modified in-place"
    assert torch.equal(embedding, embedding_clone), "embedding was modified in-place"
    assert torch.equal(certainty, certainty_clone), "certainty was modified in-place"


# Feature: certainty-conditioned-embedding-reinjection, Property 5: Layer-0 skip behavior
# Validates: Requirements 3.1, 3.2
@given(
    batch_size=st.integers(min_value=1, max_value=4),
    seq_len=st.integers(min_value=1, max_value=16),
    d_model=st.sampled_from([16, 32, 64]),
)
@settings(max_examples=200, deadline=None)
def test_property_layer0_skip(
    batch_size: int, seq_len: int, d_model: int,
) -> None:
    """Property 5: Layer-0 skip behavior."""
    module = EmbeddingReinjection(alpha_max=0.5)
    hidden = torch.randn(batch_size, seq_len, d_model)
    embedding = torch.randn(batch_size, seq_len, d_model)
    certainty = torch.rand(batch_size, seq_len)

    with torch.no_grad():
        out = module(hidden, embedding, certainty, layer_idx=0)

    assert torch.equal(out.hidden, hidden), "Layer 0 should return hidden unchanged"
    assert torch.equal(out.injection_rate, torch.zeros_like(certainty)), "Layer 0 should have zero injection rate"


# Feature: certainty-conditioned-embedding-reinjection, Property 6: Neutral initialization produces uniform depth-dependent rate
# Validates: Requirements 4.3
@given(
    batch_size=st.integers(min_value=1, max_value=4),
    seq_len=st.integers(min_value=1, max_value=16),
    d_model=st.sampled_from([16, 32, 64]),
    layer_idx=st.integers(min_value=1, max_value=12),
    alpha_max=st.floats(min_value=0.01, max_value=2.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=200, deadline=None)
def test_property_neutral_init_uniform_rate(
    batch_size: int, seq_len: int, d_model: int, layer_idx: int, alpha_max: float,
) -> None:
    """Property 6: Neutral initialization produces uniform depth-dependent rate."""
    module = EmbeddingReinjection(alpha_max=alpha_max)
    # Default init: w_alpha=0, b_alpha=0
    hidden = torch.randn(batch_size, seq_len, d_model)
    embedding = torch.randn(batch_size, seq_len, d_model)
    certainty = torch.rand(batch_size, seq_len)  # any certainty values

    with torch.no_grad():
        out = module(hidden, embedding, certainty, layer_idx)

    expected_rate = 0.5 * alpha_max / layer_idx
    assert torch.allclose(out.injection_rate, torch.full_like(out.injection_rate, expected_rate), atol=1e-6), (
        f"Expected uniform rate {expected_rate}, got range [{out.injection_rate.min()}, {out.injection_rate.max()}]"
    )


# Feature: certainty-conditioned-embedding-reinjection, Property 7: All parameters receive gradients
# Validates: Requirements 1.2
@given(
    batch_size=st.integers(min_value=1, max_value=4),
    seq_len=st.integers(min_value=1, max_value=16),
    d_model=st.sampled_from([16, 32, 64]),
    layer_idx=st.integers(min_value=1, max_value=6),
)
@settings(max_examples=200, deadline=None)
def test_property_all_params_receive_gradients(
    batch_size: int, seq_len: int, d_model: int, layer_idx: int,
) -> None:
    """Property 7: All parameters receive gradients."""
    module = EmbeddingReinjection(alpha_max=0.5)
    hidden = torch.randn(batch_size, seq_len, d_model, requires_grad=True)
    embedding = torch.randn(batch_size, seq_len, d_model, requires_grad=True)
    certainty = torch.rand(batch_size, seq_len)

    out = module(hidden, embedding, certainty, layer_idx)
    out.hidden.sum().backward()

    assert module.w_alpha.grad is not None, "w_alpha has no gradient"
    assert module.b_alpha.grad is not None, "b_alpha has no gradient"


# Feature: certainty-conditioned-embedding-reinjection, Property 8: alpha_max=0 disables re-injection
# Validates: Requirements 9.3
@given(
    batch_size=st.integers(min_value=1, max_value=4),
    seq_len=st.integers(min_value=1, max_value=16),
    d_model=st.sampled_from([16, 32, 64]),
    layer_idx=st.integers(min_value=0, max_value=12),
)
@settings(max_examples=200, deadline=None)
def test_property_alpha_max_zero_disables(
    batch_size: int, seq_len: int, d_model: int, layer_idx: int,
) -> None:
    """Property 8: alpha_max=0 disables re-injection."""
    module = EmbeddingReinjection(alpha_max=0.0)
    hidden = torch.randn(batch_size, seq_len, d_model)
    embedding = torch.randn(batch_size, seq_len, d_model)
    certainty = torch.rand(batch_size, seq_len)

    with torch.no_grad():
        out = module(hidden, embedding, certainty, layer_idx)

    assert torch.allclose(out.injection_rate, torch.zeros_like(certainty), atol=1e-7), "Rate should be zero"
    assert torch.allclose(out.hidden, hidden, atol=1e-6), "Hidden should be unchanged"


# ---------------------------------------------------------------------------
# Unit Tests: CCEI Module (Task 2.10)
# ---------------------------------------------------------------------------


class TestCCEIModuleStructure:
    """Unit tests for CCEI module structure, initialization, and edge cases."""

    def test_isinstance_nn_module(self) -> None:
        """Requirement 1.4: EmbeddingReinjection is an nn.Module."""
        module = EmbeddingReinjection()
        assert isinstance(module, nn.Module)

    def test_parameter_shapes(self) -> None:
        """Requirement 1.2: w_alpha and b_alpha are nn.Parameter of shape (1,)."""
        module = EmbeddingReinjection()
        assert isinstance(module.w_alpha, nn.Parameter)
        assert isinstance(module.b_alpha, nn.Parameter)
        assert module.w_alpha.shape == (1,)
        assert module.b_alpha.shape == (1,)

    def test_initialization_values(self) -> None:
        """Requirements 4.1, 4.2: w_alpha=0.0, b_alpha=0.0."""
        module = EmbeddingReinjection()
        assert module.w_alpha.item() == 0.0
        assert module.b_alpha.item() == 0.0

    def test_forward_returns_reinjection_output(self) -> None:
        """Requirement 5.1: forward returns ReinjectionOutput."""
        module = EmbeddingReinjection()
        out = module(torch.randn(1, 4, 16), torch.randn(1, 4, 16), torch.rand(1, 4), 1)
        assert isinstance(out, ReinjectionOutput)

    def test_config_defaults(self) -> None:
        """Requirements 6.1, 6.2: config defaults."""
        config = _make_config()
        assert config.use_embedding_reinjection is False
        assert config.reinjection_alpha_max == 0.5

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_cuda_device_placement(self) -> None:
        """Requirement 9.1: CUDA device placement."""
        module = EmbeddingReinjection().cuda()
        hidden = torch.randn(1, 4, 16).cuda()
        embedding = torch.randn(1, 4, 16).cuda()
        certainty = torch.rand(1, 4).cuda()
        out = module(hidden, embedding, certainty, 1)
        assert out.hidden.device.type == "cuda"
        assert out.injection_rate.device.type == "cuda"

    def test_seq_len_one(self) -> None:
        """Requirement 9.2: sequence length 1 produces valid outputs."""
        module = EmbeddingReinjection()
        out = module(torch.randn(1, 1, 16), torch.randn(1, 1, 16), torch.rand(1, 1), 1)
        assert out.hidden.shape == (1, 1, 16)
        assert out.injection_rate.shape == (1, 1)

    def test_layer_output_has_injection_rate(self) -> None:
        """Requirements 10.1, 10.2: LongitudinalLayerOutput has injection_rate field."""
        out = LongitudinalLayerOutput(
            hidden=torch.randn(1, 4, 16),
            gate_values=torch.randn(1, 4),
            span_values=None,
            effective_slopes=None,
            injection_rate=torch.randn(1, 4),
        )
        assert hasattr(out, 'injection_rate')
        assert out.injection_rate is not None
        # Test __iter__ and __len__
        assert len(out) >= 5
        items = list(out)
        assert len(items) == len(out)

    def test_package_exports(self) -> None:
        """Requirement 11.3: package exports work."""
        from src.embedding_reinjection import EmbeddingReinjection as ER, ReinjectionOutput as RO
        assert ER is EmbeddingReinjection
        assert RO is ReinjectionOutput


# ---------------------------------------------------------------------------
# Integration Property Tests (Tasks 4.3, 4.4)
# ---------------------------------------------------------------------------


# Feature: certainty-conditioned-embedding-reinjection, Property 9: Layer integration produces CCEI outputs when enabled
# Validates: Requirements 7.2, 8.1, 8.3
@given(
    batch_size=st.integers(min_value=1, max_value=3),
    seq_len=st.integers(min_value=1, max_value=16),
)
@settings(max_examples=200, deadline=None)
def test_property_layer_integration_ccei_enabled(
    batch_size: int, seq_len: int,
) -> None:
    """Property 9: Layer integration produces CCEI outputs when enabled."""
    config = _make_config(use_embedding_reinjection=True)
    layer = LongitudinalAttentionLayer(config)
    layer.eval()

    hidden = torch.randn(batch_size, seq_len, 64)
    certainty = torch.rand(batch_size, seq_len)
    features = torch.randn(batch_size, seq_len, 16)
    embedding = torch.randn(batch_size, seq_len, 64)

    with torch.no_grad():
        # Layer 0: should have zero injection rate
        out0 = layer(hidden, certainty, features, embedding=embedding, layer_idx=0)
        assert out0.injection_rate is not None
        assert out0.injection_rate.shape == (batch_size, seq_len)
        assert torch.allclose(out0.injection_rate, torch.zeros_like(out0.injection_rate))

        # Layer 1: should have non-zero injection rate (default init, alpha_max=0.5)
        out1 = layer(hidden, certainty, features, embedding=embedding, layer_idx=1)
        assert out1.injection_rate is not None
        assert out1.injection_rate.shape == (batch_size, seq_len)
        assert (out1.injection_rate > 0).all(), "Layer 1 should have positive injection rate"


# Feature: certainty-conditioned-embedding-reinjection, Property 10: Disabled CCEI preserves original behavior
# Validates: Requirements 7.3, 8.2
@given(
    batch_size=st.integers(min_value=1, max_value=3),
    seq_len=st.integers(min_value=1, max_value=16),
)
@settings(max_examples=200, deadline=None)
def test_property_disabled_ccei_preserves_behavior(
    batch_size: int, seq_len: int,
) -> None:
    """Property 10: Disabled CCEI preserves original behavior."""
    config = _make_config(use_embedding_reinjection=False)
    layer = LongitudinalAttentionLayer(config)
    layer.eval()

    hidden = torch.randn(batch_size, seq_len, 64)
    certainty = torch.rand(batch_size, seq_len)
    features = torch.randn(batch_size, seq_len, 16)

    with torch.no_grad():
        out = layer(hidden, certainty, features)

    assert out.injection_rate is None, "Disabled CCEI should have None injection_rate"


# ---------------------------------------------------------------------------
# Integration Unit Tests (Task 5.2)
# ---------------------------------------------------------------------------


class TestCCEIIntegration:
    """Unit tests for CCEI integration into the Longitudinal Attention pipeline."""

    def test_set_module_flags_accepts_ccei(self) -> None:
        """Requirement 6.3: set_module_flags accepts use_embedding_reinjection."""
        config = _make_config(num_layers=2)
        model = LongitudinalTransformer(config)
        model.set_module_flags(use_embedding_reinjection=True)
        for layer in model.layers:
            assert layer.use_embedding_reinjection is True
        model.set_module_flags(use_embedding_reinjection=False)
        for layer in model.layers:
            assert layer.use_embedding_reinjection is False

    def test_ccei_enabled_missing_embedding_raises(self) -> None:
        """Requirement 7.5: CCEI enabled but embedding=None raises ValueError."""
        config = _make_config(use_embedding_reinjection=True)
        layer = LongitudinalAttentionLayer(config)
        hidden = torch.randn(1, 4, 64)
        certainty = torch.rand(1, 4)
        features = torch.randn(1, 4, 16)
        with pytest.raises(ValueError, match="embedding and layer_idx are required"):
            layer(hidden, certainty, features)  # no embedding or layer_idx

    def test_ccei_enabled_missing_layer_idx_raises(self) -> None:
        """Requirement 7.5: CCEI enabled but layer_idx=None raises ValueError."""
        config = _make_config(use_embedding_reinjection=True)
        layer = LongitudinalAttentionLayer(config)
        hidden = torch.randn(1, 4, 64)
        certainty = torch.rand(1, 4)
        features = torch.randn(1, 4, 16)
        embedding = torch.randn(1, 4, 64)
        with pytest.raises(ValueError, match="embedding and layer_idx are required"):
            layer(hidden, certainty, features, embedding=embedding)  # no layer_idx

    def test_layer_has_embedding_reinjection_attribute(self) -> None:
        """Requirement 7.4: layer has embedding_reinjection attribute."""
        config = _make_config()
        layer = LongitudinalAttentionLayer(config)
        assert hasattr(layer, 'embedding_reinjection')
        assert isinstance(layer.embedding_reinjection, EmbeddingReinjection)
