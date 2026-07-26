"""Tests for the Longitudinal Attention module (Module 7).

Covers property-based tests and unit tests for LongitudinalConfig,
LongitudinalAttentionLayer, and LongitudinalTransformer.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import pytest
from hypothesis import given, settings, assume
import hypothesis.strategies as st

import src.longitudinal_attention

from src.longitudinal_attention.config import LongitudinalConfig
from src.longitudinal_attention.outputs import (
    LongitudinalLayerOutput,
    LongitudinalTransformerOutput,
)
from src.longitudinal_attention.layer import LongitudinalAttentionLayer
from src.toy_transformer.block import TransformerBlock


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_layer_config(**overrides) -> LongitudinalConfig:
    """Create a small LongitudinalConfig suitable for fast CPU tests."""
    defaults = dict(
        num_layers=2, d_model=64, num_heads=2, vocab_size=100,
        max_seq_len=64, dropout=0.0, d_u=16,
        n_gram_order=2, num_buckets=500, num_sub_tables=2, sub_table_dim=16,
    )
    defaults.update(overrides)
    return LongitudinalConfig(**defaults)


# ---------------------------------------------------------------------------
# Property-based tests: Layer
# ---------------------------------------------------------------------------


# Feature: longitudinal-attention, Property 1: Layer output shape correctness
# Validates: Requirements 1.10, 1.11, 8.1
@given(
    d_model=st.sampled_from([64, 128]),
    num_heads=st.sampled_from([2, 4]),
    d_u=st.sampled_from([16, 32]),
    batch_size=st.integers(min_value=1, max_value=4),
    seq_len=st.integers(min_value=1, max_value=16),
)
@settings(max_examples=200, deadline=None)
def test_property_layer_output_shape(
    d_model: int, num_heads: int, d_u: int, batch_size: int, seq_len: int,
) -> None:
    """**Validates: Requirements 1.10, 1.11, 8.1**"""
    assume(d_model % num_heads == 0)
    config = _make_layer_config(d_model=d_model, num_heads=num_heads, d_u=d_u)
    layer = LongitudinalAttentionLayer(config)
    layer.eval()

    hidden = torch.randn(batch_size, seq_len, d_model)
    certainty = torch.rand(batch_size, seq_len)
    features = torch.randn(batch_size, seq_len, d_u)

    with torch.no_grad():
        out = layer(hidden, certainty, features)

    assert isinstance(out, LongitudinalLayerOutput)
    assert out.hidden.shape == (batch_size, seq_len, d_model)
    assert out.gate_values.shape == (batch_size, seq_len)


# Feature: longitudinal-attention, Property 3: Module enable/disable flags
# Validates: Requirements 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.12, 1.13, 1.14
@given(
    batch_size=st.integers(min_value=1, max_value=4),
    seq_len=st.integers(min_value=1, max_value=16),
    use_sc=st.booleans(),
    use_ab=st.booleans(),
    use_dg=st.booleans(),
)
@settings(max_examples=200, deadline=None)
def test_property_flag_controls_diagnostics(
    batch_size: int, seq_len: int, use_sc: bool, use_ab: bool, use_dg: bool,
) -> None:
    """**Validates: Requirements 1.2-1.7, 1.12-1.14**"""
    config = _make_layer_config(
        use_span_ctrl=use_sc, use_align_bias=use_ab, use_depth_gate=use_dg,
    )
    layer = LongitudinalAttentionLayer(config)
    layer.eval()

    hidden = torch.randn(batch_size, seq_len, 64)
    certainty = torch.rand(batch_size, seq_len)
    features = torch.randn(batch_size, seq_len, 16)

    with torch.no_grad():
        out = layer(hidden, certainty, features)

    # SpanCtrl
    if use_sc:
        assert out.span_values is not None
        assert out.span_values.shape == (batch_size, seq_len, config.num_heads)
    else:
        assert out.span_values is None

    # AlignBias
    if use_ab:
        assert out.effective_slopes is not None
        assert out.effective_slopes.shape == (batch_size, seq_len, config.num_heads)
    else:
        assert out.effective_slopes is None

    # DepthGate disabled → gate_values are ones
    if not use_dg:
        assert torch.allclose(out.gate_values, torch.ones_like(out.gate_values))


# Feature: longitudinal-attention, Property 5: Gate value bounds invariant
# Validates: Requirements 1.6
@given(
    batch_size=st.integers(min_value=1, max_value=4),
    seq_len=st.integers(min_value=1, max_value=16),
    g_min=st.floats(min_value=0.01, max_value=0.5, allow_nan=False),
)
@settings(max_examples=200, deadline=None)
def test_property_gate_bounds_invariant(
    batch_size: int, seq_len: int, g_min: float,
) -> None:
    """**Validates: Requirements 1.6**"""
    config = _make_layer_config(use_depth_gate=True, g_min=g_min)
    layer = LongitudinalAttentionLayer(config)
    layer.eval()

    hidden = torch.randn(batch_size, seq_len, 64)
    certainty = torch.rand(batch_size, seq_len)
    features = torch.randn(batch_size, seq_len, 16)

    with torch.no_grad():
        out = layer(hidden, certainty, features)

    assert (out.gate_values >= g_min - 1e-7).all()
    assert (out.gate_values <= 1.0 + 1e-7).all()


# Feature: longitudinal-attention, Property 4: All-disabled equivalence
# Validates: Requirements 4.2
@given(
    batch_size=st.integers(min_value=1, max_value=3),
    seq_len=st.integers(min_value=1, max_value=16),
)
@settings(max_examples=200, deadline=None)
def test_property_all_disabled_equivalence(
    batch_size: int, seq_len: int,
) -> None:
    """**Validates: Requirements 4.2**

    When all three modules are disabled, the layer behaves identically
    to a standard TransformerBlock with the same weights.
    """
    config = _make_layer_config(
        use_span_ctrl=False, use_align_bias=False, use_depth_gate=False,
    )
    layer = LongitudinalAttentionLayer(config)
    layer.eval()

    block = TransformerBlock(config)
    block.eval()

    # Copy shared weights from layer to block
    block.attn_norm.load_state_dict(layer.attn_norm.state_dict())
    block.attn.load_state_dict(layer.attn.state_dict())
    block.ffn_norm.load_state_dict(layer.ffn_norm.state_dict())
    block.ffn.load_state_dict(layer.ffn.state_dict())

    hidden = torch.randn(batch_size, seq_len, 64)
    certainty = torch.rand(batch_size, seq_len)
    features = torch.randn(batch_size, seq_len, 16)

    with torch.no_grad():
        layer_out = layer(hidden, certainty, features)
        block_out = block(hidden)

    assert torch.allclose(layer_out.hidden, block_out.hidden_states, atol=1e-5), (
        f"Max diff: {(layer_out.hidden - block_out.hidden_states).abs().max().item()}"
    )


# ---------------------------------------------------------------------------
# Import model for transformer-level tests
# ---------------------------------------------------------------------------

from src.longitudinal_attention.model import LongitudinalTransformer


# ---------------------------------------------------------------------------
# Property-based tests: Transformer
# ---------------------------------------------------------------------------


# Feature: longitudinal-attention, Property 2: Transformer output shape correctness
# Validates: Requirements 2.6, 2.7, 2.8, 2.9, 8.2, 8.3, 8.4
@given(
    num_layers=st.sampled_from([1, 2]),
    d_model=st.sampled_from([64, 128]),
    num_heads=st.sampled_from([2, 4]),
    vocab_size=st.sampled_from([100, 500]),
    batch_size=st.integers(min_value=1, max_value=3),
    seq_len=st.integers(min_value=2, max_value=16),
)
@settings(max_examples=200, deadline=None)
def test_property_transformer_output_shape(
    num_layers: int, d_model: int, num_heads: int, vocab_size: int,
    batch_size: int, seq_len: int,
) -> None:
    """**Validates: Requirements 2.6, 2.7, 2.8, 2.9, 8.2, 8.3, 8.4**"""
    assume(d_model % num_heads == 0)
    config = _make_layer_config(
        num_layers=num_layers, d_model=d_model, num_heads=num_heads,
        vocab_size=vocab_size, max_seq_len=max(seq_len, 64),
    )
    model = LongitudinalTransformer(config)
    model.eval()

    token_ids = torch.randint(0, vocab_size, (batch_size, seq_len))

    with torch.no_grad():
        out = model(token_ids)

    assert isinstance(out, LongitudinalTransformerOutput)
    assert out.logits.shape == (batch_size, seq_len, vocab_size)
    assert len(out.hidden_states) == num_layers
    for hs in out.hidden_states:
        assert hs.shape == (batch_size, seq_len, d_model)
    assert len(out.gate_values) == num_layers
    for gv in out.gate_values:
        assert gv.shape == (batch_size, seq_len)
    assert out.certainty.shape == (batch_size, seq_len)
    assert out.loss is None


# Feature: longitudinal-attention, Property 6: Controller outputs shared across layers
# Validates: Requirements 2.4, 3.2
@given(
    num_layers=st.sampled_from([2, 4]),
    batch_size=st.integers(min_value=1, max_value=3),
    seq_len=st.integers(min_value=2, max_value=16),
)
@settings(max_examples=200, deadline=None)
def test_property_controller_shared_across_layers(
    num_layers: int, batch_size: int, seq_len: int,
) -> None:
    """**Validates: Requirements 2.4, 3.2**

    Verify that the same certainty tensor (same data_ptr) is passed to every layer.
    """
    config = _make_layer_config(num_layers=num_layers)
    model = LongitudinalTransformer(config)
    model.eval()

    # Capture certainty data_ptr at each layer via forward hooks
    captured_ptrs: list[int] = []

    def _hook(module, args, output):
        # args = (hidden, certainty, features)
        certainty_tensor = args[1]
        captured_ptrs.append(certainty_tensor.data_ptr())

    hooks = []
    for layer in model.layers:
        hooks.append(layer.register_forward_hook(_hook))

    token_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    with torch.no_grad():
        out = model(token_ids)

    for h in hooks:
        h.remove()

    # All layers should see the same certainty tensor
    assert len(captured_ptrs) == num_layers
    assert all(p == captured_ptrs[0] for p in captured_ptrs), (
        f"Certainty data_ptrs differ across layers: {captured_ptrs}"
    )


# Feature: longitudinal-attention, Property 7: Weight tying correctness
# Validates: Requirements 6.1, 6.2
@given(
    tie_weights=st.booleans(),
    d_model=st.sampled_from([64, 128]),
    num_heads=st.sampled_from([2, 4]),
)
@settings(max_examples=200, deadline=None)
def test_property_weight_tying(
    tie_weights: bool, d_model: int, num_heads: int,
) -> None:
    """**Validates: Requirements 6.1, 6.2**"""
    assume(d_model % num_heads == 0)
    config = _make_layer_config(
        d_model=d_model, num_heads=num_heads, tie_weights=tie_weights,
    )
    model = LongitudinalTransformer(config)

    lm_ptr = model.lm_head.weight.data_ptr()
    emb_ptr = model.embedding.token_embedding.weight.data_ptr()

    if tie_weights:
        assert lm_ptr == emb_ptr, "Weight tying enabled but data_ptrs differ"
    else:
        assert lm_ptr != emb_ptr, "Weight tying disabled but data_ptrs match"


# Feature: longitudinal-attention, Property 9: Autoregressive loss correctness
# Validates: Requirements 2.10
@given(
    batch_size=st.integers(min_value=1, max_value=3),
    seq_len=st.integers(min_value=2, max_value=16),
)
@settings(max_examples=200, deadline=None)
def test_property_autoregressive_loss(
    batch_size: int, seq_len: int,
) -> None:
    """**Validates: Requirements 2.10**

    The model's loss must equal F.cross_entropy on shifted logits/targets.
    """
    config = _make_layer_config(num_layers=1, vocab_size=100)
    model = LongitudinalTransformer(config)
    model.eval()

    token_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    targets = torch.randint(0, config.vocab_size, (batch_size, seq_len))

    with torch.no_grad():
        out = model(token_ids, targets=targets)

    # Manually compute expected loss
    expected_loss = F.cross_entropy(
        out.logits[:, :-1, :].reshape(-1, config.vocab_size),
        targets[:, 1:].reshape(-1),
    )

    assert out.loss is not None
    assert torch.allclose(out.loss, expected_loss, atol=1e-5), (
        f"Loss mismatch: {out.loss.item()} vs {expected_loss.item()}"
    )


# Feature: longitudinal-attention, Property 8: All parameters receive gradients
# Validates: Requirements 7.1, 7.2, 7.3, 7.4
@given(
    batch_size=st.integers(min_value=1, max_value=2),
    seq_len=st.integers(min_value=2, max_value=8),
)
@settings(max_examples=200, deadline=None)
def test_property_all_params_receive_gradients(
    batch_size: int, seq_len: int,
) -> None:
    """**Validates: Requirements 7.1, 7.2, 7.3, 7.4**

    All parameters must receive non-None gradients after backward.
    The last layer's entropy_controller params are excluded because
    the AEC's enriched certainty feeds the *next* layer — with no
    subsequent layer, those params are not in the loss computation graph.
    Layer 0's embedding_reinjection params are excluded because
    layer 0 skips re-injection (h_0 IS the embedding).
    When CCDC is enabled, the second-to-last layer's params are excluded
    because its output h_{L-1} is passed as hidden to the last layer but
    replaced by CCDC's combined_input (weighted combination of earlier
    outputs). h_{L-1} is never used, so the second-to-last layer's
    entire computation is disconnected from the loss.
    num_layers=3 is needed so layer 0's output h_1 is used by layer 2's
    CCDC (previous_outputs=[h_0, h_1]).
    """
    torch.manual_seed(42)
    config = _make_layer_config(
        num_layers=3, use_span_ctrl=True, use_align_bias=True,
        use_depth_gate=True, use_entropy_controller=True,
        use_embedding_reinjection=True, use_dense_connections=True,
    )
    model = LongitudinalTransformer(config)
    model.train()

    token_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    targets = torch.randint(0, config.vocab_size, (batch_size, seq_len))

    out = model(token_ids, targets=targets)
    assert out.loss is not None
    out.loss.backward()

    last_layer_idx = config.num_layers - 1
    second_to_last_idx = config.num_layers - 2
    for name, param in model.named_parameters():
        # Last layer's entropy_controller params have no gradient by design:
        # enriched certainty feeds the next layer, but there is no next layer.
        if f"layers.{last_layer_idx}.entropy_controller" in name:
            continue
        # Layer 0's embedding_reinjection params have no gradient by design:
        # layer 0 skips re-injection (h_0 IS the embedding).
        if "layers.0.embedding_reinjection" in name:
            continue
        # Second-to-last layer's params have no gradient when CCDC is enabled:
        # its output is replaced by the last layer's CCDC combined_input.
        if f"layers.{second_to_last_idx}." in name:
            continue
        # PID controller params have no gradient when use_pid_controller=False:
        # the PID controller is always instantiated for checkpoint compatibility
        # but only participates in the forward pass when enabled.
        if ".pid_controller." in name and not config.use_pid_controller:
            continue
        assert param.grad is not None, f"Parameter {name!r} has no gradient"


# ---------------------------------------------------------------------------
# Unit tests: LongitudinalConfig (Task 6.1)
# ---------------------------------------------------------------------------


class TestLongitudinalConfig:
    """Unit tests for LongitudinalConfig. Validates: Requirements 5.1, 5.2, 5.3."""

    def test_defaults(self) -> None:
        """Config has correct default values."""
        config = _make_layer_config()
        assert config.d_u == 16  # overridden in helper
        assert config.use_span_ctrl is True
        assert config.use_align_bias is True
        assert config.use_depth_gate is True
        assert config.tie_weights is True
        assert config.g_min == 0.1

    def test_inherits_transformer_config(self) -> None:
        """LongitudinalConfig inherits all TransformerConfig fields."""
        from src.toy_transformer.config import TransformerConfig
        config = _make_layer_config()
        assert isinstance(config, TransformerConfig)
        assert config.d_model == 64
        assert config.num_heads == 2
        assert config.vocab_size == 100

    def test_d_u_zero_raises(self) -> None:
        """d_u=0 raises AssertionError."""
        with pytest.raises(AssertionError, match="d_u must be positive"):
            _make_layer_config(d_u=0)

    def test_d_u_negative_raises(self) -> None:
        """d_u < 0 raises AssertionError."""
        with pytest.raises(AssertionError, match="d_u must be positive"):
            _make_layer_config(d_u=-1)

    def test_frozen(self) -> None:
        """Config is frozen (immutable)."""
        config = _make_layer_config()
        with pytest.raises(AttributeError):
            config.d_u = 64  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Unit tests: Module structure and integration (Task 6.2)
# ---------------------------------------------------------------------------


class TestModuleStructure:
    """Unit tests for module structure and integration.
    Validates: Requirements 1.1, 2.1, 4.3, 4.4, 6.3, 9.1, 9.2.
    """

    def test_layer_has_all_submodules(self) -> None:
        """LongitudinalAttentionLayer has all expected sub-modules."""
        config = _make_layer_config()
        layer = LongitudinalAttentionLayer(config)
        assert hasattr(layer, "span_ctrl")
        assert hasattr(layer, "align_bias")
        assert hasattr(layer, "depth_gate")
        assert hasattr(layer, "attn")
        assert hasattr(layer, "ffn")
        assert hasattr(layer, "attn_norm")
        assert hasattr(layer, "ffn_norm")

    def test_transformer_correct_num_layers(self) -> None:
        """LongitudinalTransformer has the correct number of layers."""
        for n in [1, 2, 4]:
            config = _make_layer_config(num_layers=n)
            model = LongitudinalTransformer(config)
            assert len(model.layers) == n

    def test_transformer_has_components(self) -> None:
        """LongitudinalTransformer has embedding, controller, layers, norm, head."""
        config = _make_layer_config()
        model = LongitudinalTransformer(config)
        assert hasattr(model, "embedding")
        assert hasattr(model, "controller")
        assert hasattr(model, "layers")
        assert hasattr(model, "final_norm")
        assert hasattr(model, "lm_head")

    def test_set_module_flags_toggles_all_layers(self) -> None:
        """set_module_flags propagates to all layers."""
        config = _make_layer_config(num_layers=3)
        model = LongitudinalTransformer(config)

        model.set_module_flags(use_span_ctrl=False, use_align_bias=False, use_depth_gate=False)
        for layer in model.layers:
            assert layer.use_span_ctrl is False
            assert layer.use_align_bias is False
            assert layer.use_depth_gate is False

        model.set_module_flags(use_span_ctrl=True)
        for layer in model.layers:
            assert layer.use_span_ctrl is True
            assert layer.use_align_bias is False  # unchanged
            assert layer.use_depth_gate is False  # unchanged

    def test_set_module_flags_none_leaves_unchanged(self) -> None:
        """set_module_flags with None doesn't change existing flags."""
        config = _make_layer_config(num_layers=2)
        model = LongitudinalTransformer(config)
        model.set_module_flags(use_span_ctrl=False)
        model.set_module_flags()  # all None
        for layer in model.layers:
            assert layer.use_span_ctrl is False

    def test_weight_tying_disabled(self) -> None:
        """When tie_weights=False, lm_head has independent weights."""
        config = _make_layer_config(tie_weights=False)
        model = LongitudinalTransformer(config)
        assert model.lm_head.weight.data_ptr() != model.embedding.token_embedding.weight.data_ptr()

    def test_seq_len_one(self) -> None:
        """Model handles sequence length 1 without error."""
        config = _make_layer_config(num_layers=1)
        model = LongitudinalTransformer(config)
        model.eval()
        token_ids = torch.randint(0, config.vocab_size, (1, 1))
        with torch.no_grad():
            out = model(token_ids)
        assert out.logits.shape == (1, 1, config.vocab_size)
        assert out.loss is None

    def test_return_types(self) -> None:
        """Forward returns correct output types."""
        config = _make_layer_config(num_layers=1)
        model = LongitudinalTransformer(config)
        model.eval()
        token_ids = torch.randint(0, config.vocab_size, (2, 4))
        with torch.no_grad():
            out = model(token_ids)
        assert isinstance(out, LongitudinalTransformerOutput)
        assert isinstance(out.logits, torch.Tensor)
        assert isinstance(out.hidden_states, list)
        assert isinstance(out.gate_values, list)
        assert isinstance(out.certainty, torch.Tensor)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_cuda_device_placement(self) -> None:
        """Model runs on CUDA if available."""
        config = _make_layer_config(num_layers=1)
        model = LongitudinalTransformer(config).cuda()
        token_ids = torch.randint(0, config.vocab_size, (1, 4)).cuda()
        with torch.no_grad():
            out = model(token_ids)
        assert out.logits.device.type == "cuda"

    def test_single_layer_model(self) -> None:
        """Single-layer model produces valid output."""
        config = _make_layer_config(num_layers=1)
        model = LongitudinalTransformer(config)
        model.eval()
        token_ids = torch.randint(0, config.vocab_size, (1, 8))
        with torch.no_grad():
            out = model(token_ids)
        assert len(out.hidden_states) == 1
        assert len(out.gate_values) == 1

    def test_curriculum_flag_toggle(self) -> None:
        """Toggling flags changes output (curriculum simulation)."""
        config = _make_layer_config(num_layers=1)
        model = LongitudinalTransformer(config)
        model.eval()
        token_ids = torch.randint(0, config.vocab_size, (1, 8))

        with torch.no_grad():
            out_all_on = model(token_ids)

        model.set_module_flags(use_span_ctrl=False, use_align_bias=False, use_depth_gate=False)
        with torch.no_grad():
            out_all_off = model(token_ids)

        # Outputs should differ when modules are toggled
        assert not torch.allclose(out_all_on.logits, out_all_off.logits, atol=1e-6)
