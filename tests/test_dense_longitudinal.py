"""Tests for Longitudinal Attention on a dense Transformer backbone.

These check the claim the extension rests on: the actuators and the PID
controller work unmodified when the N-gram branch is replaced by a generic
causal certainty source. So most of what is asserted here is that the *same*
layer behaviour survives the swap — module toggling, cross-layer certainty
threading, PID state accumulation, CCEI re-injection, layer skipping — plus the
end-to-end causality of the assembled model.
"""

from __future__ import annotations

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from src.certainty_source import SOURCE_NAMES
from src.dense_longitudinal import (
    DenseLongitudinalConfig,
    DenseLongitudinalTransformer,
)

VOCAB = 41


def make_config(**overrides) -> DenseLongitudinalConfig:
    base = dict(
        num_layers=3, d_model=32, num_heads=4, d_u=8, d_ff=64,
        vocab_size=VOCAB, max_seq_len=32, dropout=0.0,
        num_buckets=256, num_sub_tables=2, sub_table_dim=8,
        s_min=4.0, s_max_init=16.0,
    )
    base.update(overrides)
    return DenseLongitudinalConfig(**base)


def build_model(cfg) -> DenseLongitudinalTransformer:
    """Construct and, for statistics-based sources, fit before first use."""
    model = DenseLongitudinalTransformer(cfg)
    if hasattr(model.source, "fit"):
        torch.manual_seed(0)
        model.fit_certainty_source(torch.randint(0, cfg.vocab_size, (2000,)))
    return model


@pytest.mark.parametrize("name", SOURCE_NAMES)
def test_forward_shapes_for_every_source(name):
    cfg = make_config(certainty_source=name)
    model = build_model(cfg)
    ids = torch.randint(0, VOCAB, (2, 12))
    out = model(ids, targets=ids)

    assert out.logits.shape == (2, 12, VOCAB)
    assert out.loss.ndim == 0 and torch.isfinite(out.loss)
    assert out.lm_loss.ndim == 0 and torch.isfinite(out.lm_loss)
    assert len(out.hidden_states) == cfg.num_layers
    assert len(out.gate_values) == cfg.num_layers
    assert out.certainty.shape == (2, 12)
    assert out.source_certainty.shape == (2, 12)


@pytest.mark.parametrize("name", SOURCE_NAMES)
def test_model_is_causal_end_to_end(name):
    """Logits before position k must not react to tokens at or after k.

    This exercises the whole assembled stack — SpanCtrl's mask, AlignBias's
    slopes, DepthGate, CCEI and the PID feedback — not just the source.
    """
    torch.manual_seed(0)
    cfg = make_config(
        certainty_source=name,
        use_depth_gate=True, use_span_ctrl=True, use_align_bias=True,
        use_embedding_reinjection=True, use_pid_controller=True,
    )
    model = build_model(cfg)
    model.eval()

    ids = torch.randint(0, VOCAB, (2, 16))
    cut = 10
    perturbed = ids.clone()
    perturbed[:, cut:] = (perturbed[:, cut:] + 1) % VOCAB

    with torch.no_grad():
        a = model(ids).logits
        b = model(perturbed).logits

    assert torch.allclose(a[:, :cut], b[:, :cut], atol=1e-5), (
        f"{name}: logits before position {cut} changed when later tokens changed"
    )


def test_pid_state_threads_across_depth():
    cfg = make_config(certainty_source="local_conv", use_pid_controller=True)
    model = build_model(cfg)
    out = model(torch.randint(0, VOCAB, (2, 10)))

    assert len(out.pid_p_terms) == cfg.num_layers
    assert len(out.pid_i_terms) == cfg.num_layers
    assert len(out.pid_d_terms) == cfg.num_layers
    assert len(out.enriched_certainties) == cfg.num_layers

    # The I-term is an accumulator: layer l must differ from layer l-1.
    for lo, hi in zip(out.pid_i_terms, out.pid_i_terms[1:]):
        assert not torch.allclose(lo, hi)

    # Anti-windup bound from the config is respected at every layer.
    for i_term in out.pid_i_terms:
        assert torch.all(i_term.abs() <= cfg.pid_i_max + 1e-6)


def test_enriched_certainty_replaces_source_certainty_downstream():
    cfg = make_config(certainty_source="local_conv", use_pid_controller=True)
    model = build_model(cfg)
    out = model(torch.randint(0, VOCAB, (2, 10)))
    # The returned `certainty` is the last layer's enriched signal, which must
    # have moved away from the raw source signal.
    assert not torch.allclose(out.certainty, out.source_certainty)
    assert torch.allclose(out.enriched_certainties[-1], out.certainty)


def test_no_controller_leaves_certainty_static():
    cfg = make_config(
        certainty_source="local_conv",
        use_pid_controller=False, use_entropy_controller=False,
    )
    model = build_model(cfg)
    out = model(torch.randint(0, VOCAB, (2, 10)))
    assert torch.allclose(out.certainty, out.source_certainty)
    assert out.enriched_certainties is None


def test_draft_head_auxiliary_loss_enters_the_objective():
    cfg = make_config(certainty_source="draft_head", draft_loss_weight=0.5)
    model = build_model(cfg)
    ids = torch.randint(0, VOCAB, (2, 10))
    out = model(ids, targets=ids)

    assert out.aux_loss is not None
    expected = out.lm_loss + 0.5 * out.aux_loss
    assert torch.allclose(out.loss, expected)
    # Perplexity must be read off lm_loss, not the combined objective.
    assert out.loss.item() > out.lm_loss.item()


def test_sources_without_auxiliary_loss_leave_the_objective_alone():
    cfg = make_config(certainty_source="local_conv")
    model = build_model(cfg)
    ids = torch.randint(0, VOCAB, (2, 10))
    out = model(ids, targets=ids)
    assert out.aux_loss is None
    assert torch.allclose(out.loss, out.lm_loss)


def test_module_flags_toggle_all_layers():
    cfg = make_config(certainty_source="local_conv")
    model = build_model(cfg)
    model.set_module_flags(
        use_span_ctrl=False, use_align_bias=False, use_depth_gate=False,
    )
    for layer in model.layers:
        assert not layer.use_span_ctrl
        assert not layer.use_align_bias
        assert not layer.use_depth_gate

    # With DepthGate off the residual write is ungated, i.e. gate ≡ 1.
    out = model(torch.randint(0, VOCAB, (2, 8)))
    for gate in out.gate_values:
        assert torch.allclose(gate, torch.ones_like(gate))


def test_depth_gate_produces_gates_inside_its_bounds():
    cfg = make_config(certainty_source="local_conv", use_depth_gate=True, g_min=0.1)
    model = build_model(cfg)
    out = model(torch.randint(0, VOCAB, (2, 8)))
    for gate in out.gate_values:
        assert torch.all(gate >= cfg.g_min - 1e-6)
        assert torch.all(gate <= 1.0 + 1e-6)


def test_ccei_reinjection_changes_the_computation():
    ids = torch.randint(0, VOCAB, (2, 10))

    torch.manual_seed(0)
    without = build_model(
        make_config(certainty_source="local_conv", use_embedding_reinjection=False)
    )
    torch.manual_seed(0)
    with_ccei = build_model(
        make_config(certainty_source="local_conv", use_embedding_reinjection=True)
    )
    without.eval()
    with_ccei.eval()

    with torch.no_grad():
        assert not torch.allclose(without(ids).logits, with_ccei(ids).logits)


def test_layer_skip_is_inference_only():
    cfg = make_config(
        certainty_source="local_conv",
        use_pid_controller=True, use_layer_skip=True, skip_tau=0.8,
    )
    model = build_model(cfg)
    ids = torch.randint(0, VOCAB, (2, 10))

    model.train()
    assert model(ids).skip_rates is None

    model.eval()
    out = model(ids)
    assert out.skip_rates is not None
    assert len(out.skip_rates) == cfg.num_layers
    assert all(0.0 <= r <= 1.0 for r in out.skip_rates)


@pytest.mark.parametrize("name", SOURCE_NAMES)
def test_backward_reaches_source_and_controller(name):
    cfg = make_config(certainty_source=name, use_pid_controller=True)
    model = build_model(cfg)
    ids = torch.randint(0, VOCAB, (2, 10))
    model(ids, targets=ids).loss.backward()

    grads = {
        n: p.grad for n, p in model.named_parameters() if p.requires_grad
    }
    assert any(
        g is not None and g.abs().sum() > 0
        for n, g in grads.items() if n.startswith("source.")
    ), f"{name}: no gradient reached the certainty source"

    # The PID scalars of every layer but the last receive gradient; the last
    # layer's enriched certainty feeds no further layer by construction.
    early = [
        g for n, g in grads.items()
        if "pid_controller" in n and not n.startswith("layers.2.")
    ]
    assert any(g is not None and g.abs().sum() > 0 for g in early)


def test_weight_tying_holds_for_every_source():
    for name in SOURCE_NAMES:
        model = build_model(make_config(certainty_source=name, tie_weights=True))
        assert model.lm_head.weight is model.source.token_embedding.weight


@given(
    num_layers=st.integers(min_value=1, max_value=4),
    num_heads=st.sampled_from([1, 2, 4]),
    seq_len=st.integers(min_value=2, max_value=16),
    source=st.sampled_from(SOURCE_NAMES),
)
@settings(max_examples=20, deadline=None)
def test_shapes_hold_across_configs(num_layers, num_heads, seq_len, source):
    cfg = make_config(
        certainty_source=source, num_layers=num_layers, num_heads=num_heads,
        use_pid_controller=True,
    )
    model = build_model(cfg)
    ids = torch.randint(0, VOCAB, (2, seq_len))
    out = model(ids, targets=ids)

    assert out.logits.shape == (2, seq_len, VOCAB)
    assert len(out.gate_values) == num_layers
    assert torch.isfinite(out.loss)
