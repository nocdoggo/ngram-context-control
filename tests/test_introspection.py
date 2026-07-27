"""Tests for the architecture spec, the tracer, and residual provenance.

The point of these modules is that the documented architecture cannot drift
from the implemented one, so the load-bearing test is
``test_spec_matches_execution*``: it derives the expected pipeline from the
config and asserts the modules are invoked in exactly that order during a real
forward pass. Reordering the layer without updating the spec fails here.
"""

from __future__ import annotations

import pytest
import torch

from src.experiment.ablations import full_framework_config, ver_a_config, ver_b_config
from src.introspection import (
    active_module_order,
    attenuation_summary,
    build_pipeline_spec,
    compare_recall_modes,
    embedding_retention,
    initial_embedding,
    model_level_spec,
    render_markdown,
    render_pseudocode,
    render_trace,
    trace_layer,
    verify_spec,
)
from src.longitudinal_attention.config import LongitudinalConfig
from src.longitudinal_attention.model import LongitudinalTransformer

SMALL = dict(
    num_layers=3, d_model=32, num_heads=4, d_u=8, d_ff=64,
    vocab_size=48, max_seq_len=32, dropout=0.0,
    num_buckets=256, num_sub_tables=2, sub_table_dim=8,
    s_min=4.0, s_max_init=16.0,
)


def cfg(**overrides) -> LongitudinalConfig:
    return LongitudinalConfig(**{**SMALL, **overrides})


# --- spec ↔ execution consistency -----------------------------------------


@pytest.mark.parametrize("factory", [
    full_framework_config, ver_a_config, ver_b_config,
])
def test_spec_matches_execution_for_paper_configs(factory):
    config = factory(model=dict(SMALL)).model
    model = LongitudinalTransformer(config)
    model.train()
    ok, report = verify_spec(model, torch.randint(0, 48, (2, 12)), layer_idx=1)
    assert ok, report


@pytest.mark.parametrize("recall_mode", ["residual", "attention_only"])
def test_spec_matches_execution_for_both_recall_modes(recall_mode):
    config = cfg(
        use_embedding_reinjection=True, use_pid_controller=True,
        recall_mode=recall_mode,
    )
    model = LongitudinalTransformer(config)
    ok, report = verify_spec(model, torch.randint(0, 48, (2, 12)), layer_idx=1)
    assert ok, report


def test_spec_matches_execution_at_layer_zero():
    """Layer 0 skips CCDC and LocalRecall; the spec must say so."""
    config = cfg(use_embedding_reinjection=True, use_dense_connections=True)
    model = LongitudinalTransformer(config)
    expected = active_module_order(config, layer_idx=0, training=True)
    assert "ccdc" not in expected
    observed = [r.name for r in trace_layer(
        model, torch.randint(0, 48, (2, 8)), layer_idx=0,
    )]
    # LocalRecall's module still runs at layer 0 but returns the input
    # unchanged, so the spec marks the *step* inactive while the module fires.
    assert [n for n in observed if n != "embedding_reinjection"] == [
        n for n in expected if n != "embedding_reinjection"
    ]


def test_spec_detects_a_mismatch():
    """The consistency check must actually be able to fail."""
    config = cfg(use_span_ctrl=True)
    model = LongitudinalTransformer(config)
    # Flip a runtime flag without telling the config: the spec still expects
    # SpanCtrl, execution no longer calls it.
    for layer in model.layers:
        layer.use_span_ctrl = False
    ok, report = verify_spec(model, torch.randint(0, 48, (2, 8)), layer_idx=1)
    assert not ok
    assert "span_ctrl" in report


def test_eval_mode_spec_includes_layer_skip():
    config = cfg(use_pid_controller=True, use_layer_skip=True, skip_tau=0.8)
    model = LongitudinalTransformer(config)
    model.eval()
    assert "layer_skip_controller" in active_module_order(
        config, layer_idx=1, training=False,
    )
    ok, report = verify_spec(model, torch.randint(0, 48, (2, 8)), layer_idx=1)
    assert ok, report


# --- rendering -------------------------------------------------------------


def test_pseudocode_states_the_things_the_reviewers_asked_about():
    text = render_pseudocode(cfg(
        use_embedding_reinjection=True, use_pid_controller=True,
    ))
    assert "computed ONCE" in text                 # embedding is input-only
    assert "never recomputed" in text
    assert "carried forward in the residual stream" in text
    assert "enriched certainty" in text            # cross-layer signal flow


def test_attention_only_mode_is_described_differently():
    residual = render_pseudocode(cfg(
        use_embedding_reinjection=True, recall_mode="residual",
    ))
    attention_only = render_pseudocode(cfg(
        use_embedding_reinjection=True, recall_mode="attention_only",
    ))
    assert "carried forward in the residual stream" in residual
    assert "NOT carried forward" in attention_only


def test_markdown_contains_the_name_map():
    md = render_markdown(cfg(use_embedding_reinjection=True))
    assert "LocalRecall" in md
    assert "EmbeddingReinjection" in md
    assert "| Paper | Code | File |" in md


def test_inactive_modules_are_reported_as_inactive():
    spec = build_pipeline_spec(cfg(use_span_ctrl=False, use_align_bias=False))
    by_name = {s.name: s for s in spec}
    assert not by_name["span_ctrl"].active
    assert not by_name["align_bias"].active
    assert by_name["attn"].active


def test_model_level_spec_reflects_controller_presence():
    with_pid = " ".join(model_level_spec(cfg(use_pid_controller=True)))
    without = " ".join(model_level_spec(cfg(use_pid_controller=False)))
    assert "enriched certainty" in with_pid
    assert "same static c_i" in without


def test_trace_rendering_reports_shapes():
    model = LongitudinalTransformer(cfg(use_pid_controller=True))
    records = trace_layer(model, torch.randint(0, 48, (2, 8)), layer_idx=1)
    text = render_trace(records)
    assert "attn" in text
    assert "[2, 8" in text or "[2," in text


# --- residual provenance ---------------------------------------------------


def test_retention_records_cover_every_layer():
    config = cfg(use_embedding_reinjection=True, use_depth_gate=True)
    model = LongitudinalTransformer(config)
    records = embedding_retention(model, torch.randint(0, 48, (2, 12)))

    assert len(records) == config.num_layers
    for r in records:
        assert -1.0 <= r.cosine_with_e0 <= 1.0
        assert r.hidden_norm > 0
        assert r.attn_norm_ratio >= 0
        assert 0.0 <= r.gate_mean <= 1.0
    # LocalRecall is a no-op at layer 0 and active afterwards.
    assert records[0].injection_rate == pytest.approx(0.0)
    assert records[1].injection_rate > 0.0


def test_recall_mode_changes_residual_stream_content():
    """The measurement that settles the reviewer's ambiguity.

    Same weights, same inputs; the only difference is whether the re-injected
    state becomes the residual base. If LocalRecall were 'attention only' in
    both cases the two curves would coincide.
    """
    torch.manual_seed(0)
    config = cfg(
        use_embedding_reinjection=True, use_depth_gate=True,
        reinjection_alpha_max=0.5,
    )
    model = LongitudinalTransformer(config)
    curves = compare_recall_modes(model, torch.randint(0, 48, (2, 12)))

    residual = curves["residual"]
    attention_only = curves["attention_only"]
    assert len(residual) == len(attention_only) == config.num_layers

    # Layer 0 predates any re-injection, so the two must agree there.
    assert residual[0].cosine_with_e0 == pytest.approx(
        attention_only[0].cosine_with_e0, abs=1e-6,
    )
    # From layer 1 the residual variant carries e_0 forward and the other
    # does not, so the retention curves must separate.
    assert abs(
        residual[-1].cosine_with_e0 - attention_only[-1].cosine_with_e0
    ) > 1e-4


def test_recall_mode_residual_is_the_default():
    assert LongitudinalConfig().recall_mode == "residual"


def test_invalid_recall_mode_is_rejected():
    with pytest.raises(ValueError, match="recall_mode"):
        cfg(recall_mode="somewhere_else")


def test_compare_requires_reinjection_enabled():
    model = LongitudinalTransformer(cfg(use_embedding_reinjection=False))
    with pytest.raises(ValueError, match="use_embedding_reinjection"):
        compare_recall_modes(model, torch.randint(0, 48, (2, 8)))


def test_attenuation_summary_shape():
    model = LongitudinalTransformer(cfg(use_embedding_reinjection=True))
    summary = attenuation_summary(
        embedding_retention(model, torch.randint(0, 48, (2, 12)))
    )
    for key in (
        "cosine_first_layer", "cosine_last_layer", "cosine_retained_fraction",
        "max_attn_norm_ratio", "first_layer_attn_norm_ratio",
    ):
        assert key in summary


def test_initial_embedding_matches_the_model_input_stage():
    model = LongitudinalTransformer(cfg())
    model.eval()
    ids = torch.randint(0, 48, (2, 8))
    with torch.no_grad():
        assert torch.allclose(
            initial_embedding(model, ids), model.embedding(ids).combined,
        )
