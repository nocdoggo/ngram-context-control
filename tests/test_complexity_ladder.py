"""Tests for the minimal-core → full-system complexity ladder.

The ladder only means something if each rung differs from the one below it by
exactly one piece of machinery, and if the "no curriculum / no regularizers"
controls really are off. Both are asserted here.
"""

from __future__ import annotations

import pytest
import torch

from src.experiment.complexity_ladder import (
    LADDER,
    build_rung,
    minimal_gate_config,
    minimal_recall_config,
    no_curriculum_boundaries,
    plain_baseline_config,
)
from src.longitudinal_attention.model import LongitudinalTransformer
from src.training.curriculum import CurriculumScheduler

SMALL = dict(
    num_layers=2, d_model=32, num_heads=4, d_u=8, d_ff=64,
    vocab_size=48, max_seq_len=32, dropout=0.0,
    num_buckets=256, num_sub_tables=2, sub_table_dim=8,
)

MODULE_FLAGS = (
    "use_depth_gate", "use_span_ctrl", "use_align_bias",
    "use_embedding_reinjection", "use_pid_controller",
    "use_entropy_controller", "use_dense_connections",
)


def flags_of(cfg) -> dict[str, bool]:
    return {name: getattr(cfg.model, name) for name in MODULE_FLAGS}


def test_ladder_names_all_resolve():
    for name, _, _ in LADDER:
        assert build_rung(name, model=dict(SMALL)) is not None


def test_unknown_rung_raises():
    with pytest.raises(ValueError, match="unknown rung"):
        build_rung("not_a_rung")


def test_baseline_uses_no_actuator():
    cfg = plain_baseline_config(model=dict(SMALL))
    assert not any(flags_of(cfg).values())


def test_minimal_rungs_enable_exactly_one_actuator():
    gate = flags_of(minimal_gate_config(model=dict(SMALL)))
    recall = flags_of(minimal_recall_config(model=dict(SMALL)))
    assert sum(gate.values()) == 1 and gate["use_depth_gate"]
    assert sum(recall.values()) == 1 and recall["use_embedding_reinjection"]


def test_each_rung_adds_machinery_monotonically():
    """Walking up the ladder never removes a module."""
    ordered = ["plain_baseline", "minimal_pair", "plus_sequence", "plus_pid"]
    previous: set[str] = set()
    for name in ordered:
        active = {k for k, v in flags_of(build_rung(name, model=dict(SMALL))).items() if v}
        assert previous <= active, f"{name} dropped {previous - active}"
        previous = active


def test_curriculum_control_is_actually_off():
    """Below the curriculum rung, everything must be live almost immediately."""
    cfg = build_rung("plus_pid", model=dict(SMALL))
    state = CurriculumScheduler(cfg.curriculum).step(10)
    assert state.stage == 4
    assert state.depth_gate_enabled
    assert state.span_ctrl_enabled
    assert state.align_bias_enabled
    # Nothing anneals: tau and the gate target are constants.
    early = CurriculumScheduler(cfg.curriculum).step(0)
    assert early.tau == pytest.approx(state.tau)
    assert early.g_target == pytest.approx(state.g_target)


def test_curriculum_rung_really_stages():
    cfg = build_rung(
        "plus_curriculum", model=dict(SMALL),
        curriculum={"stage_1_start": 100, "stage_2_start": 200,
                    "stage_3_start": 300, "stage_4_start": 400},
    )
    sched = CurriculumScheduler(cfg.curriculum)
    assert sched.step(0).stage == 0
    assert not sched.step(0).depth_gate_enabled
    assert sched.step(250).span_ctrl_enabled
    assert not sched.step(250).align_bias_enabled


def test_regularizer_control_is_actually_off():
    for name in ("minimal_gate", "minimal_pair", "plus_sequence", "plus_pid",
                 "plus_curriculum"):
        cfg = build_rung(name, model=dict(SMALL))
        assert cfg.lambda_budget == 0.0, name
        assert cfg.lambda_gate == 0.0, name

    full = build_rung("full_system", model=dict(SMALL))
    assert full.lambda_budget > 0.0
    assert full.lambda_gate > 0.0


def test_budget_weight_stays_zero_across_the_whole_schedule():
    """The budget weight is annealed, so check the whole schedule.

    A control rung must have zero budget weight at every step, not merely at
    step 0, or the comparison against the rungs above it is not clean.
    """
    cfg = build_rung("plus_pid", model=dict(SMALL))
    sched = CurriculumScheduler(cfg.curriculum)
    for step in (0, 1, 5, 50, 5000):
        assert sched.step(step).lambda_budget == pytest.approx(0.0)


@pytest.mark.parametrize("name", [n for n, _, _ in LADDER])
def test_every_rung_runs_a_forward_and_backward(name):
    cfg = build_rung(name, model=dict(SMALL))
    model = LongitudinalTransformer(cfg.model)
    ids = torch.randint(0, 48, (2, 10))
    out = model(ids, targets=ids)
    assert torch.isfinite(out.loss)
    out.loss.backward()
    assert any(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in model.parameters()
    )


def test_no_curriculum_boundaries_are_strictly_increasing():
    """CurriculumConfig rejects ties, so the control must pack, not flatten."""
    bounds = no_curriculum_boundaries()
    values = [bounds[f"stage_{i}_start"] for i in range(5)]
    assert values == sorted(values)
    assert len(set(values)) == len(values)
