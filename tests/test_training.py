"""Tests for the Training Objective and Staged Curriculum module (Module 8).

Covers property-based tests and unit tests for BudgetLoss, GateLoss,
CombinedLoss, CurriculumConfig, CurriculumState, and CurriculumScheduler.
"""

import torch
import torch.nn as nn
import pytest
from hypothesis import given, settings, assume
import hypothesis.strategies as st

from src.training.losses import (
    BudgetLoss,
    CombinedLoss,
    CombinedLossOutput,
    GateLoss,
)
from src.training.curriculum import (
    CurriculumConfig,
    CurriculumScheduler,
    CurriculumState,
)


# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------

@st.composite
def valid_curriculum_config(draw):
    """Generate a valid CurriculumConfig with strictly increasing boundaries."""
    s0 = draw(st.integers(min_value=0, max_value=100))
    s1 = draw(st.integers(min_value=s0 + 1, max_value=s0 + 5000))
    s2 = draw(st.integers(min_value=s1 + 1, max_value=s1 + 10000))
    s3 = draw(st.integers(min_value=s2 + 1, max_value=s2 + 15000))
    s4 = draw(st.integers(min_value=s3 + 1, max_value=s3 + 15000))
    return CurriculumConfig(
        stage_0_start=s0, stage_1_start=s1, stage_2_start=s2,
        stage_3_start=s3, stage_4_start=s4,
    )


# ---------------------------------------------------------------------------
# Property-based tests: Loss modules
# ---------------------------------------------------------------------------


# Feature: training-framework, Property 1: BudgetLoss formula correctness (Eq. 17)
# Validates: Requirements 1.1, 1.2
@given(
    batch=st.integers(min_value=1, max_value=4),
    seq_len=st.integers(min_value=1, max_value=16),
    num_heads=st.integers(min_value=1, max_value=4),
)
@settings(max_examples=200, deadline=None)
def test_property_budget_loss_formula(
    batch: int, seq_len: int, num_heads: int,
) -> None:
    """**Validates: Requirements 1.1, 1.2**"""
    span_values = torch.rand(batch, seq_len, num_heads) * 10.0
    s_max = torch.rand(num_heads) * 99.0 + 1.0  # in [1, 100]

    module = BudgetLoss(eps=1e-8)
    result = module(span_values, s_max)

    # Independent computation
    expected = (span_values / (s_max.unsqueeze(0).unsqueeze(0) + 1e-8)).mean()

    assert result.shape == ()
    assert torch.allclose(result, expected, atol=1e-5), (
        f"BudgetLoss mismatch: {result.item()} vs {expected.item()}"
    )


# Feature: training-framework, Property 2: GateLoss formula correctness (Eq. 18)
# Validates: Requirements 2.1, 2.2
@given(
    batch=st.integers(min_value=1, max_value=4),
    seq_len=st.integers(min_value=1, max_value=16),
    num_layers=st.integers(min_value=1, max_value=4),
    g_target=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
)
@settings(max_examples=200, deadline=None)
def test_property_gate_loss_formula(
    batch: int, seq_len: int, num_layers: int, g_target: float,
) -> None:
    """**Validates: Requirements 2.1, 2.2**"""
    gate_values = [torch.rand(batch, seq_len) for _ in range(num_layers)]

    module = GateLoss()
    result = module(gate_values, g_target)

    # Independent computation
    stacked = torch.stack(gate_values, dim=0)
    expected = ((stacked - g_target) ** 2).mean()

    assert result.shape == ()
    assert torch.allclose(result, expected, atol=1e-5), (
        f"GateLoss mismatch: {result.item()} vs {expected.item()}"
    )


# Feature: training-framework, Property 3: CombinedLoss formula correctness (Eq. 16)
# Validates: Requirements 3.1, 3.3
@given(
    batch=st.integers(min_value=1, max_value=3),
    seq_len=st.integers(min_value=1, max_value=8),
    num_heads=st.integers(min_value=1, max_value=4),
    num_layers=st.integers(min_value=1, max_value=3),
    lambda_budget=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
    lambda_gate=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
    g_target=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
)
@settings(max_examples=200, deadline=None)
def test_property_combined_loss_formula(
    batch: int, seq_len: int, num_heads: int, num_layers: int,
    lambda_budget: float, lambda_gate: float, g_target: float,
) -> None:
    """**Validates: Requirements 3.1, 3.3**"""
    lm_loss = torch.rand(1).squeeze() * 10.0
    span_values = torch.rand(batch, seq_len, num_heads) * 10.0
    s_max = torch.rand(num_heads) * 99.0 + 1.0
    gate_values = [torch.rand(batch, seq_len) for _ in range(num_layers)]

    module = CombinedLoss(lambda_budget=lambda_budget, lambda_gate=lambda_gate)
    out = module(lm_loss, span_values, s_max, gate_values, g_target)

    assert isinstance(out, CombinedLossOutput)

    # Independent sub-loss computation
    expected_budget = (span_values / (s_max.unsqueeze(0).unsqueeze(0) + 1e-8)).mean()
    stacked = torch.stack(gate_values, dim=0)
    expected_gate = ((stacked - g_target) ** 2).mean()
    expected_combined = lm_loss + lambda_budget * expected_budget + lambda_gate * expected_gate

    # CombinedLoss short-circuits BudgetLoss when lambda_budget == 0 (the
    # diagnostic field then reports 0 contribution). That path is exercised
    # by FSDP runs where ``s_max`` may be unreadable on non-owning ranks.
    if lambda_budget > 0.0:
        assert torch.allclose(out.budget_loss, expected_budget, atol=1e-5)
    else:
        assert float(out.budget_loss) == 0.0
    assert torch.allclose(out.gate_loss, expected_gate, atol=1e-5)
    assert torch.allclose(out.loss, expected_combined, atol=1e-4), (
        f"Combined loss mismatch: {out.loss.item()} vs {expected_combined.item()}"
    )
    assert torch.allclose(out.lm_loss, lm_loss)


# Feature: training-framework, Property 4: All losses are differentiable
# Validates: Requirements 1.3, 2.3, 3.4
@given(
    batch=st.integers(min_value=1, max_value=3),
    seq_len=st.integers(min_value=1, max_value=8),
    num_heads=st.integers(min_value=1, max_value=4),
    num_layers=st.integers(min_value=1, max_value=3),
)
@settings(max_examples=200, deadline=None)
def test_property_all_losses_differentiable(
    batch: int, seq_len: int, num_heads: int, num_layers: int,
) -> None:
    """**Validates: Requirements 1.3, 2.3, 3.4**"""
    lm_loss = torch.tensor(2.0, requires_grad=True)
    span_values = torch.rand(batch, seq_len, num_heads, requires_grad=True)
    s_max = torch.rand(num_heads) * 99.0 + 1.0
    gate_values = [
        torch.rand(batch, seq_len, requires_grad=True) for _ in range(num_layers)
    ]

    module = CombinedLoss(lambda_budget=0.5, lambda_gate=0.5)
    out = module(lm_loss, span_values, s_max, gate_values, g_target=0.7)
    out.loss.backward()

    assert span_values.grad is not None, "No gradient on span_values"
    for i, gv in enumerate(gate_values):
        assert gv.grad is not None, f"No gradient on gate_values[{i}]"
    assert lm_loss.grad is not None, "No gradient on lm_loss"


# ---------------------------------------------------------------------------
# Property-based tests: Curriculum scheduler
# ---------------------------------------------------------------------------


# Feature: training-framework, Property 8: Config validation rejects invalid boundaries
# Validates: Requirements 4.4
@given(data=st.data())
@settings(max_examples=200, deadline=None)
def test_property_config_rejects_invalid_boundaries(data: st.DataObject) -> None:
    """**Validates: Requirements 4.4**"""
    # Generate 5 integers that are NOT strictly increasing
    vals = data.draw(st.lists(st.integers(min_value=0, max_value=50000), min_size=5, max_size=5))
    # Ensure at least one pair is not strictly increasing
    is_strictly_increasing = all(vals[i] < vals[i + 1] for i in range(4))
    assume(not is_strictly_increasing)

    with pytest.raises(ValueError, match="strictly increasing"):
        CurriculumConfig(
            stage_0_start=vals[0], stage_1_start=vals[1],
            stage_2_start=vals[2], stage_3_start=vals[3],
            stage_4_start=vals[4],
        )


# Feature: training-framework, Property 5: Stage transition correctness
# Validates: Requirements 6.1, 6.2, 6.3, 6.4, 6.5, 8.1
@given(
    cfg=valid_curriculum_config(),
    step=st.integers(min_value=0, max_value=60000),
)
@settings(max_examples=200, deadline=None)
def test_property_stage_transitions(cfg: CurriculumConfig, step: int) -> None:
    """**Validates: Requirements 6.1, 6.2, 6.3, 6.4, 6.5, 8.1**"""
    scheduler = CurriculumScheduler(cfg)
    state = scheduler.step(step)

    # Determine expected stage
    if step >= cfg.stage_4_start:
        expected_stage = 4
    elif step >= cfg.stage_3_start:
        expected_stage = 3
    elif step >= cfg.stage_2_start:
        expected_stage = 2
    elif step >= cfg.stage_1_start:
        expected_stage = 1
    else:
        expected_stage = 0

    assert state.stage == expected_stage
    assert state.step == step

    # Check flags match stage
    assert state.depth_gate_enabled == (expected_stage >= 1)
    assert state.span_ctrl_enabled == (expected_stage >= 2)
    assert state.align_bias_enabled == (expected_stage >= 3)
    assert state.quantization_enabled == (expected_stage >= 4)


# Feature: training-framework, Property 6: Annealing monotonicity
# Validates: Requirements 7.1, 7.2, 7.3, 7.4
@given(
    cfg=valid_curriculum_config(),
    data=st.data(),
)
@settings(max_examples=200, deadline=None)
def test_property_annealing_monotonicity(
    cfg: CurriculumConfig, data: st.DataObject,
) -> None:
    """**Validates: Requirements 7.1, 7.2, 7.3, 7.4**"""
    scheduler = CurriculumScheduler(cfg)

    # Pick two steps s1 < s2 within the full range
    s1 = data.draw(st.integers(min_value=0, max_value=cfg.stage_4_start + 1000))
    s2 = data.draw(st.integers(min_value=s1, max_value=cfg.stage_4_start + 1000))

    state1 = scheduler.step(s1)
    state2 = scheduler.step(s2)

    # tau: non-increasing (decreasing in Stage 2)
    assert state1.tau >= state2.tau - 1e-9, (
        f"tau not non-increasing: tau({s1})={state1.tau} > tau({s2})={state2.tau}"
    )

    # lambda_budget: non-decreasing (increasing in Stage 2)
    assert state1.lambda_budget <= state2.lambda_budget + 1e-9, (
        f"lambda_budget not non-decreasing: lb({s1})={state1.lambda_budget} > lb({s2})={state2.lambda_budget}"
    )

    # g_target: non-increasing (decreasing in Stages 1-2)
    assert state1.g_target >= state2.g_target - 1e-9, (
        f"g_target not non-increasing: gt({s1})={state1.g_target} > gt({s2})={state2.g_target}"
    )

    # beta1: non-decreasing (increasing in Stage 3)
    assert state1.beta1 <= state2.beta1 + 1e-9, (
        f"beta1 not non-decreasing: b1({s1})={state1.beta1} > b1({s2})={state2.beta1}"
    )


# Feature: training-framework, Property 7: Scheduler statelessness (idempotence)
# Validates: Requirements 8.2
@given(
    cfg=valid_curriculum_config(),
    step=st.integers(min_value=0, max_value=60000),
)
@settings(max_examples=200, deadline=None)
def test_property_scheduler_statelessness(
    cfg: CurriculumConfig, step: int,
) -> None:
    """**Validates: Requirements 8.2**"""
    scheduler = CurriculumScheduler(cfg)
    state1 = scheduler.step(step)
    state2 = scheduler.step(step)

    assert state1.stage == state2.stage
    assert state1.step == state2.step
    assert state1.depth_gate_enabled == state2.depth_gate_enabled
    assert state1.span_ctrl_enabled == state2.span_ctrl_enabled
    assert state1.align_bias_enabled == state2.align_bias_enabled
    assert state1.quantization_enabled == state2.quantization_enabled
    assert state1.tau == state2.tau
    assert state1.lambda_budget == state2.lambda_budget
    assert state1.g_target == state2.g_target
    assert state1.beta1 == state2.beta1


# ---------------------------------------------------------------------------
# Unit tests (Task 6.1)
# ---------------------------------------------------------------------------


class TestModuleTypes:
    """Loss modules are nn.Module subclasses. Validates: Requirements 1.1, 2.1, 3.1."""

    def test_budget_loss_is_module(self) -> None:
        assert isinstance(BudgetLoss(), nn.Module)

    def test_gate_loss_is_module(self) -> None:
        assert isinstance(GateLoss(), nn.Module)

    def test_combined_loss_is_module(self) -> None:
        assert isinstance(CombinedLoss(), nn.Module)


class TestCurriculumConfigDefaults:
    """CurriculumConfig has sensible defaults. Validates: Requirement 4.3."""

    def test_defaults(self) -> None:
        cfg = CurriculumConfig()
        assert cfg.stage_0_start == 0
        assert cfg.stage_1_start == 1000
        assert cfg.stage_2_start == 5000
        assert cfg.stage_3_start == 15000
        assert cfg.stage_4_start == 25000
        assert cfg.tau_start == 5.0
        assert cfg.tau_end == 0.1
        assert cfg.g_target_start == 0.9
        assert cfg.g_target_end == 0.5
        assert cfg.beta1_max == 1.0

    def test_valid_construction(self) -> None:
        """Default config passes validation."""
        cfg = CurriculumConfig()
        assert cfg.stage_0_start < cfg.stage_1_start < cfg.stage_2_start


class TestCurriculumStateFields:
    """CurriculumState has all expected fields. Validates: Requirements 5.1, 5.2."""

    def test_fields_exist(self) -> None:
        state = CurriculumState(
            stage=0, step=0,
            depth_gate_enabled=False, span_ctrl_enabled=False,
            align_bias_enabled=False, quantization_enabled=False,
            tau=5.0, lambda_budget=0.001, g_target=0.9, beta1=0.0,
        )
        assert state.stage == 0
        assert state.step == 0
        assert state.depth_gate_enabled is False
        assert state.tau == 5.0
        assert state.lambda_budget == 0.001
        assert state.g_target == 0.9
        assert state.beta1 == 0.0


class TestCombinedLossConstructor:
    """CombinedLoss accepts lambda parameters. Validates: Requirement 3.2."""

    def test_accepts_lambdas(self) -> None:
        module = CombinedLoss(lambda_budget=0.1, lambda_gate=0.2)
        assert module.lambda_budget == 0.1
        assert module.lambda_gate == 0.2

    def test_defaults_zero(self) -> None:
        module = CombinedLoss()
        assert module.lambda_budget == 0.0
        assert module.lambda_gate == 0.0


class TestEdgeCases:
    """Edge case tests. Validates: Requirements 1.5, 2.4, 2.5, 9.2, 9.3, 9.4."""

    def test_zero_span_values(self) -> None:
        """Zero span_values → zero budget loss. Validates: Requirement 9.2."""
        span_values = torch.zeros(2, 4, 3)
        s_max = torch.ones(3) * 100.0
        result = BudgetLoss()(span_values, s_max)
        assert torch.allclose(result, torch.tensor(0.0), atol=1e-7)

    def test_gate_equals_target(self) -> None:
        """gate_values == g_target → zero gate loss. Validates: Requirement 9.3."""
        gate_values = [torch.full((2, 4), 0.7), torch.full((2, 4), 0.7)]
        result = GateLoss()(gate_values, g_target=0.7)
        assert torch.allclose(result, torch.tensor(0.0), atol=1e-7)

    def test_all_losses_zero(self) -> None:
        """All losses zero → zero combined loss. Validates: Requirement 9.4."""
        lm_loss = torch.tensor(0.0)
        span_values = torch.zeros(1, 1, 1)
        s_max = torch.ones(1)
        gate_values = [torch.full((1, 1), 0.5)]
        module = CombinedLoss(lambda_budget=1.0, lambda_gate=1.0)
        out = module(lm_loss, span_values, s_max, gate_values, g_target=0.5)
        assert torch.allclose(out.loss, torch.tensor(0.0), atol=1e-7)

    def test_single_head(self) -> None:
        """Single head span_values. Validates: Requirement 1.5."""
        span_values = torch.rand(2, 4, 1)
        s_max = torch.tensor([50.0])
        result = BudgetLoss()(span_values, s_max)
        assert result.shape == ()
        assert result.isfinite()

    def test_single_layer_gate(self) -> None:
        """Single layer gate_values. Validates: Requirement 2.4."""
        gate_values = [torch.rand(2, 4)]
        result = GateLoss()(gate_values, g_target=0.5)
        assert result.shape == ()
        assert result.isfinite()

    def test_g_target_zero(self) -> None:
        """g_target=0.0 degenerate case. Validates: Requirement 2.5."""
        gate_values = [torch.rand(2, 4)]
        result = GateLoss()(gate_values, g_target=0.0)
        # Should be mean(g^2)
        expected = (torch.stack(gate_values) ** 2).mean()
        assert torch.allclose(result, expected, atol=1e-5)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_cuda_device_placement(self) -> None:
        """Loss modules work on CUDA. Validates: Requirement 9.1."""
        span_values = torch.rand(2, 4, 3).cuda()
        s_max = torch.rand(3).cuda() + 1.0
        gate_values = [torch.rand(2, 4).cuda()]
        lm_loss = torch.tensor(1.0).cuda()

        budget = BudgetLoss()(span_values, s_max)
        assert budget.device.type == "cuda"

        gate = GateLoss()(gate_values, g_target=0.5)
        assert gate.device.type == "cuda"

        combined = CombinedLoss(lambda_budget=0.1, lambda_gate=0.1)
        out = combined(lm_loss, span_values, s_max, gate_values, g_target=0.5)
        assert out.loss.device.type == "cuda"
