"""Tests for the layer skip calibration utility.

Covers Properties 12, 13 and unit tests for calibrate_skip_threshold.
"""

from __future__ import annotations

import torch
import pytest
from hypothesis import given, settings
import hypothesis.strategies as st
from torch.utils.data import DataLoader, TensorDataset

from src.layer_skip.calibration import (
    calibrate_skip_threshold,
    recommend_tau,
)
from src.longitudinal_attention.config import LongitudinalConfig
from src.longitudinal_attention.model import LongitudinalTransformer


def _make_skip_config(**overrides) -> LongitudinalConfig:
    """Create a small config with layer skip + PID enabled."""
    defaults = dict(
        vocab_size=100,
        d_model=32,
        num_heads=4,
        num_kv_heads=4,
        d_ff=64,
        num_layers=2,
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


# ---------------------------------------------------------------------------
# Property-based tests
# ---------------------------------------------------------------------------


# Feature: certainty-layer-skip, Property 12: Calibration output sorted by tau
# Validates: Requirements 8.3
@given(
    taus=st.lists(
        st.floats(min_value=0.1, max_value=0.95, allow_nan=False),
        min_size=2,
        max_size=5,
    ),
)
@settings(max_examples=50, deadline=None)
def test_property_calibration_sorted_by_tau(taus: list[float]) -> None:
    """Property 12: Calibration results are sorted by tau ascending."""
    torch.manual_seed(42)
    cfg = _make_skip_config(num_layers=2)
    model = LongitudinalTransformer(cfg)
    model.eval()

    # Small dataset
    data = TensorDataset(torch.randint(0, 100, (4, 8)))
    loader = DataLoader(data, batch_size=2)

    results = calibrate_skip_threshold(
        model, loader, tau_candidates=taus, device="cpu",
    )

    # Check sorted by tau ascending
    tau_values = [r[0] for r in results]
    assert tau_values == sorted(tau_values), f"Not sorted: {tau_values}"


# Feature: certainty-layer-skip, Property 13: Calibration recommendation selects lowest valid tau
# Validates: Requirements 8.5
@given(
    baseline_ppl=st.floats(min_value=1.0, max_value=100.0, allow_nan=False),
    max_deg=st.floats(min_value=0.001, max_value=0.1, allow_nan=False),
)
@settings(max_examples=200)
def test_property_recommend_lowest_valid_tau(
    baseline_ppl: float,
    max_deg: float,
) -> None:
    """Property 13: recommend_tau returns lowest tau within degradation bound."""
    # Build synthetic results: lower tau → higher ppl (more skipping = more degradation)
    results = [
        (0.5, baseline_ppl * 1.05, 0.4),  # 5% degradation
        (0.6, baseline_ppl * 1.02, 0.3),  # 2% degradation
        (0.7, baseline_ppl * 1.005, 0.2), # 0.5% degradation
        (0.8, baseline_ppl * 1.001, 0.1), # 0.1% degradation
        (0.9, baseline_ppl * 1.0, 0.05),  # 0% degradation
    ]

    rec = recommend_tau(results, baseline_ppl, max_deg)

    if rec is not None:
        # Verify it's within bound
        matching = [(t, p, s) for t, p, s in results if t == rec]
        assert len(matching) == 1
        _, ppl, _ = matching[0]
        assert (ppl - baseline_ppl) / baseline_ppl <= max_deg + 1e-9

        # Verify it's the lowest valid
        for t, p, _ in results:
            if t < rec:
                assert (p - baseline_ppl) / baseline_ppl > max_deg


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------


class TestCalibrationUnit:
    """Unit tests for calibration utility."""

    def test_calibration_returns_valid_results(self) -> None:
        """Req 8.2, 8.3: Calibration returns sorted (tau, ppl, skip_rate) tuples."""
        torch.manual_seed(42)
        cfg = _make_skip_config(num_layers=2)
        model = LongitudinalTransformer(cfg)
        model.eval()

        data = TensorDataset(torch.randint(0, 100, (4, 8)))
        loader = DataLoader(data, batch_size=2)

        results = calibrate_skip_threshold(
            model, loader, tau_candidates=[0.5, 0.7, 0.9], device="cpu",
        )

        assert len(results) == 3
        for tau, ppl, skip_rate in results:
            assert 0.0 < tau < 1.0
            assert ppl > 0
            assert 0.0 <= skip_rate <= 1.0

        # Sorted by tau
        taus = [r[0] for r in results]
        assert taus == sorted(taus)

    def test_default_tau_candidates(self) -> None:
        """Default candidates are [0.5, 0.6, 0.7, 0.8, 0.9]."""
        torch.manual_seed(42)
        cfg = _make_skip_config(num_layers=2)
        model = LongitudinalTransformer(cfg)
        model.eval()

        data = TensorDataset(torch.randint(0, 100, (4, 8)))
        loader = DataLoader(data, batch_size=2)

        results = calibrate_skip_threshold(model, loader, device="cpu")
        assert len(results) == 5
        taus = [r[0] for r in results]
        assert taus == pytest.approx([0.5, 0.6, 0.7, 0.8, 0.9])
