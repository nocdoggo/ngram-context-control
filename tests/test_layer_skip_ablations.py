"""Tests for layer skip ablation config factories.

Covers Property 14 and unit tests for skip ablation configs.
"""

from __future__ import annotations

import pytest
from hypothesis import given, settings
import hypothesis.strategies as st

from src.experiment.ablations import (
    skip_certainty_only_config,
    skip_iterm_only_config,
    skip_full_config,
    skip_sweep_config,
)


# ---------------------------------------------------------------------------
# Property-based tests
# ---------------------------------------------------------------------------


# Feature: certainty-layer-skip, Property 14: Sweep config factory produces correct tau
# Validates: Requirements 12.4
@given(
    tau=st.floats(min_value=0.01, max_value=0.99, allow_nan=False),
)
@settings(max_examples=200)
def test_property_sweep_config_tau(tau: float) -> None:
    """Property 14: skip_sweep_config(tau) produces config with correct tau."""
    cfg = skip_sweep_config(tau)
    assert cfg.model.use_layer_skip is True
    assert cfg.model.skip_tau == pytest.approx(tau)
    assert cfg.model.use_pid_controller is True


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------


class TestSkipAblationConfigs:
    """Unit tests for skip ablation config factories."""

    def test_skip_certainty_only(self) -> None:
        """Req 12.1: skip_certainty_only_config sets correct flags."""
        cfg = skip_certainty_only_config()
        assert cfg.model.use_layer_skip is True
        assert cfg.model.use_pid_controller is True
        assert cfg.model.use_depth_gate is True
        assert cfg.model.use_span_ctrl is True
        assert cfg.model.use_align_bias is True

    def test_skip_iterm_only(self) -> None:
        """Req 12.2: skip_iterm_only_config sets correct flags."""
        cfg = skip_iterm_only_config()
        assert cfg.model.use_layer_skip is True
        assert cfg.model.use_pid_controller is True

    def test_skip_full(self) -> None:
        """Req 12.3: skip_full_config sets correct flags."""
        cfg = skip_full_config()
        assert cfg.model.use_layer_skip is True
        assert cfg.model.use_pid_controller is True

    def test_skip_sweep_specific_tau(self) -> None:
        """Req 12.4: skip_sweep_config(0.6) produces tau=0.6."""
        cfg = skip_sweep_config(0.6)
        assert cfg.model.skip_tau == pytest.approx(0.6)
        assert cfg.model.use_layer_skip is True

    def test_skip_sweep_overrides(self) -> None:
        """skip_sweep_config accepts additional overrides."""
        cfg = skip_sweep_config(0.7, model={"num_layers": 6})
        assert cfg.model.skip_tau == pytest.approx(0.7)
        assert cfg.model.num_layers == 6
