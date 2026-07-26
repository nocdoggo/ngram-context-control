"""Tests for PID ablation config factories.

Verifies each factory produces the expected configuration values
and that no factory enables both PID and AEC simultaneously.
"""

from __future__ import annotations

import pytest

from src.experiment.ablations import (
    pid_no_feedback_config,
    pid_p_only_config,
    pid_pi_config,
    pid_pd_config,
    pid_full_config,
    ver_b_config,
)


class TestPIDAblationConfigs:
    """Unit tests for PID ablation config factories."""

    def test_pid_no_feedback(self) -> None:
        cfg = pid_no_feedback_config()
        assert cfg.model.use_pid_controller is False
        assert cfg.model.use_entropy_controller is False
        assert cfg.model.use_depth_gate is True
        assert cfg.model.use_span_ctrl is True
        assert cfg.model.use_align_bias is True

    def test_pid_p_only(self) -> None:
        cfg = pid_p_only_config()
        assert cfg.model.use_pid_controller is True
        assert cfg.model.use_entropy_controller is False

    def test_pid_pi(self) -> None:
        cfg = pid_pi_config()
        assert cfg.model.use_pid_controller is True
        assert cfg.model.use_entropy_controller is False

    def test_pid_pd(self) -> None:
        cfg = pid_pd_config()
        assert cfg.model.use_pid_controller is True
        assert cfg.model.use_entropy_controller is False

    def test_pid_full(self) -> None:
        cfg = pid_full_config()
        assert cfg.model.use_pid_controller is True
        assert cfg.model.use_entropy_controller is False

    def test_ver_b(self) -> None:
        cfg = ver_b_config()
        assert cfg.model.use_pid_controller is True
        assert cfg.model.use_entropy_controller is False
        assert cfg.model.use_embedding_reinjection is True
        assert cfg.model.use_depth_gate is True
        assert cfg.model.use_span_ctrl is True
        assert cfg.model.use_align_bias is True

    def test_no_factory_enables_both_pid_and_aec(self) -> None:
        """No ablation factory should enable both PID and AEC."""
        factories = [
            pid_no_feedback_config,
            pid_p_only_config,
            pid_pi_config,
            pid_pd_config,
            pid_full_config,
            ver_b_config,
        ]
        for factory in factories:
            cfg = factory()
            assert not (cfg.model.use_pid_controller and cfg.model.use_entropy_controller), (
                f"{factory.__name__} enables both PID and AEC"
            )

    def test_pid_configs_accept_overrides(self) -> None:
        """Ablation factories accept model overrides."""
        cfg = pid_full_config(model={"num_layers": 6, "d_model": 64})
        assert cfg.model.num_layers == 6
        assert cfg.model.d_model == 64
        assert cfg.model.use_pid_controller is True
