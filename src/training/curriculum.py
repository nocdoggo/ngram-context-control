"""Staged training curriculum scheduler (Section 3.8).

CurriculumConfig  — configuration for the 5-stage curriculum.
CurriculumState   — snapshot of curriculum at a given training step.
CurriculumScheduler — stateless scheduler mapping (config, step) → state.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CurriculumConfig:
    """Configuration for the staged training curriculum (Section 3.8).

    Stage boundaries are in training steps. Annealing parameters define
    the start/end values for linearly interpolated hyperparameters.
    """

    # Stage boundaries (training steps)
    stage_0_start: int = 0
    stage_1_start: int = 1000
    stage_2_start: int = 5000
    stage_3_start: int = 15000
    stage_4_start: int = 25000

    # Annealing: SpanCtrl temperature (Stage 2, decreasing)
    tau_start: float = 5.0
    tau_end: float = 0.1

    # Annealing: budget weight (Stage 2, increasing)
    lambda_budget_start: float = 0.001
    lambda_budget_end: float = 0.1

    # Annealing: gate target (Stages 1-2, decreasing)
    g_target_start: float = 0.9
    g_target_end: float = 0.5

    # Annealing: AlignBias strength (Stage 3, increasing from 0)
    beta1_max: float = 1.0

    def __post_init__(self) -> None:
        boundaries = [
            self.stage_0_start, self.stage_1_start,
            self.stage_2_start, self.stage_3_start,
            self.stage_4_start,
        ]
        for i in range(len(boundaries) - 1):
            if boundaries[i] >= boundaries[i + 1]:
                raise ValueError(
                    f"Stage boundaries must be strictly increasing: "
                    f"stage {i} start ({boundaries[i]}) >= "
                    f"stage {i + 1} start ({boundaries[i + 1]})"
                )


@dataclass
class CurriculumState:
    """Current curriculum state at a given training step."""

    stage: int
    step: int
    depth_gate_enabled: bool
    span_ctrl_enabled: bool
    align_bias_enabled: bool
    quantization_enabled: bool
    tau: float
    lambda_budget: float
    g_target: float
    beta1: float


class CurriculumScheduler:
    """Staged training curriculum scheduler (Section 3.8).

    Stateless: step(n) always returns the same result for the same config.
    Determines the current stage, module flags, and annealed hyperparameters.
    """

    def __init__(self, config: CurriculumConfig) -> None:
        self.config = config

    @staticmethod
    def _linear_anneal(
        step: int,
        start_step: int,
        end_step: int,
        start_val: float,
        end_val: float,
    ) -> float:
        """Linearly interpolate between start_val and end_val, clamped."""
        if end_step <= start_step:
            return end_val
        progress = (step - start_step) / (end_step - start_step)
        progress = max(0.0, min(1.0, progress))
        return start_val + progress * (end_val - start_val)

    def _get_stage(self, step: int) -> int:
        """Determine current stage from step."""
        cfg = self.config
        if step >= cfg.stage_4_start:
            return 4
        elif step >= cfg.stage_3_start:
            return 3
        elif step >= cfg.stage_2_start:
            return 2
        elif step >= cfg.stage_1_start:
            return 1
        else:
            return 0

    def step(self, step: int) -> CurriculumState:
        """Compute curriculum state for the given training step.

        Args:
            step: current training step (non-negative integer).
        Returns:
            CurriculumState with stage, flags, and annealed hyperparameters.
        """
        cfg = self.config
        stage = self._get_stage(step)

        # Module flags (Section 3.8)
        depth_gate_enabled = stage >= 1
        span_ctrl_enabled = stage >= 2
        align_bias_enabled = stage >= 3
        quantization_enabled = stage >= 4

        # Annealing: tau (Stage 2 only, decreasing)
        tau = self._linear_anneal(
            step, cfg.stage_2_start, cfg.stage_3_start,
            cfg.tau_start, cfg.tau_end,
        )

        # Annealing: lambda_budget (Stage 2 only, increasing)
        lambda_budget = self._linear_anneal(
            step, cfg.stage_2_start, cfg.stage_3_start,
            cfg.lambda_budget_start, cfg.lambda_budget_end,
        )

        # Annealing: g_target (Stages 1-2, decreasing)
        g_target = self._linear_anneal(
            step, cfg.stage_1_start, cfg.stage_3_start,
            cfg.g_target_start, cfg.g_target_end,
        )

        # Annealing: beta1 (Stage 3 only, increasing from 0)
        beta1 = self._linear_anneal(
            step, cfg.stage_3_start, cfg.stage_4_start,
            0.0, cfg.beta1_max,
        )

        return CurriculumState(
            stage=stage,
            step=step,
            depth_gate_enabled=depth_gate_enabled,
            span_ctrl_enabled=span_ctrl_enabled,
            align_bias_enabled=align_bias_enabled,
            quantization_enabled=quantization_enabled,
            tau=tau,
            lambda_budget=lambda_budget,
            g_target=g_target,
            beta1=beta1,
        )
