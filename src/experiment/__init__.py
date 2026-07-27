"""Experiment configuration — ablation ladder and top-level config dataclass.

This release ships the configuration surface only (``ExperimentConfig`` and the
ablation factories used for the paper's tables). The production training loop
(FSDP, activation checkpointing, streaming/memmap data, checkpoint resilience)
is part of the full release; see ``examples/train_demo.py`` for a compact
reference loop that exercises the same configs.
"""

from src.experiment.ablations import (
    align_bias_only_config,
    baseline_config,
    depth_gate_only_config,
    depth_gate_span_config,
    full_aec_ccei_config,
    full_aec_config,
    full_ccdc_config,
    full_ccei_config,
    full_framework_config,
    pid_exact_full_config,
    pid_full_config,
    pid_no_feedback_config,
    pid_p_only_config,
    pid_pd_config,
    pid_pi_config,
    skip_full_config,
    skip_sweep_config,
    ver_a_config,
    ver_b_config,
    ver_b_exact_config,
)
from src.experiment.complexity_ladder import LADDER, build_rung
from src.experiment.config import ExperimentConfig

__all__ = [
    "ExperimentConfig",
    "LADDER",
    "build_rung",
    "baseline_config",
    "depth_gate_only_config",
    "depth_gate_span_config",
    "align_bias_only_config",
    "full_framework_config",
    "full_aec_config",
    "full_ccei_config",
    "full_ccdc_config",
    "full_aec_ccei_config",
    "ver_a_config",
    "pid_no_feedback_config",
    "pid_p_only_config",
    "pid_pi_config",
    "pid_pd_config",
    "pid_full_config",
    "pid_exact_full_config",
    "ver_b_config",
    "ver_b_exact_config",
    "skip_full_config",
    "skip_sweep_config",
]
