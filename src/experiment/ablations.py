"""Ablation config factories — pre-defined ExperimentConfig constructors."""

from __future__ import annotations

from src.experiment.config import ExperimentConfig
from src.longitudinal_attention.config import LongitudinalConfig
from src.training.curriculum import CurriculumConfig


def _base_experiment_config(**overrides) -> ExperimentConfig:
    """Create a base ExperimentConfig with small defaults for toy experiments."""
    model_overrides = overrides.pop("model", {})
    curriculum_overrides = overrides.pop("curriculum", {})

    model_cfg = LongitudinalConfig(**model_overrides)
    curriculum_cfg = CurriculumConfig(**curriculum_overrides)

    return ExperimentConfig(
        model=model_cfg,
        curriculum=curriculum_cfg,
        **overrides,
    )


def baseline_config(**overrides) -> ExperimentConfig:
    """Ablation: baseline LongCat + embedding amplification (all modules disabled)."""
    model = overrides.pop("model", {})
    model.setdefault("use_depth_gate", False)
    model.setdefault("use_span_ctrl", False)
    model.setdefault("use_align_bias", False)
    return _base_experiment_config(model=model, **overrides)


def depth_gate_only_config(**overrides) -> ExperimentConfig:
    """Ablation: +DepthGate only."""
    model = overrides.pop("model", {})
    model.setdefault("use_depth_gate", True)
    model.setdefault("use_span_ctrl", False)
    model.setdefault("use_align_bias", False)
    return _base_experiment_config(model=model, **overrides)


def depth_gate_span_config(**overrides) -> ExperimentConfig:
    """Ablation: +DepthGate + SpanCtrl."""
    model = overrides.pop("model", {})
    model.setdefault("use_depth_gate", True)
    model.setdefault("use_span_ctrl", True)
    model.setdefault("use_align_bias", False)
    return _base_experiment_config(model=model, **overrides)

def align_bias_only_config(**overrides) -> ExperimentConfig:
    """Ablation: +AlignBias only."""
    model = overrides.pop("model", {})
    model.setdefault("use_depth_gate", False)
    model.setdefault("use_span_ctrl", False)
    model.setdefault("use_align_bias", True)
    return _base_experiment_config(model=model, **overrides)


def full_framework_config(**overrides) -> ExperimentConfig:
    """Ablation: full framework (DepthGate + SpanCtrl + AlignBias)."""
    model = overrides.pop("model", {})
    model.setdefault("use_depth_gate", True)
    model.setdefault("use_span_ctrl", True)
    model.setdefault("use_align_bias", True)
    return _base_experiment_config(model=model, **overrides)

# ---------------------------------------------------------------------------
# Extension module ablation configs (AEC, CCEI, CCDC)
# ---------------------------------------------------------------------------

def full_aec_config(**overrides) -> ExperimentConfig:
    """Extension: full framework + AEC (Attention Entropy Controller)."""
    model = overrides.pop("model", {})
    model.setdefault("use_depth_gate", True)
    model.setdefault("use_span_ctrl", True)
    model.setdefault("use_align_bias", True)
    model.setdefault("use_entropy_controller", True)
    return _base_experiment_config(model=model, **overrides)


def full_ccei_config(**overrides) -> ExperimentConfig:
    """Extension: full framework + CCEI (Embedding Re-injection)."""
    model = overrides.pop("model", {})
    model.setdefault("use_depth_gate", True)
    model.setdefault("use_span_ctrl", True)
    model.setdefault("use_align_bias", True)
    model.setdefault("use_embedding_reinjection", True)
    return _base_experiment_config(model=model, **overrides)


def full_ccdc_config(**overrides) -> ExperimentConfig:
    """Extension: full framework + CCDC (Dense Connections)."""
    model = overrides.pop("model", {})
    model.setdefault("use_depth_gate", True)
    model.setdefault("use_span_ctrl", True)
    model.setdefault("use_align_bias", True)
    model.setdefault("use_dense_connections", True)
    return _base_experiment_config(model=model, **overrides)


def full_aec_ccei_config(**overrides) -> ExperimentConfig:
    """Extension: full framework + AEC + CCEI."""
    model = overrides.pop("model", {})
    model.setdefault("use_depth_gate", True)
    model.setdefault("use_span_ctrl", True)
    model.setdefault("use_align_bias", True)
    model.setdefault("use_entropy_controller", True)
    model.setdefault("use_embedding_reinjection", True)
    return _base_experiment_config(model=model, **overrides)


def full_aec_ccdc_config(**overrides) -> ExperimentConfig:
    """Extension: full framework + AEC + CCDC."""
    model = overrides.pop("model", {})
    model.setdefault("use_depth_gate", True)
    model.setdefault("use_span_ctrl", True)
    model.setdefault("use_align_bias", True)
    model.setdefault("use_entropy_controller", True)
    model.setdefault("use_dense_connections", True)
    return _base_experiment_config(model=model, **overrides)


def full_ccei_ccdc_config(**overrides) -> ExperimentConfig:
    """Extension: full framework + CCEI + CCDC."""
    model = overrides.pop("model", {})
    model.setdefault("use_depth_gate", True)
    model.setdefault("use_span_ctrl", True)
    model.setdefault("use_align_bias", True)
    model.setdefault("use_embedding_reinjection", True)
    model.setdefault("use_dense_connections", True)
    return _base_experiment_config(model=model, **overrides)


def full_all_extensions_config(**overrides) -> ExperimentConfig:
    """Extension: full framework + AEC + CCEI + CCDC (everything enabled)."""
    model = overrides.pop("model", {})
    model.setdefault("use_depth_gate", True)
    model.setdefault("use_span_ctrl", True)
    model.setdefault("use_align_bias", True)
    model.setdefault("use_entropy_controller", True)
    model.setdefault("use_embedding_reinjection", True)
    model.setdefault("use_dense_connections", True)
    return _base_experiment_config(model=model, **overrides)



# ---------------------------------------------------------------------------
# Revision A: recommended configuration (AEC + CCEI)
# ---------------------------------------------------------------------------

def ver_a_config(**overrides) -> ExperimentConfig:
    """Revision A model: full framework + AEC + CCEI.

    This is the recommended configuration based on extension benchmark results.
    AEC+CCEI achieved the best perplexity (11.46, -5.8% vs full_framework baseline)
    at 10K steps on Shakespeare with the large model config.
    """
    return full_aec_ccei_config(**overrides)


# ---------------------------------------------------------------------------
# Revision B: PID Attention Controller ablation configs
# ---------------------------------------------------------------------------


def pid_no_feedback_config(**overrides) -> ExperimentConfig:
    """PID ablation: no feedback baseline (neither PID nor AEC).

    Tests static certainty only: c' = c (no entropy enrichment).
    """
    model = overrides.pop("model", {})
    model.setdefault("use_depth_gate", True)
    model.setdefault("use_span_ctrl", True)
    model.setdefault("use_align_bias", True)
    model.setdefault("use_pid_controller", False)
    model.setdefault("use_entropy_controller", False)
    return _base_experiment_config(model=model, **overrides)


def pid_p_only_config(**overrides) -> ExperimentConfig:
    """PID ablation: P-only controller (LSE-based AEC equivalent).

    Uses PID controller with wI=0 and wD=0 frozen, so only the
    proportional term (current-layer confusion) is active.
    Equivalent to AEC but using zero-cost LSE spread instead of
    Shannon entropy.

    Note: Freeze wI and wD after model construction by setting
    requires_grad=False on those parameters.
    """
    model = overrides.pop("model", {})
    model.setdefault("use_depth_gate", True)
    model.setdefault("use_span_ctrl", True)
    model.setdefault("use_align_bias", True)
    model.setdefault("use_pid_controller", True)
    model.setdefault("use_entropy_controller", False)
    return _base_experiment_config(model=model, **overrides)


def pid_pi_config(**overrides) -> ExperimentConfig:
    """PID ablation: PI controller (proportional + integral).

    Uses PID controller with wD=0 frozen, testing whether accumulated
    confusion history (I-term) adds value over P-only.

    Note: Freeze wD after model construction by setting
    requires_grad=False on that parameter.
    """
    model = overrides.pop("model", {})
    model.setdefault("use_depth_gate", True)
    model.setdefault("use_span_ctrl", True)
    model.setdefault("use_align_bias", True)
    model.setdefault("use_pid_controller", True)
    model.setdefault("use_entropy_controller", False)
    return _base_experiment_config(model=model, **overrides)


def pid_pd_config(**overrides) -> ExperimentConfig:
    """PID ablation: PD controller (proportional + derivative).

    Uses PID controller with wI=0 frozen, testing whether confusion
    trend (D-term) adds value over P-only.

    Note: Freeze wI after model construction by setting
    requires_grad=False on that parameter.
    """
    model = overrides.pop("model", {})
    model.setdefault("use_depth_gate", True)
    model.setdefault("use_span_ctrl", True)
    model.setdefault("use_align_bias", True)
    model.setdefault("use_pid_controller", True)
    model.setdefault("use_entropy_controller", False)
    return _base_experiment_config(model=model, **overrides)


def pid_full_config(**overrides) -> ExperimentConfig:
    """PID ablation: full PID controller (all terms learnable).

    All five parameters (wP, wI, wD, wc, b) are learnable.
    """
    model = overrides.pop("model", {})
    model.setdefault("use_depth_gate", True)
    model.setdefault("use_span_ctrl", True)
    model.setdefault("use_align_bias", True)
    model.setdefault("use_pid_controller", True)
    model.setdefault("use_entropy_controller", False)
    return _base_experiment_config(model=model, **overrides)


def ver_b_config(**overrides) -> ExperimentConfig:
    """Revision B model: full PID + all extensions (recommended Rev_B).

    Full PID controller with CCEI (embedding re-injection).
    Replaces AEC with zero-cost LSE spread proxy.
    """
    model = overrides.pop("model", {})
    model.setdefault("use_depth_gate", True)
    model.setdefault("use_span_ctrl", True)
    model.setdefault("use_align_bias", True)
    model.setdefault("use_pid_controller", True)
    model.setdefault("use_entropy_controller", False)
    model.setdefault("use_embedding_reinjection", True)
    return _base_experiment_config(model=model, **overrides)


def pid_exact_full_config(**overrides) -> ExperimentConfig:
    """PID ablation: full PID controller with exact Shannon entropy.

    Mirrors ``pid_full_config`` but swaps the LSE-spread proxy for exact
    Shannon entropy computed via the batched identity
    ``H = log_Z - E[scores]`` (~2-5% overhead). Used for the Tier 8b
    entropy comparison to verify the LSE proxy does not sacrifice
    perplexity relative to exact entropy.
    """
    model = overrides.pop("model", {})
    model.setdefault("use_depth_gate", True)
    model.setdefault("use_span_ctrl", True)
    model.setdefault("use_align_bias", True)
    model.setdefault("use_pid_controller", True)
    model.setdefault("use_entropy_controller", False)
    model.setdefault("entropy_mode", "exact")
    return _base_experiment_config(model=model, **overrides)


def ver_b_exact_config(**overrides) -> ExperimentConfig:
    """Revision B variant with exact Shannon entropy (Tier 8b comparison).

    Same as ``ver_b_config`` but with ``entropy_mode='exact'``. Pair with
    ``ver_b_config`` in an ablation to measure the LSE-proxy vs exact-entropy
    perplexity and wall-clock difference.
    """
    model = overrides.pop("model", {})
    model.setdefault("use_depth_gate", True)
    model.setdefault("use_span_ctrl", True)
    model.setdefault("use_align_bias", True)
    model.setdefault("use_pid_controller", True)
    model.setdefault("use_entropy_controller", False)
    model.setdefault("use_embedding_reinjection", True)
    model.setdefault("entropy_mode", "exact")
    return _base_experiment_config(model=model, **overrides)


# ---------------------------------------------------------------------------
# Layer Skip ablation configs (inference-only adaptive depth)
# ---------------------------------------------------------------------------


def skip_certainty_only_config(**overrides) -> ExperimentConfig:
    """Skip ablation: certainty signal only (w_I_skip frozen to 0).

    Isolates the enriched certainty signal for skip decisions.
    After construction, freeze w_I_skip on each layer's controller:
        for layer in model.layers:
            if layer.layer_skip_controller is not None:
                layer.layer_skip_controller.w_I_skip.requires_grad_(False)
                layer.layer_skip_controller.w_I_skip.data.zero_()
    """
    model = overrides.pop("model", {})
    model.setdefault("use_depth_gate", True)
    model.setdefault("use_span_ctrl", True)
    model.setdefault("use_align_bias", True)
    model.setdefault("use_pid_controller", True)
    model.setdefault("use_entropy_controller", False)
    model.setdefault("use_layer_skip", True)
    return _base_experiment_config(model=model, **overrides)


def skip_iterm_only_config(**overrides) -> ExperimentConfig:
    """Skip ablation: I-term signal only (w_skip frozen to 0).

    Isolates the PID I-term accumulator for skip decisions.
    After construction, freeze w_skip on each layer's controller:
        for layer in model.layers:
            if layer.layer_skip_controller is not None:
                layer.layer_skip_controller.w_skip.requires_grad_(False)
                layer.layer_skip_controller.w_skip.data.zero_()
    """
    model = overrides.pop("model", {})
    model.setdefault("use_depth_gate", True)
    model.setdefault("use_span_ctrl", True)
    model.setdefault("use_align_bias", True)
    model.setdefault("use_pid_controller", True)
    model.setdefault("use_entropy_controller", False)
    model.setdefault("use_layer_skip", True)
    return _base_experiment_config(model=model, **overrides)


def skip_full_config(**overrides) -> ExperimentConfig:
    """Skip ablation: full skip (both certainty and I-term signals).

    All skip parameters (w_skip, w_I_skip, b_skip) are learnable.
    """
    model = overrides.pop("model", {})
    model.setdefault("use_depth_gate", True)
    model.setdefault("use_span_ctrl", True)
    model.setdefault("use_align_bias", True)
    model.setdefault("use_pid_controller", True)
    model.setdefault("use_entropy_controller", False)
    model.setdefault("use_layer_skip", True)
    return _base_experiment_config(model=model, **overrides)


def skip_sweep_config(tau: float, **overrides) -> ExperimentConfig:
    """Skip ablation: specific tau for threshold sweep.

    Args:
        tau: Skip threshold in (0, 1).
    """
    model = overrides.pop("model", {})
    model.setdefault("use_depth_gate", True)
    model.setdefault("use_span_ctrl", True)
    model.setdefault("use_align_bias", True)
    model.setdefault("use_pid_controller", True)
    model.setdefault("use_entropy_controller", False)
    model.setdefault("use_layer_skip", True)
    model.setdefault("skip_tau", tau)
    return _base_experiment_config(model=model, **overrides)
