"""A complexity ladder from a minimal core to the full system.

The full framework has four actuators, a feedback controller, a staged
curriculum, two auxiliary regularizers and a deployment-time span
quantization. That is a lot of moving parts, and a fair reading is: how much of
the reported gain needs all of it?

This module answers that by construction. Each rung adds exactly one piece of
machinery to the one below it, so the marginal contribution of every piece of
"sophistication" is measurable, and the bottom rungs are simple enough to state
in a sentence:

    minimal_gate    the certainty signal gates the residual write. That is all.
    minimal_recall  the certainty signal scales embedding re-injection. That is all.

Both are single-actuator, single-signal configurations with **no curriculum and
no auxiliary losses** — nothing to tune beyond the learning rate. If the
conceptual advance is real, it should be visible there, and the rungs above
should refine rather than create it.

Two controls are worth naming explicitly:

* ``no_curriculum`` packs all stage boundaries into the first few steps so every
  enabled module is active from the start. It isolates whether staged
  introduction is doing work of its own.
* ``lambda_budget = lambda_gate = 0`` removes both regularizers, so the rungs
  below ``full_system`` measure the actuators under the plain language-modelling
  objective alone.
"""

from __future__ import annotations

from src.experiment.config import ExperimentConfig
from src.longitudinal_attention.config import LongitudinalConfig
from src.training.curriculum import CurriculumConfig


def no_curriculum_boundaries() -> dict[str, int]:
    """Stage boundaries that switch everything on immediately.

    ``CurriculumConfig`` requires strictly increasing boundaries, so the stages
    are packed into the first five steps rather than set equal. Annealed
    quantities are pinned by ``no_curriculum_anneal`` so nothing ramps.
    """
    return {f"stage_{i}_start": i for i in range(5)}


def no_curriculum_anneal(tau: float = 1.0, g_target: float = 0.7) -> dict[str, float]:
    """Pin every annealed hyperparameter so the schedule is a constant."""
    return {
        "tau_start": tau, "tau_end": tau,
        "g_target_start": g_target, "g_target_end": g_target,
        "lambda_budget_start": 0.0, "lambda_budget_end": 0.0,
        "beta1_max": 1.0,
    }


def _rung(
    *,
    model: dict | None = None,
    curriculum: dict | None = None,
    staged: bool = False,
    regularizers: bool = False,
    **overrides,
) -> ExperimentConfig:
    """Assemble one rung.

    Args:
        model: ``LongitudinalConfig`` overrides.
        curriculum: extra ``CurriculumConfig`` overrides.
        staged: keep the real staged curriculum. When False, all modules are
            active from the start and nothing anneals.
        regularizers: enable the budget and gate losses.
    """
    model_kwargs = dict(model or {})
    curriculum_kwargs = dict(curriculum or {})

    if not staged:
        for key, value in {
            **no_curriculum_boundaries(), **no_curriculum_anneal(),
        }.items():
            curriculum_kwargs.setdefault(key, value)

    if not regularizers:
        overrides.setdefault("lambda_budget", 0.0)
        overrides.setdefault("lambda_gate", 0.0)

    return ExperimentConfig(
        model=LongitudinalConfig(**model_kwargs),
        curriculum=CurriculumConfig(**curriculum_kwargs),
        **overrides,
    )


# --- rung 0: no use of the certainty signal at all -------------------------


def plain_baseline_config(**overrides) -> ExperimentConfig:
    """Rung 0. N-gram Transformer, certainty computed but never used."""
    model = overrides.pop("model", {})
    model.update(
        use_depth_gate=False, use_span_ctrl=False, use_align_bias=False,
        use_embedding_reinjection=False, use_entropy_controller=False,
        use_pid_controller=False, use_dense_connections=False,
    )
    return _rung(model=model, staged=False, regularizers=False, **overrides)


# --- rungs 1-2: one actuator, one signal, nothing else ---------------------


def minimal_gate_config(**overrides) -> ExperimentConfig:
    """Rung 1a. Certainty gates the residual write. Nothing else."""
    model = overrides.pop("model", {})
    model.update(
        use_depth_gate=True, use_span_ctrl=False, use_align_bias=False,
        use_embedding_reinjection=False, use_entropy_controller=False,
        use_pid_controller=False, use_dense_connections=False,
    )
    return _rung(model=model, staged=False, regularizers=False, **overrides)


def minimal_recall_config(**overrides) -> ExperimentConfig:
    """Rung 1b. Certainty scales embedding re-injection. Nothing else."""
    model = overrides.pop("model", {})
    model.update(
        use_depth_gate=False, use_span_ctrl=False, use_align_bias=False,
        use_embedding_reinjection=True, use_entropy_controller=False,
        use_pid_controller=False, use_dense_connections=False,
    )
    return _rung(model=model, staged=False, regularizers=False, **overrides)


def minimal_pair_config(**overrides) -> ExperimentConfig:
    """Rung 2. Both depth-axis actuators, still no curriculum or regularizers."""
    model = overrides.pop("model", {})
    model.update(
        use_depth_gate=True, use_span_ctrl=False, use_align_bias=False,
        use_embedding_reinjection=True, use_entropy_controller=False,
        use_pid_controller=False, use_dense_connections=False,
    )
    return _rung(model=model, staged=False, regularizers=False, **overrides)


# --- rung 3: add the sequence axis ----------------------------------------


def plus_sequence_config(**overrides) -> ExperimentConfig:
    """Rung 3. Adds SpanCtrl and AlignBias to the depth-axis pair."""
    model = overrides.pop("model", {})
    model.update(
        use_depth_gate=True, use_span_ctrl=True, use_align_bias=True,
        use_embedding_reinjection=True, use_entropy_controller=False,
        use_pid_controller=False, use_dense_connections=False,
    )
    return _rung(model=model, staged=False, regularizers=False, **overrides)


# --- rung 4: close the loop ----------------------------------------------


def plus_pid_config(**overrides) -> ExperimentConfig:
    """Rung 4. Adds the PID feedback controller."""
    model = overrides.pop("model", {})
    model.update(
        use_depth_gate=True, use_span_ctrl=True, use_align_bias=True,
        use_embedding_reinjection=True, use_entropy_controller=False,
        use_pid_controller=True, use_dense_connections=False,
    )
    return _rung(model=model, staged=False, regularizers=False, **overrides)


# --- rungs 5-6: the engineering ------------------------------------------


def plus_curriculum_config(**overrides) -> ExperimentConfig:
    """Rung 5. Same modules as rung 4, introduced by the staged curriculum."""
    model = overrides.pop("model", {})
    model.update(
        use_depth_gate=True, use_span_ctrl=True, use_align_bias=True,
        use_embedding_reinjection=True, use_entropy_controller=False,
        use_pid_controller=True, use_dense_connections=False,
    )
    return _rung(model=model, staged=True, regularizers=False, **overrides)


def full_system_config(**overrides) -> ExperimentConfig:
    """Rung 6. Rung 5 plus the budget and gate regularizers."""
    model = overrides.pop("model", {})
    model.update(
        use_depth_gate=True, use_span_ctrl=True, use_align_bias=True,
        use_embedding_reinjection=True, use_entropy_controller=False,
        use_pid_controller=True, use_dense_connections=False,
    )
    overrides.setdefault("lambda_budget", 0.01)
    overrides.setdefault("lambda_gate", 0.01)
    return _rung(model=model, staged=True, regularizers=True, **overrides)


# --- the ladder, in order ------------------------------------------------

LADDER: tuple[tuple[str, str, str], ...] = (
    ("plain_baseline", "plain_baseline_config",
     "certainty unused — reference point"),
    ("minimal_gate", "minimal_gate_config",
     "+ DepthGate only (one actuator, no curriculum, no regularizers)"),
    ("minimal_recall", "minimal_recall_config",
     "+ LocalRecall only (one actuator, no curriculum, no regularizers)"),
    ("minimal_pair", "minimal_pair_config",
     "+ both depth-axis actuators"),
    ("plus_sequence", "plus_sequence_config",
     "+ SpanCtrl and AlignBias (sequence axis)"),
    ("plus_pid", "plus_pid_config",
     "+ PID feedback controller"),
    ("plus_curriculum", "plus_curriculum_config",
     "+ staged curriculum (same modules as the rung below)"),
    ("full_system", "full_system_config",
     "+ budget and gate regularizers"),
)


def build_rung(name: str, **overrides) -> ExperimentConfig:
    """Construct a ladder rung by name."""
    import sys

    for rung_name, factory_name, _ in LADDER:
        if rung_name == name:
            return getattr(sys.modules[__name__], factory_name)(**overrides)
    raise ValueError(
        f"unknown rung {name!r}; expected one of "
        f"{tuple(n for n, _, _ in LADDER)}"
    )
