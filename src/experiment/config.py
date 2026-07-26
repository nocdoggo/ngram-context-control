"""ExperimentConfig — top-level experiment configuration."""

from __future__ import annotations

from dataclasses import dataclass

from src.longitudinal_attention.config import LongitudinalConfig
from src.training.curriculum import CurriculumConfig


@dataclass
class ExperimentConfig:
    """Top-level experiment configuration.

    Combines model config, curriculum config, optimizer settings,
    data settings, loss weights, logging intervals, and diagnostics.

    Kept verbatim from the full codebase so that the ablation factories in
    ``src/experiment/ablations.py`` resolve exactly as they do in the paper's
    runs. The distributed / mixed-precision / resilience fields at the bottom
    are consumed by the production trainer, which is not part of this core
    release — ``examples/train_demo.py`` reads only the model, curriculum,
    optimizer, and loss-weight fields.
    """

    # Model
    model: LongitudinalConfig = None  # type: ignore[assignment]

    # Curriculum
    curriculum: CurriculumConfig = None  # type: ignore[assignment]

    # Optimizer
    lr: float = 3e-4
    min_lr_ratio: float = 0.0
    weight_decay: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    warmup_steps: int = 100
    max_steps: int = 10000
    max_grad_norm: float = 1.0

    # Data
    seq_len: int = 256
    batch_size: int = 32
    num_workers: int = 0
    prefetch_factor: int | None = None
    dataset_name: str | None = None
    tokenizer_name: str | None = None
    tokenizer_path: str | None = None
    # When set, the trainer reads pre-tokenized uint16 shards from this dir
    # via MemmapTokenDataset instead of streaming + tokenizing on the fly.
    tokens_dir: str | None = None

    # Loss weights
    lambda_budget: float = 0.01
    lambda_gate: float = 0.01

    # Logging
    log_interval: int = 10
    eval_interval: int = 100
    checkpoint_interval: int = 1000
    checkpoint_dir: str = "checkpoints"

    # Diagnostics
    diagnostic_window: int = 100

    # Reproducibility
    seed: int = 42

    # Distributed / mixed-precision infrastructure
    gradient_accumulation_steps: int = 1
    distributed_strategy: str = "auto"        # auto | single | data_parallel | fsdp
    mixed_precision: str = "fp32"             # fp32 | bf16 | fp16
    activation_checkpointing: bool = False
    resume_from: str | None = None

    # Progressive-queueing / resilience — opt-in, since non-isolated
    # ``checkpoint_dir`` would otherwise pull in stale state across runs.
    auto_resume: bool = False                 # scan checkpoint_dir for latest step_N.pt
    heartbeat_path: str | None = None         # per-step progress JSON (atomic write)
    heartbeat_interval: int = 1               # write heartbeat every N steps (1 = every step)
    max_wall_clock_seconds: float | None = None  # stop after this much time in train()
    checkpoint_wall_seconds: float | None = None  # force a checkpoint every N seconds (timer)
    enable_tf32: bool = True                  # Hopper/Ampere tensor core speedup
    compile_model: bool = False               # torch.compile after FSDP wrap (opt-in)
    compile_mode: str = "default"             # default | reduce-overhead | max-autotune

    def __post_init__(self) -> None:
        if self.model is None:
            self.model = LongitudinalConfig()
        if self.curriculum is None:
            self.curriculum = CurriculumConfig()
        if self.gradient_accumulation_steps < 1:
            raise ValueError(
                "gradient_accumulation_steps must be >= 1, "
                f"got {self.gradient_accumulation_steps}"
            )
        if self.distributed_strategy not in (
            "auto", "single", "data_parallel", "fsdp",
        ):
            raise ValueError(
                "distributed_strategy must be one of "
                "'auto' | 'single' | 'data_parallel' | 'fsdp', "
                f"got {self.distributed_strategy!r}"
            )
        if self.mixed_precision not in ("fp32", "bf16", "fp16"):
            raise ValueError(
                "mixed_precision must be one of 'fp32' | 'bf16' | 'fp16', "
                f"got {self.mixed_precision!r}"
            )
        if not 0.0 <= self.min_lr_ratio <= 1.0:
            raise ValueError(
                f"min_lr_ratio must be in [0, 1], got {self.min_lr_ratio}"
            )
