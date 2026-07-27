"""LongitudinalConfig — configuration for the full Longitudinal Attention model."""

from __future__ import annotations

from dataclasses import dataclass

from src.toy_transformer.config import TransformerConfig


@dataclass(frozen=True)
class LongitudinalConfig(TransformerConfig):
    """Extends TransformerConfig with all Longitudinal Attention parameters.

    Includes configuration for CertaintyController, SpanCtrl, AlignBias,
    DepthGate, module enable flags, and weight tying.
    """

    # CertaintyController
    d_u: int = 32

    # SpanCtrl
    s_min: float = 32.0
    s_max_init: float = 2048.0
    tau: float = 1.0

    # AlignBias
    beta0_init: float = 0.0
    beta1_init: float = 0.0
    content_align: bool = False

    # DepthGate
    g_min: float = 0.1
    theta_init: float = 2.0
    lambda_r_init: float = 1.0
    lambda_c_init: float = 0.5

    # Module enable flags (defaults for all layers)
    use_span_ctrl: bool = True
    use_align_bias: bool = True
    use_depth_gate: bool = True

    # Dense Connections (CCDC)
    use_dense_connections: bool = False

    # Attention Entropy Controller
    use_entropy_controller: bool = False
    entropy_eps: float = 1e-8

    # Embedding Re-injection (CCEI, called LocalRecall in the paper)
    use_embedding_reinjection: bool = False
    reinjection_alpha_max: float = 0.5
    # Where the recalled embedding goes. "residual" (default) makes the
    # re-injected state the base of the residual update, so it propagates to
    # layer l+1; "attention_only" feeds it to the attention sub-layer alone and
    # leaves the residual stream untouched. See LongitudinalAttentionLayer.
    recall_mode: str = "residual"

    # Weight tying
    tie_weights: bool = True

    # PID Attention Controller
    use_pid_controller: bool = False
    pid_i_max: float = 5.0
    pid_h_target: float = 0.5
    # "lse_proxy" — zero-cost LSE spread (default, ~0% overhead)
    # "exact"     — batched Shannon entropy (~2-5% overhead)
    entropy_mode: str = "lse_proxy"

    # Layer Skip (inference-only)
    use_layer_skip: bool = False
    skip_tau: float = 0.8
    skip_block_size: int = 0  # 0 = per-token, >0 = block size

    def __post_init__(self) -> None:
        super().__post_init__()
        assert self.d_u > 0, "d_u must be positive"
        if self.recall_mode not in ("residual", "attention_only"):
            raise ValueError(
                "recall_mode must be 'residual' or 'attention_only', "
                f"got {self.recall_mode!r}"
            )
        if self.entropy_mode not in ("lse_proxy", "exact"):
            raise ValueError(
                f"entropy_mode must be 'lse_proxy' or 'exact', "
                f"got {self.entropy_mode!r}"
            )
        if self.use_pid_controller and self.use_entropy_controller:
            raise ValueError(
                "use_pid_controller and use_entropy_controller are mutually exclusive"
            )
        if self.use_layer_skip and not self.use_pid_controller:
            raise ValueError(
                "use_layer_skip requires use_pid_controller=True "
                "(layer skipping depends on PID-enriched certainty and I-term)"
            )
        if self.use_layer_skip:
            if not (0.0 < self.skip_tau < 1.0):
                raise ValueError(f"skip_tau must be in (0, 1), got {self.skip_tau}")
            if self.skip_block_size < 0:
                raise ValueError(
                    f"skip_block_size must be >= 0, got {self.skip_block_size}"
                )
