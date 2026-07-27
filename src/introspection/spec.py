"""Executable architecture specification.

The architecture of this framework is easy to misread from the equations alone:
which quantities are computed once versus per layer, whether the N-gram branch
is ever recomputed, where each control module sits inside the Transformer
block, and — the subtlest one — whether the recalled embedding is carried
forward in the residual stream or only feeds the attention sub-layer.

Rather than describe that in prose that can drift from the implementation, this
module *derives* the specification from a config and the module tree, and
``src/introspection/trace.py`` checks the derived order against the order the
modules are actually invoked in. If someone reorders the layer pipeline, the
consistency test fails.

Use ``render_pseudocode(config)`` for layer-by-layer pseudocode and
``render_markdown(config)`` for the tabular form.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.longitudinal_attention.config import LongitudinalConfig

# Paper-facing name ↔ code symbol. The paper and the code have diverged in
# places (most notably LocalRecall / CCEI), which is itself a reproducibility
# obstacle, so the mapping is stated explicitly here.
NAME_MAP: tuple[tuple[str, str, str], ...] = (
    # (paper name, code symbol, file)
    ("N-gram embedding (Over-Encoding)", "NgramEmbeddingLayer", "src/ngram_embedding/layer.py"),
    ("Shared controller / local certainty c_i", "CertaintyController", "src/certainty_controller/controller.py"),
    ("DepthGate", "DepthGate", "src/depth_gate/depth_gate.py"),
    ("LocalRecall (a.k.a. CCEI)", "EmbeddingReinjection", "src/embedding_reinjection/reinjection.py"),
    ("SpanCtrl", "SpanCtrl", "src/span_ctrl/span_ctrl.py"),
    ("AlignBias", "AlignBias", "src/align_bias/align_bias.py"),
    ("PID attention controller", "PIDAttentionController", "src/attention_entropy/pid_controller.py"),
    ("Attention Entropy Controller (superseded by PID)", "AttentionEntropyController", "src/attention_entropy/controller.py"),
    ("CCDC (negative result)", "CertaintyConditionedDenseConnections", "src/dense_connections/ccdc.py"),
    ("Certainty-driven layer skip", "LayerSkipController", "src/layer_skip/layer_skip.py"),
    ("Budget / gate regularizers", "BudgetLoss, GateLoss", "src/training/losses.py"),
    ("Staged curriculum", "CurriculumScheduler", "src/training/curriculum.py"),
)


@dataclass(frozen=True)
class Step:
    """One step of the per-layer pipeline."""

    order: int
    name: str            # code-level module attribute, or a plain operation
    paper_name: str
    active: bool
    reads: tuple[str, ...]
    writes: tuple[str, ...]
    note: str = ""

    @property
    def is_module(self) -> bool:
        """True when this step corresponds to a traceable submodule."""
        return self.name not in ("residual_add", "ffn_residual_add", "skip_merge")


def model_level_spec(config: LongitudinalConfig) -> list[str]:
    """Statements about what happens once, outside the layer loop.

    These are the points the equations leave implicit.
    """
    lines = [
        "The N-gram embedding is computed ONCE, before the layer stack. It is "
        "never recomputed and never updated by any layer.",
        "The controller features u_i and the local certainty c_i are derived "
        "ONCE from the N-gram contribution e^ng, before the layer stack.",
    ]
    if config.use_pid_controller or config.use_entropy_controller:
        which = "PID controller" if config.use_pid_controller else "AEC"
        lines.append(
            f"Because the {which} is active, layer l does not use the static "
            "c_i. It uses the enriched certainty c'_{l-1} produced by the "
            "previous layer; layer 0 uses the static c_i. The enrichment is "
            "therefore a cross-layer feedback path, not a per-layer recompute "
            "of the N-gram branch."
        )
    else:
        lines.append(
            "No controller is active, so every layer uses the same static c_i."
        )
    if config.use_embedding_reinjection:
        if config.recall_mode == "residual":
            lines.append(
                "LocalRecall re-injects the ORIGINAL embedding e_0 (the "
                "pre-stack embedding, post-dropout) at each layer l >= 1. The "
                "re-injected state becomes the base of that layer's residual "
                "update, so it IS carried forward in the residual stream and "
                "reaches layer l+1."
            )
        else:
            lines.append(
                "LocalRecall re-injects e_0 into the attention sub-layer's "
                "input ONLY (recall_mode='attention_only'). The residual base "
                "is left un-recalled, so e_0 is NOT carried forward except "
                "through its effect on AttnOut."
            )
        lines.append(
            "e_0 is a fixed tensor for the whole forward pass; it is not "
            "re-derived per layer and does not accumulate."
        )
    if config.tie_weights:
        lines.append("The LM head is weight-tied to the token embedding table.")
    return lines


def build_pipeline_spec(
    config: LongitudinalConfig, layer_idx: int = 1, training: bool = True,
) -> tuple[Step, ...]:
    """Derive the ordered per-layer pipeline for ``config``.

    Mirrors ``LongitudinalAttentionLayer.forward`` step for step. ``layer_idx``
    matters because CCDC and LocalRecall are no-ops at layer 0, and
    ``training`` matters because layer skipping is inference-only.
    """
    recall_writes = (
        ("hidden", "attn_input") if config.recall_mode == "residual"
        else ("attn_input",)
    )
    recall_note = (
        "re-injected state becomes the residual base and propagates to l+1"
        if config.recall_mode == "residual"
        else "re-injected state feeds attention only; residual base unchanged"
    )
    controller_active = config.use_pid_controller or config.use_entropy_controller
    controller_name = (
        "pid_controller" if config.use_pid_controller else "entropy_controller"
    )
    controller_paper = (
        "PID attention controller" if config.use_pid_controller
        else "Attention Entropy Controller"
    )

    steps = [
        Step(
            0, "ccdc", "CCDC (negative result)",
            config.use_dense_connections and layer_idx > 0,
            ("h_0..h_{l-1}", "certainty"), ("hidden",),
            "replaces the layer input with a certainty-weighted mixture",
        ),
        Step(
            1, "embedding_reinjection", "LocalRecall (CCEI)",
            config.use_embedding_reinjection and layer_idx > 0,
            ("hidden", "e_0", "certainty", "layer_idx"), recall_writes,
            recall_note,
        ),
        Step(
            2, "layer_skip_controller", "Certainty-driven layer skip",
            config.use_layer_skip and not training,
            ("certainty", "I_{l-1}"), ("skip_mask",),
            "inference only; decides which tokens bypass this layer",
        ),
        Step(
            3, "span_ctrl", "SpanCtrl",
            config.use_span_ctrl, ("certainty",), ("attn_mask",),
            "additive soft distance mask on the attention logits",
        ),
        Step(
            4, "align_bias", "AlignBias",
            config.use_align_bias,
            ("certainty",) + (("features",) if config.content_align else ()),
            ("attn_bias",),
            "additive distance bias; does not change the visible set",
        ),
        Step(
            5, "attn_norm", "pre-LN", True,
            ("attn_input",), ("normed",), "LayerNorm before attention",
        ),
        Step(
            6, "attn", "Attention", True,
            ("normed", "attn_mask", "attn_bias"),
            ("attn_out",) + (("entropy_signal",) if config.use_pid_controller
                             or config.use_entropy_controller else ()),
            "logits = content score + attn_mask + attn_bias; returns AttnOut "
            "before the residual add"
            + (f"; entropy via '{config.entropy_mode}'"
               if config.use_pid_controller else ""),
        ),
        Step(
            7, controller_name, controller_paper, controller_active,
            ("entropy_signal", "certainty"), ("certainty' (for layer l+1)",),
            "refines the control signal; consumed by the NEXT layer",
        ),
        Step(
            8, "depth_gate", "DepthGate", config.use_depth_gate,
            ("attn_out", "hidden", "certainty"), ("hidden",),
            "h <- hidden + g * AttnOut, with g from the norm ratio and certainty",
        ),
        Step(
            8, "residual_add", "residual add", not config.use_depth_gate,
            ("attn_out", "hidden"), ("hidden",),
            "ungated h <- hidden + AttnOut when DepthGate is off",
        ),
        Step(
            9, "ffn_norm", "pre-LN", True,
            ("hidden",), ("normed",), "LayerNorm before the FFN",
        ),
        Step(
            10, "ffn", "FFN", True, ("normed",), ("ffn_out",), "",
        ),
        Step(
            11, "ffn_residual_add", "residual add", True,
            ("hidden", "ffn_out"), ("hidden",), "",
        ),
        Step(
            12, "skip_merge", "layer-skip merge",
            config.use_layer_skip and not training,
            ("skip_mask", "hidden", "layer input"), ("hidden",),
            "skipped tokens keep the layer's input state unchanged",
        ),
    ]
    return tuple(steps)


def active_module_order(
    config: LongitudinalConfig, layer_idx: int = 1, training: bool = True,
) -> tuple[str, ...]:
    """Names of the submodules the layer should invoke, in order.

    ``trace.py`` compares this against reality.
    """
    return tuple(
        s.name
        for s in build_pipeline_spec(config, layer_idx, training)
        if s.active and s.is_module
    )


def render_pseudocode(
    config: LongitudinalConfig, layer_idx: int = 1, training: bool = True,
) -> str:
    """Layer-by-layer pseudocode for ``config``."""
    out: list[str] = []
    out.append("# Longitudinal Attention — architecture specification")
    out.append(f"# derived from {type(config).__name__}; "
               f"layer_idx={layer_idx}, mode={'train' if training else 'eval'}")
    out.append("")
    out.append("## Once, before the layer stack")
    out.append("")
    for line in model_level_spec(config):
        out.append(f"  - {line}")
    out.append("")
    out.append("## Forward pass")
    out.append("")
    out.append("  e_ng, e_0      = NgramEmbedding(tokens)        # once")
    out.append("  u, c           = CertaintyController(e_ng)     # once")
    out.append("  h              = dropout(e_0)")
    if config.use_pid_controller:
        out.append("  I, P_prev      = 0, 0                          # PID state")
    out.append("")
    out.append(f"  for l in 0..{config.num_layers - 1}:")

    steps = [s for s in build_pipeline_spec(config, layer_idx, training) if s.active]
    for s in steps:
        reads = ", ".join(s.reads)
        writes = ", ".join(s.writes)
        label = f"{s.paper_name}"
        line = f"      {writes:<26} <- {label}({reads})"
        out.append(line)
        if s.note:
            out.append(f"      {'':<26}    # {s.note}")
    out.append("")
    out.append("  h              = final_norm(h)")
    out.append("  logits         = lm_head(h)")
    out.append("")
    out.append("## Inactive under this config")
    out.append("")
    inactive = [
        s for s in build_pipeline_spec(config, layer_idx, training) if not s.active
    ]
    if not inactive:
        out.append("  (none)")
    for s in inactive:
        out.append(f"  - {s.paper_name} ({s.name})")
    return "\n".join(out)


def render_markdown(
    config: LongitudinalConfig, layer_idx: int = 1, training: bool = True,
) -> str:
    """Tabular form: the per-layer pipeline plus the paper/code name map."""
    out: list[str] = []
    out.append("### Once, before the layer stack")
    out.append("")
    for line in model_level_spec(config):
        out.append(f"- {line}")
    out.append("")
    out.append("### Per-layer pipeline")
    out.append("")
    out.append("| # | Paper | Code | Reads | Writes | Active |")
    out.append("|---|---|---|---|---|---|")
    for s in build_pipeline_spec(config, layer_idx, training):
        out.append(
            f"| {s.order} | {s.paper_name} | `{s.name}` | "
            f"{', '.join(f'`{r}`' for r in s.reads)} | "
            f"{', '.join(f'`{w}`' for w in s.writes)} | "
            f"{'yes' if s.active else 'no'} |"
        )
    out.append("")
    out.append("### Paper name → code symbol")
    out.append("")
    out.append("| Paper | Code | File |")
    out.append("|---|---|---|")
    for paper, code, path in NAME_MAP:
        out.append(f"| {paper} | `{code}` | `{path}` |")
    return "\n".join(out)
