"""Runtime tracer — checks the written specification against what actually runs.

A pseudocode listing is only worth reading if it is guaranteed to match the
code. This module registers forward hooks on a layer's submodules, records the
order in which they are invoked during a real forward pass, and compares that
order against ``spec.active_module_order``. The comparison runs as a test, so
reordering the pipeline without updating the spec is a failing build rather
than stale documentation.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from src.introspection.spec import active_module_order

# Submodules of a Longitudinal layer that the spec accounts for. Order here is
# irrelevant; the hooks record the true invocation order.
TRACKED_SUBMODULES: tuple[str, ...] = (
    "ccdc",
    "embedding_reinjection",
    "layer_skip_controller",
    "span_ctrl",
    "align_bias",
    "attn_norm",
    "attn",
    "pid_controller",
    "entropy_controller",
    "depth_gate",
    "ffn_norm",
    "ffn",
)


@dataclass
class TraceRecord:
    """One observed submodule invocation."""

    name: str
    output_shapes: tuple[tuple[int, ...], ...]


def _shapes_of(value) -> tuple[tuple[int, ...], ...]:
    if isinstance(value, torch.Tensor):
        return (tuple(value.shape),)
    if isinstance(value, (tuple, list)):
        out: list[tuple[int, ...]] = []
        for item in value:
            out.extend(_shapes_of(item))
        return tuple(out)
    # Structured dataclass outputs
    shapes: list[tuple[int, ...]] = []
    for attr in getattr(value, "__dict__", {}).values():
        if isinstance(attr, torch.Tensor):
            shapes.append(tuple(attr.shape))
    return tuple(shapes)


def trace_layer(
    model: nn.Module,
    token_ids: torch.Tensor,
    layer_idx: int = 1,
) -> list[TraceRecord]:
    """Record which submodules of ``model.layers[layer_idx]`` run, in order.

    Args:
        model: a ``LongitudinalTransformer`` or ``DenseLongitudinalTransformer``.
        token_ids: input batch.
        layer_idx: which layer to instrument.

    Returns:
        The observed invocations in call order.
    """
    if layer_idx >= len(model.layers):
        raise IndexError(
            f"layer_idx {layer_idx} out of range for {len(model.layers)} layers"
        )
    layer = model.layers[layer_idx]
    records: list[TraceRecord] = []
    handles = []

    for name in TRACKED_SUBMODULES:
        sub = getattr(layer, name, None)
        if not isinstance(sub, nn.Module):
            continue

        def make_hook(hook_name: str):
            def hook(_module, _inputs, output):
                records.append(
                    TraceRecord(name=hook_name, output_shapes=_shapes_of(output))
                )
            return hook

        handles.append(sub.register_forward_hook(make_hook(name)))

    try:
        with torch.no_grad():
            model(token_ids)
    finally:
        for h in handles:
            h.remove()
    return records


def verify_spec(
    model: nn.Module,
    token_ids: torch.Tensor,
    layer_idx: int = 1,
) -> tuple[bool, str]:
    """Compare the derived spec against the observed invocation order.

    Returns ``(ok, report)``. ``report`` is a human-readable diff when the two
    disagree, and a confirmation line when they match.
    """
    expected = list(active_module_order(
        model.config, layer_idx=layer_idx, training=model.training,
    ))
    observed = [r.name for r in trace_layer(model, token_ids, layer_idx)]

    if expected == observed:
        return True, (
            f"spec matches execution for layer {layer_idx} "
            f"({len(observed)} modules): {' -> '.join(observed)}"
        )

    lines = [
        f"spec/execution mismatch for layer {layer_idx}",
        f"  expected: {' -> '.join(expected) or '(none)'}",
        f"  observed: {' -> '.join(observed) or '(none)'}",
    ]
    missing = [n for n in expected if n not in observed]
    extra = [n for n in observed if n not in expected]
    if missing:
        lines.append(f"  in spec but never called: {missing}")
    if extra:
        lines.append(f"  called but not in spec:   {extra}")
    return False, "\n".join(lines)


def render_trace(records: list[TraceRecord]) -> str:
    """Format a trace with the tensor shapes each step produced."""
    width = max((len(r.name) for r in records), default=0)
    lines = []
    for i, r in enumerate(records):
        shapes = ", ".join(str(list(s)) for s in r.output_shapes) or "—"
        lines.append(f"  {i:>2}. {r.name:<{width}}  -> {shapes}")
    return "\n".join(lines)
