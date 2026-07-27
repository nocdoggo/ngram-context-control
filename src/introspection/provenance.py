"""Residual-stream provenance: how much of e_0 survives at depth.

Two questions this answers directly.

*Is the recalled state carried forward?* ``compare_recall_modes`` runs the same
weights under both readings of LocalRecall and returns the retention curves
side by side. Under ``recall_mode="residual"`` the re-injected state is the base
of the residual update and its contribution accumulates with depth; under
``attention_only`` it reaches the stream solely through AttnOut. The curves
separate, which settles the ambiguity by measurement instead of by reading.

*Does the framework actually preserve the embedding?* ``embedding_retention``
reports, per layer, the cosine between the hidden state and the original
embedding, the attention-to-hidden norm ratio (the drowning metric), the mean
DepthGate value, and the mean LocalRecall injection rate. That is the data
behind the depth-preservation claim.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class RetentionRecord:
    """Depth-axis diagnostics for one layer."""

    layer: int
    cosine_with_e0: float      # cos(h_l, e_0), mean over tokens
    hidden_norm: float         # ||h_l||, mean over tokens
    attn_norm_ratio: float     # ||AttnOut_l|| / ||h_l|| — the drowning metric
    gate_mean: float           # mean DepthGate value at this layer
    injection_rate: float | None  # mean alpha_l(c) when LocalRecall is active


def initial_embedding(model: nn.Module, token_ids: torch.Tensor) -> torch.Tensor:
    """Recover e_0, the pre-stack embedding, for either model family."""
    source = getattr(model, "source", None)
    if source is not None:                      # DenseLongitudinalTransformer
        return source(token_ids).embedding
    embedding = getattr(model, "embedding", None)
    if embedding is not None:                   # LongitudinalTransformer
        return embedding(token_ids).combined
    raise TypeError(
        f"cannot locate the input embedding on {type(model).__name__}"
    )


@torch.no_grad()
def embedding_retention(
    model: nn.Module, token_ids: torch.Tensor,
) -> list[RetentionRecord]:
    """Per-layer depth-axis diagnostics for one batch.

    Runs in ``eval`` mode so dropout does not perturb the comparison, and
    restores the previous mode afterwards.
    """
    was_training = model.training
    model.eval()

    attn_outs: dict[int, torch.Tensor] = {}
    handles = []
    for idx, layer in enumerate(model.layers):
        def make_hook(i: int):
            def hook(_m, _inp, output):
                # CausalSelfAttention returns either a tensor or (out, signal).
                attn_outs[i] = output[0] if isinstance(output, tuple) else output
            return hook
        handles.append(layer.attn.register_forward_hook(make_hook(idx)))

    inject_rates: dict[int, torch.Tensor] = {}
    for idx, layer in enumerate(model.layers):
        def make_inj_hook(i: int):
            def hook(_m, _inp, output):
                inject_rates[i] = output.injection_rate
            return hook
        handles.append(
            layer.embedding_reinjection.register_forward_hook(make_inj_hook(idx))
        )

    try:
        e0 = initial_embedding(model, token_ids)
        out = model(token_ids)
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)

    e0_flat = e0.reshape(-1, e0.shape[-1])
    records: list[RetentionRecord] = []
    for idx, hidden in enumerate(out.hidden_states):
        h_flat = hidden.reshape(-1, hidden.shape[-1])
        cos = torch.nn.functional.cosine_similarity(h_flat, e0_flat, dim=-1)
        h_norm = h_flat.norm(dim=-1)

        attn = attn_outs.get(idx)
        ratio = 0.0
        if attn is not None:
            a_flat = attn.reshape(-1, attn.shape[-1])
            ratio = float((a_flat.norm(dim=-1) / (h_norm + 1e-6)).mean())

        rate = inject_rates.get(idx)
        records.append(RetentionRecord(
            layer=idx,
            cosine_with_e0=float(cos.mean()),
            hidden_norm=float(h_norm.mean()),
            attn_norm_ratio=ratio,
            gate_mean=float(out.gate_values[idx].mean()),
            injection_rate=(
                float(rate.mean()) if isinstance(rate, torch.Tensor) else None
            ),
        ))
    return records


@contextmanager
def _recall_mode(model: nn.Module, mode: str):
    """Temporarily switch LocalRecall's destination on every layer."""
    previous = [layer.recall_mode for layer in model.layers]
    config_previous = model.config.recall_mode
    try:
        for layer in model.layers:
            layer.recall_mode = mode
        object.__setattr__(model.config, "recall_mode", mode)
        yield
    finally:
        for layer, prev in zip(model.layers, previous):
            layer.recall_mode = prev
        object.__setattr__(model.config, "recall_mode", config_previous)


def compare_recall_modes(
    model: nn.Module, token_ids: torch.Tensor,
) -> dict[str, list[RetentionRecord]]:
    """Retention curves under both readings of LocalRecall, same weights.

    The only difference between the two runs is whether the re-injected state
    becomes the residual base. Any divergence in ``cosine_with_e0`` is
    therefore attributable to the residual path alone.
    """
    if not model.config.use_embedding_reinjection:
        raise ValueError(
            "compare_recall_modes needs use_embedding_reinjection=True"
        )
    results = {}
    for mode in ("residual", "attention_only"):
        with _recall_mode(model, mode):
            results[mode] = embedding_retention(model, token_ids)
    return results


def render_retention(records: list[RetentionRecord]) -> str:
    """Format retention records as a table."""
    lines = [
        f"  {'layer':>5} {'cos(h,e0)':>10} {'||h||':>9} "
        f"{'||attn||/||h||':>15} {'gate':>7} {'alpha':>7}"
    ]
    for r in records:
        alpha = "—" if r.injection_rate is None else f"{r.injection_rate:.4f}"
        lines.append(
            f"  {r.layer:>5} {r.cosine_with_e0:>10.4f} {r.hidden_norm:>9.3f} "
            f"{r.attn_norm_ratio:>15.3f} {r.gate_mean:>7.3f} {alpha:>7}"
        )
    return "\n".join(lines)


def attenuation_summary(records: list[RetentionRecord]) -> dict[str, float]:
    """Condense a retention curve into the numbers the paper argues about."""
    first, last = records[0], records[-1]
    return {
        "cosine_first_layer": first.cosine_with_e0,
        "cosine_last_layer": last.cosine_with_e0,
        "cosine_retained_fraction": (
            last.cosine_with_e0 / first.cosine_with_e0
            if abs(first.cosine_with_e0) > 1e-8 else float("nan")
        ),
        "max_attn_norm_ratio": max(r.attn_norm_ratio for r in records),
        "first_layer_attn_norm_ratio": first.attn_norm_ratio,
    }
