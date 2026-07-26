"""Calibration utility for layer skip threshold (tau_skip).

Sweeps candidate tau values on a validation set to find the optimal
threshold that maximizes skip rate while keeping perplexity degradation
within a specified bound.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.utils.data import DataLoader


def calibrate_skip_threshold(
    model: nn.Module,
    val_loader: DataLoader,
    tau_candidates: list[float] | None = None,
    max_ppl_degradation: float = 0.01,
    device: torch.device | str = "cpu",
) -> list[tuple[float, float, float]]:
    """Sweep tau_skip on validation set to find optimal threshold.

    Args:
        model: Trained LongitudinalTransformer (must have use_layer_skip=True).
        val_loader: Validation DataLoader yielding (token_ids,) or
            (token_ids, targets) batches.
        tau_candidates: List of tau values to try.
            Default: [0.5, 0.6, 0.7, 0.8, 0.9].
        max_ppl_degradation: Max relative perplexity increase (default 1%).
        device: Device for evaluation.

    Returns:
        List of (tau, perplexity, skip_rate) tuples sorted by tau ascending.
        The recommended tau is the lowest tau where
        (ppl - baseline) / baseline <= max_ppl_degradation.
    """
    if tau_candidates is None:
        tau_candidates = [0.5, 0.6, 0.7, 0.8, 0.9]

    model = model.to(device)
    model.eval()

    results: list[tuple[float, float, float]] = []

    # Evaluate baseline (tau=1.0 → no skipping)
    baseline_ppl = _evaluate_ppl(model, val_loader, tau_skip=1.0, device=device)

    # Sweep candidates (sorted descending for potential early stopping)
    for tau in sorted(tau_candidates, reverse=True):
        ppl, skip_rate = _evaluate_ppl_and_skip(
            model, val_loader, tau_skip=tau, device=device,
        )
        results.append((tau, ppl, skip_rate))

    # Sort by tau ascending
    results.sort(key=lambda x: x[0])
    return results


def recommend_tau(
    results: list[tuple[float, float, float]],
    baseline_ppl: float,
    max_ppl_degradation: float = 0.01,
) -> float | None:
    """Find the lowest tau within the degradation bound.

    Args:
        results: List of (tau, ppl, skip_rate) sorted by tau ascending.
        baseline_ppl: Baseline perplexity (no skipping).
        max_ppl_degradation: Max relative perplexity increase.

    Returns:
        Recommended tau, or None if no candidate meets the bound.
    """
    for tau, ppl, _ in results:
        if baseline_ppl > 0 and (ppl - baseline_ppl) / baseline_ppl <= max_ppl_degradation:
            return tau
    return None


def _evaluate_ppl(
    model: nn.Module,
    val_loader: DataLoader,
    tau_skip: float,
    device: torch.device | str,
) -> float:
    """Evaluate perplexity with a given tau_skip."""
    ppl, _ = _evaluate_ppl_and_skip(model, val_loader, tau_skip, device)
    return ppl


@torch.no_grad()
def _evaluate_ppl_and_skip(
    model: nn.Module,
    val_loader: DataLoader,
    tau_skip: float,
    device: torch.device | str,
) -> tuple[float, float]:
    """Evaluate perplexity and mean skip rate with a given tau_skip.

    Returns:
        (perplexity, mean_skip_rate)
    """
    # Temporarily set skip_tau on the model config
    original_tau = model.config.skip_tau
    # frozen dataclass — use object.__setattr__
    object.__setattr__(model.config, "skip_tau", tau_skip)

    total_loss = 0.0
    total_tokens = 0
    total_skip_rate = 0.0
    num_batches = 0

    try:
        for batch in val_loader:
            if isinstance(batch, (list, tuple)):
                token_ids = batch[0].to(device)
            else:
                token_ids = batch.to(device)

            # Use token_ids shifted by 1 as targets
            out = model(token_ids, targets=token_ids)
            if out.loss is not None:
                # Number of predicted tokens = seq_len - 1
                n_tokens = token_ids.shape[0] * (token_ids.shape[1] - 1)
                total_loss += out.loss.item() * n_tokens
                total_tokens += n_tokens

            if out.skip_rates is not None:
                total_skip_rate += sum(out.skip_rates) / len(out.skip_rates)
            num_batches += 1
    finally:
        # Restore original tau
        object.__setattr__(model.config, "skip_tau", original_tau)

    avg_loss = total_loss / max(total_tokens, 1)
    ppl = math.exp(avg_loss) if avg_loss < 20 else float("inf")
    avg_skip_rate = total_skip_rate / max(num_batches, 1)

    return ppl, avg_skip_rate
