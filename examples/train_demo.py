"""Compact reference training loop for Longitudinal Attention.

This is a *readable* trainer, not the production one. It exists so that a
reader can run any rung of the paper's ablation ladder end-to-end on a laptop
CPU or a single GPU in a few minutes, and watch the controller signals move.

What it faithfully reproduces from the full trainer:

* the staged curriculum (Section 3.8) driving ``set_module_flags`` and the
  annealed ``tau`` / ``lambda_budget`` / ``g_target`` schedules,
* the combined objective ``L_LM + lambda_budget * L_budget +
  lambda_gate * L_gate`` (Eqs. 16-18),
* AdamW with linear warmup + cosine decay and gradient clipping,
* the layer-0 forward hook used to expose SpanCtrl's span values to the
  budget loss.

What it deliberately leaves out (production trainer, full release): FSDP /
activation checkpointing, bf16 autocast, gradient accumulation, streaming and
memmap data pipelines, checkpoint/resume and preemption handling, and the
diagnostics + plotting stack. Inference-time layer skipping
(``src/layer_skip/``) is also out of scope here — adaptive depth is not
meaningful on a 3M-parameter character-level model, and its threshold is
meant to be calibrated on a held-out set of a trained model
(``src/layer_skip/calibration.py``).

Examples
--------
    python examples/train_demo.py --list-ablations
    python examples/train_demo.py --ablation ver_b --steps 400
    python examples/train_demo.py --ablation full_framework --steps 400
    python examples/train_demo.py --ablation baseline --steps 400 --device cuda
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch
from torch.utils.data import DataLoader, Dataset

from src.experiment import ablations
from src.longitudinal_attention.model import LongitudinalTransformer
from src.training.curriculum import CurriculumScheduler
from src.training.losses import CombinedLoss

# Ablation ladder exposed on the CLI. Keys are the names used in the paper's
# tables; values are the factories in ``src/experiment/ablations.py``.
ABLATIONS: dict[str, str] = {
    # Core framework ladder (Section 4.2)
    "baseline": "baseline_config",
    "depth_gate": "depth_gate_only_config",
    "depth_gate_span": "depth_gate_span_config",
    "align_bias": "align_bias_only_config",
    "full_framework": "full_framework_config",
    # Depth-preservation / controller extensions (Section 4.3)
    "ccei": "full_ccei_config",
    "aec": "full_aec_config",
    "ccdc": "full_ccdc_config",          # documented negative result (App. B.6)
    "ver_a": "ver_a_config",             # core + AEC + CCEI
    # PID controller ladder (Section 4.3, Figure 3a)
    "pid_no_feedback": "pid_no_feedback_config",
    "pid_p_only": "pid_p_only_config",
    "pid_pi": "pid_pi_config",
    "pid_pd": "pid_pd_config",
    "pid_full": "pid_full_config",
    "pid_exact": "pid_exact_full_config",  # exact Shannon entropy instead of LSE proxy
    # Recommended configuration
    "ver_b": "ver_b_config",             # core + full PID + CCEI (LSE proxy)
    "ver_b_exact": "ver_b_exact_config",
}

# Two small profiles. Both are far below paper scale; they exist to make the
# mechanism inspectable, not to reproduce any reported number.
SIZES: dict[str, dict] = {
    "tiny": {
        "num_layers": 4, "d_model": 128, "num_heads": 4, "d_u": 32,
        "d_ff": 512, "num_buckets": 8192, "sub_table_dim": 32,
    },
    "small": {
        "num_layers": 8, "d_model": 256, "num_heads": 8, "d_u": 64,
        "d_ff": 1024, "num_buckets": 16384, "sub_table_dim": 32,
    },
}

_CURRICULUM_RATIOS = (0.0, 0.10, 0.30, 0.60, 0.85)

# The PID ladder is defined by which control terms are held out. The ablation
# factories document this as the caller's job (all five PID scalars are
# constructed learnable); we apply it here so the rungs are actually distinct.
PID_FROZEN_TERMS: dict[str, tuple[str, ...]] = {
    "pid_p_only": ("wI", "wD"),   # proportional only — the AEC equivalent
    "pid_pi": ("wD",),            # proportional + integral
    "pid_pd": ("wI",),            # proportional + derivative
}


def freeze_pid_terms(model, ablation: str) -> tuple[str, ...]:
    """Zero and freeze the PID terms a given ablation rung excludes."""
    names = PID_FROZEN_TERMS.get(ablation, ())
    for layer in model.layers:
        for name in names:
            param = getattr(layer.pid_controller, name)
            param.data.zero_()
            param.requires_grad_(False)
    return names


# ---------------------------------------------------------------------------
# Data — character-level, so the demo has no tokenizer or download step
# ---------------------------------------------------------------------------


class CharDataset(Dataset):
    """Character-level LM dataset yielding ``(x, y)`` with a one-token shift."""

    def __init__(self, text: str, seq_len: int, vocab: dict[str, int] | None = None):
        self.vocab = vocab if vocab is not None else {
            ch: i for i, ch in enumerate(sorted(set(text)))
        }
        ids = [self.vocab[ch] for ch in text if ch in self.vocab]
        self.tokens = torch.tensor(ids, dtype=torch.long)
        self.seq_len = seq_len

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def __len__(self) -> int:
        return max(0, len(self.tokens) - self.seq_len - 1)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.tokens[idx : idx + self.seq_len]
        y = self.tokens[idx + 1 : idx + 1 + self.seq_len]
        return x, y


def load_corpus(path: Path, seq_len: int, val_chars: int = 50_000):
    text = path.read_text(encoding="utf-8")
    split = max(len(text) - val_chars, len(text) // 2)
    train = CharDataset(text[:split], seq_len)
    val = CharDataset(text[split:], seq_len, vocab=train.vocab)
    return train, val


# ---------------------------------------------------------------------------
# Schedules
# ---------------------------------------------------------------------------


def compressed_curriculum(total_steps: int, ratios=_CURRICULUM_RATIOS) -> dict[str, int]:
    """Fit the 5 curriculum stages into a short run.

    Mirrors ``compute_curriculum_boundaries`` from the production config
    loader: stage ``i`` starts at ``floor(ratio_i * total_steps)``, bumped
    where needed to keep the boundaries strictly increasing.
    """
    starts = [int(math.floor(r * total_steps)) for r in ratios]
    for i in range(1, len(starts)):
        if starts[i] <= starts[i - 1]:
            starts[i] = starts[i - 1] + 1
    return {f"stage_{i}_start": s for i, s in enumerate(starts)}


def cosine_warmup(warmup_steps: int, max_steps: int, min_lr_ratio: float = 0.1):
    """Linear warmup then cosine decay — same schedule as the full trainer."""

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return max(min_lr_ratio, min_lr_ratio + (1.0 - min_lr_ratio) * cosine)

    return lr_lambda


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------


@torch.no_grad()
def controller_snapshot(model, output, tokens: torch.Tensor,
                        spans: torch.Tensor | None) -> dict[str, float]:
    """Summarise the control signals for one forward pass.

    ``c`` is the raw N-gram certainty of Eq. 6 — the signal the whole
    framework is built on — recomputed here because the model returns only
    the (possibly enriched) certainty that reached the final layer. ``c'``
    is that enriched signal (Eq. 21) and equals ``c`` when no controller is
    active.
    """
    ngram = model.embedding(tokens).ngram_contribution
    base = model.controller(ngram).certainty
    snap: dict[str, float] = {
        "c_mean": float(base.mean()),
        "c_std": float(base.std()),
        "c'_mean": float(output.certainty.mean()),
        "gate_l0": float(output.gate_values[0].mean()),
        "gate_lN": float(output.gate_values[-1].mean()),
    }
    if spans is not None:
        snap["span"] = float(spans.mean())
    if output.pid_i_terms:
        snap["P"] = float(output.pid_p_terms[-1].mean())
        snap["I"] = float(output.pid_i_terms[-1].mean())
        snap["D"] = float(output.pid_d_terms[-1].mean())
    return snap


@torch.no_grad()
def evaluate(model, dataset: CharDataset, batch_size: int, device, max_batches: int = 20) -> float:
    """Held-out perplexity."""
    was_training = model.training
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=True)
    total, n = 0.0, 0
    for i, (x, y) in enumerate(loader):
        if i >= max_batches:
            break
        out = model(x.to(device), targets=y.to(device))
        total += float(out.loss)
        n += 1
    model.train(was_training)
    return math.exp(total / max(1, n))


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def train(cfg, train_ds: CharDataset, val_ds: CharDataset, args, device) -> dict:
    model = LongitudinalTransformer(cfg.model).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    frozen = freeze_pid_terms(model, args.ablation)

    # SpanCtrl's span values are an internal tensor of layer 0; the budget loss
    # needs them. The production trainer captures them with the same hook.
    captured: dict[str, torch.Tensor | None] = {"spans": None, "s_max": None}

    def capture(module, _inputs, output):
        captured["spans"] = output.span_values
        captured["s_max"] = module.span_ctrl.s_max.detach().clone()

    model.layers[0].register_forward_hook(capture)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, betas=cfg.betas,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, cosine_warmup(cfg.warmup_steps, cfg.max_steps),
    )
    curriculum = CurriculumScheduler(cfg.curriculum)
    loss_fn = CombinedLoss(
        lambda_budget=cfg.lambda_budget, lambda_gate=cfg.lambda_gate,
    )

    loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=True,
    )
    data_iter = iter(loader)

    print(f"parameters:    {n_params / 1e6:.2f}M")
    if frozen:
        print(f"pid terms:     {', '.join(frozen)} frozen at 0 for this rung")
    print(f"device:        {device}")
    print(f"steps:         {cfg.max_steps}  (warmup {cfg.warmup_steps})")
    print(f"stage starts:  {[getattr(cfg.curriculum, f'stage_{i}_start') for i in range(5)]}")
    print("-" * 78)

    model.train()
    history: dict[str, list] = {"step": [], "loss": [], "lm_loss": [], "stage": []}
    stage_seen = -1
    started = time.time()

    for step in range(cfg.max_steps):
        state = curriculum.step(step)
        # The curriculum may only *enable* modules the ablation config allows.
        model.set_module_flags(
            use_depth_gate=state.depth_gate_enabled and cfg.model.use_depth_gate,
            use_span_ctrl=state.span_ctrl_enabled and cfg.model.use_span_ctrl,
            use_align_bias=state.align_bias_enabled and cfg.model.use_align_bias,
            use_entropy_controller=cfg.model.use_entropy_controller,
            use_embedding_reinjection=cfg.model.use_embedding_reinjection,
            use_dense_connections=cfg.model.use_dense_connections,
            use_pid_controller=cfg.model.use_pid_controller,
        )
        for layer in model.layers:
            layer.span_ctrl.tau = state.tau
        loss_fn.lambda_budget = state.lambda_budget

        if state.stage != stage_seen:
            stage_seen = state.stage
            print(
                f"[step {step:>5}] curriculum stage {state.stage} — "
                f"gate={state.depth_gate_enabled} span={state.span_ctrl_enabled} "
                f"bias={state.align_bias_enabled} "
                f"(tau={state.tau:.2f}, lambda_budget={state.lambda_budget:.4f})"
            )

        try:
            x, y = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            x, y = next(data_iter)
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad(set_to_none=True)
        output = model(x, targets=y)

        spans = captured["spans"]
        s_max = captured["s_max"]
        if spans is None:  # SpanCtrl not yet active — budget term is a no-op
            spans = torch.zeros(1, 1, cfg.model.num_heads, device=device)
            s_max = torch.ones(cfg.model.num_heads, device=device)

        loss_out = loss_fn(
            lm_loss=output.loss,
            span_values=spans,
            s_max=s_max,
            gate_values=output.gate_values,
            g_target=state.g_target,
        )
        loss_out.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
        optimizer.step()
        scheduler.step()

        if step % cfg.log_interval == 0 or step == cfg.max_steps - 1:
            snap = controller_snapshot(model, output, x, captured["spans"])
            history["step"].append(step)
            history["loss"].append(float(loss_out.loss))
            history["lm_loss"].append(float(loss_out.lm_loss))
            history["stage"].append(state.stage)
            extras = " ".join(f"{k}={v:.3f}" for k, v in snap.items())
            print(
                f"  step {step:>5} | loss {float(loss_out.loss):.4f} "
                f"| lm {float(loss_out.lm_loss):.4f} "
                f"| lr {scheduler.get_last_lr()[0]:.2e} | {extras}"
            )

        if cfg.eval_interval and step > 0 and step % cfg.eval_interval == 0:
            ppl = evaluate(model, val_ds, cfg.batch_size, device)
            print(f"  step {step:>5} | held-out perplexity {ppl:.3f}")

    elapsed = time.time() - started
    final_ppl = evaluate(model, val_ds, cfg.batch_size, device)
    print("-" * 78)
    print(f"final held-out perplexity: {final_ppl:.3f}   ({elapsed:.1f}s)")

    pid_weights: dict[str, list[float]] = {}
    if cfg.model.use_pid_controller:
        for name in ("wP", "wI", "wD", "wc", "bias"):
            pid_weights[name] = [
                float(getattr(layer.pid_controller, name).detach())
                for layer in model.layers
            ]
        print("learned PID weights, layer 0 → L-1 "
              "(the last layer's enriched certainty feeds no further layer, "
              "so it stays at its passthrough init):")
        for name, values in pid_weights.items():
            print(f"  {name:<5} " + "  ".join(f"{v:+.4f}" for v in values))

    return {
        "pid_weights": pid_weights,
        "ablation": args.ablation,
        "size": args.size,
        "seed": args.seed,
        "steps": cfg.max_steps,
        "parameters": n_params,
        "final_perplexity": final_ppl,
        "elapsed_seconds": elapsed,
        "history": history,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Compact reference trainer for Longitudinal Attention",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--ablation", default="ver_b", choices=sorted(ABLATIONS),
                   help="Which rung of the ablation ladder to train.")
    p.add_argument("--list-ablations", action="store_true",
                   help="Print the ablation ladder and exit.")
    p.add_argument("--size", default="tiny", choices=sorted(SIZES))
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto", help="auto | cpu | cuda | cuda:N")
    p.add_argument("--data", default=str(_REPO_ROOT / "data" / "shakespeare.txt"),
                   help="Plain-text corpus for character-level training.")
    p.add_argument("--log-interval", type=int, default=25)
    p.add_argument("--eval-interval", type=int, default=200)
    p.add_argument("--output", default=None, help="Optional path for a results JSON.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.list_ablations:
        width = max(len(k) for k in ABLATIONS)
        for name, factory in ABLATIONS.items():
            doc = (getattr(ablations, factory).__doc__ or "").strip().splitlines()[0]
            print(f"  {name:<{width}}  {doc}")
        return 0

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto" else args.device
    )

    corpus = Path(args.data)
    if not corpus.exists():
        print(f"corpus not found: {corpus}", file=sys.stderr)
        return 2
    train_ds, val_ds = load_corpus(corpus, args.seq_len)

    model_overrides = dict(SIZES[args.size])
    model_overrides.update(
        vocab_size=train_ds.vocab_size,
        max_seq_len=args.seq_len,
        dropout=0.0,
        s_min=16.0,
        s_max_init=float(args.seq_len),
    )

    factory = getattr(ablations, ABLATIONS[args.ablation])
    cfg = factory(
        model=model_overrides,
        curriculum=compressed_curriculum(args.steps),
        lr=args.lr,
        max_steps=args.steps,
        warmup_steps=max(1, args.steps // 20),
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        log_interval=args.log_interval,
        eval_interval=args.eval_interval,
        seed=args.seed,
    )

    print("=" * 78)
    print(f"Longitudinal Attention — reference trainer  [{args.ablation}]")
    print("=" * 78)
    print(f"modules:       depth_gate={cfg.model.use_depth_gate} "
          f"span_ctrl={cfg.model.use_span_ctrl} "
          f"align_bias={cfg.model.use_align_bias}")
    print(f"               ccei={cfg.model.use_embedding_reinjection} "
          f"aec={cfg.model.use_entropy_controller} "
          f"pid={cfg.model.use_pid_controller} "
          f"(entropy_mode={cfg.model.entropy_mode}) "
          f"ccdc={cfg.model.use_dense_connections}")
    print(f"vocab:         {train_ds.vocab_size} chars "
          f"| train {len(train_ds):,} windows | val {len(val_ds):,} windows")

    results = train(cfg, train_ds, val_ds, args, device)

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, indent=2))
        print(f"results written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
