"""Print the architecture specification for any configuration.

Emits layer-by-layer pseudocode, the module table, and the paper→code name map,
all derived from the config rather than written by hand. With ``--verify`` it
also instantiates the model, traces a real forward pass, and confirms the
printed order is the order the modules actually run in.

    python examples/architecture_spec.py --ablation ver_b
    python examples/architecture_spec.py --ablation ver_b --format markdown
    python examples/architecture_spec.py --ablation ver_b --verify
    python examples/architecture_spec.py --rung minimal_gate
    python examples/architecture_spec.py --ablation ver_b --recall-mode attention_only
    python examples/architecture_spec.py --dense --certainty-source ngram_stats
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch

from src.experiment import ablations
from src.experiment.complexity_ladder import LADDER, build_rung
from src.introspection import (
    render_markdown,
    render_pseudocode,
    render_trace,
    trace_layer,
    verify_spec,
)

SMALL = dict(
    num_layers=3, d_model=64, num_heads=4, d_u=16, d_ff=128,
    vocab_size=64, max_seq_len=32, dropout=0.0,
    num_buckets=512, num_sub_tables=2, sub_table_dim=16,
    s_min=4.0, s_max_init=16.0,
)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = p.add_mutually_exclusive_group()
    g.add_argument("--ablation", default="ver_b",
                   help="Factory name in src/experiment/ablations.py.")
    g.add_argument("--rung", choices=[n for n, _, _ in LADDER],
                   help="Complexity-ladder rung instead of an ablation.")
    p.add_argument("--dense", action="store_true",
                   help="Describe the dense-backbone variant.")
    p.add_argument("--certainty-source", default="ngram_stats",
                   help="Control-signal front end for --dense.")
    p.add_argument("--recall-mode", choices=["residual", "attention_only"],
                   default=None, help="Override where LocalRecall writes.")
    p.add_argument("--layer-idx", type=int, default=1,
                   help="Which layer to describe (0 skips CCDC/LocalRecall).")
    p.add_argument("--eval-mode", action="store_true",
                   help="Describe inference (enables the layer-skip steps).")
    p.add_argument("--format", choices=["pseudocode", "markdown"],
                   default="pseudocode")
    p.add_argument("--verify", action="store_true",
                   help="Build the model and check the spec against a real "
                        "forward pass.")
    p.add_argument("--list-rungs", action="store_true")
    return p.parse_args(argv)


def resolve_config(args):
    if args.dense:
        from src.dense_longitudinal import DenseLongitudinalConfig
        return DenseLongitudinalConfig(
            certainty_source=args.certainty_source,
            use_depth_gate=True, use_span_ctrl=True, use_align_bias=True,
            use_embedding_reinjection=True, use_pid_controller=True,
            **SMALL,
        )
    if args.rung:
        return build_rung(args.rung, model=dict(SMALL)).model
    factory = getattr(ablations, args.ablation, None) or getattr(
        ablations, f"{args.ablation}_config", None
    )
    if factory is None:
        raise SystemExit(f"unknown ablation {args.ablation!r}")
    return factory(model=dict(SMALL)).model


def build_model(config, args):
    if args.dense:
        from src.dense_longitudinal import DenseLongitudinalTransformer
        model = DenseLongitudinalTransformer(config)
        if hasattr(model.source, "fit"):
            model.fit_certainty_source(
                torch.randint(0, config.vocab_size, (4000,))
            )
        return model
    from src.longitudinal_attention.model import LongitudinalTransformer
    return LongitudinalTransformer(config)


def main(argv=None) -> int:
    args = parse_args(argv)

    if args.list_rungs:
        width = max(len(n) for n, _, _ in LADDER)
        for name, _, desc in LADDER:
            print(f"  {name:<{width}}  {desc}")
        return 0

    config = resolve_config(args)
    if args.recall_mode is not None:
        config = replace(config, recall_mode=args.recall_mode)

    training = not args.eval_mode
    renderer = render_markdown if args.format == "markdown" else render_pseudocode
    print(renderer(config, layer_idx=args.layer_idx, training=training))

    if args.verify:
        model = build_model(config, args)
        model.train(training)
        ids = torch.randint(0, config.vocab_size, (2, 16))
        ok, report = verify_spec(model, ids, layer_idx=args.layer_idx)
        print()
        print("## Verification against a real forward pass")
        print()
        print(f"  {report}")
        print()
        print(render_trace(trace_layer(model, ids, layer_idx=args.layer_idx)))
        if not ok:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
