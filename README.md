# Longitudinal Attention — core reference implementation

Reference code for the paper *Longitudinal Attention: N-gram Embeddings as Runtime
Control Signals for Attention*.

The idea in one paragraph: models that scale the embedding layer with N-gram
lookups do most of their local work *before* attention ever runs, and then throw
that away — the enriched embedding is injected once and gets diluted with depth.
We extract a per-token **certainty** scalar from the N-gram branch and use that
one signal to drive four actuators along two orthogonal axes — gated residual
writes and embedding re-injection on the depth axis, adaptive receptive fields
and alignment biases on the sequence axis. A **PID attention controller** then
closes the loop: it enriches the certainty with the model's own attention
entropy at each layer (proportional / integral / derivative), turning an
open-loop feedforward signal into a predictive-reactive one, at ~0% overhead
because the entropy statistic is already computed inside the softmax.

---

## A note on this release

This is a deliberately **partial** release, and we'd rather say so plainly than
have you find out by grepping.

### What's here

The part we think the paper actually stands or falls on: the certainty
controller, the four actuators, the PID controller with both of its entropy
paths, the integrated layer and the full model, the training objective and the
staged curriculum, the ablation ladder behind the paper's tables, a compact
trainer you can run on a laptop, and the unit and property tests for all of it.
If you want to check that an equation in the paper matches the tensor operation
we actually run, everything you need for that is in this repo.

### What's not here

The production machinery around it: the FSDP / multi-node trainer, the
pre-tokenization and memmap data pipeline, checkpoint and preemption handling,
the diagnostics-and-plotting stack, the benchmark harness, the large-model run
configs, and the trained weights. None of it is secret — it's a few thousand
lines of infrastructure that would bury the ~3.9k lines carrying the
contribution. We kept this repo small on purpose so it can be read in one
sitting.

### Fidelity: how much of this is the real thing

Every module under `src/` that implements the method is **byte-identical** to
our working tree. We did not write a tidied-up "paper version" — this is the
code the experiments run on. The complete list of differences, so you can hold
us to it:

- `src/experiment/config.py` — one added docstring paragraph noting that the
  distributed / mixed-precision / resilience fields belong to the production
  trainer, which isn't shipped here.
- `src/experiment/ablations.py` — removed one unused large-scale architecture
  preset. No ablation rung was added, removed, or altered.
- `src/experiment/__init__.py` — new; re-exports the ablation factories. The
  original also imports the trainer and dataset modules that aren't in this
  release.
- `examples/train_demo.py` — new, written for this release.
- `LICENSE` — the copyright line reads "The Longitudinal Attention Authors"
  while the paper is under double-blind review.

Everything else — all twelve method packages and all twenty-seven test files —
is a verbatim copy. A `diff -r` against the full release will show exactly this.

### Rolling development

This project is under active development, and the paper describes a snapshot of
a tree that is still moving. Two consequences you'll see in the code:

- **We keep superseded components rather than deleting them.** The P-only
  entropy controller (AEC) that the PID controller replaced is still here,
  because the PID ablation is only meaningful if you can run what it replaced.
  So is CCDC, which is a *negative* result reported in the appendix — it
  consistently hurt perplexity and we don't recommend it, but the code that
  produced that finding should be inspectable too.
- **Modules are independent by construction**, each an `nn.Module` with a
  structured dataclass output and no reach-through into its neighbours. That's
  partly discipline and partly necessity: it's what lets the ablation ladder
  toggle exactly one thing at a time, and it's what makes the next item below
  tractable.

### Where this is going

A short roadmap, so the shape of the next release isn't a surprise:

- **Beyond N-gram models.** The predictive-reactive loop doesn't structurally
  depend on N-gram embeddings. The reactive half (attention entropy) is
  available in any Transformer; only the predictive half is N-gram-specific.
  We have ongoing experiments carrying the controller over to ordinary
  Transformers, where that predictive signal has to be sourced differently.
  Out of scope for this paper, but it is where we're heading.
- **SpanCtrl efficiency.** The current implementation materializes a dense
  `(B, H, T, T)` soft mask. That is correct and readable, and it is what the
  reported numbers were produced with, but it's wasteful for what is really a
  banded pattern. A blocked formulation is in progress.
- **Per-head and per-layer certainty.** Today one scalar per token is shared
  across all heads; per-head variants are a natural next ablation.
- **Sparse activations.** A certainty-modulated α-entmax could unify SpanCtrl
  and AlignBias into a single mechanism with true sparsity rather than a soft
  mask.
- **Layer skipping at scale.** It is inference-only, and its threshold is meant
  to be calibrated on held-out data from a trained model
  (`src/layer_skip/calibration.py`). We want the quality–efficiency Pareto
  measured on a paper-scale model, not asserted.
- **Scale.** The depth-attenuation effect the paper is about needs depth to
  show itself; validation further up the ladder is the priority.

On acceptance we'll release all of it as one package: full training and
evaluation code, configs, logs, checkpoints and weights, and the analysis
scripts that produce every figure and table.

### If you want to check us

- `pytest -q` — 353 tests, about a minute on CPU, no GPU or download needed.
- The ~0% overhead claim for the entropy signal lives in
  `tests/test_attention_return_lse.py`, `tests/test_attention_sdpa_parity.py`
  and `tests/test_entropy_comparison.py`.
- Ablation independence: every factory in `src/experiment/ablations.py` sets
  boolean flags and nothing else, so any two rungs differ only by the flags.
- `python examples/train_demo.py --ablation ver_b --steps 400` and watch the
  control signals move (see below for what to look at).

### And one thing that is not evidence

The numbers the paper reports come from the full pipeline, not from this repo.
The demo trains a ~3M-parameter character-level model in about twenty seconds;
it exists to show the mechanism moving, and it will not reproduce any reported
result. We'd rather ship something you can actually run than a script that
needs a GPU cluster to print its first line.

---

## Method → code

| Paper | Module | File |
|---|---|---|
| N-gram embedding + Over-Encoding (prior work we build on) | `NgramEmbeddingLayer`, `OverEncoding`, `PolynomialRollingHash` | [src/ngram_embedding/](src/ngram_embedding/) |
| Shared controller: local certainty `c_i` from the N-gram branch | `CertaintyController` | [src/certainty_controller/controller.py](src/certainty_controller/controller.py) |
| Depth axis — gated residual write (anti-drowning) | `DepthGate` | [src/depth_gate/depth_gate.py](src/depth_gate/depth_gate.py) |
| Depth axis — certainty-conditioned embedding re-injection (CCEI) | `EmbeddingReinjection` | [src/embedding_reinjection/reinjection.py](src/embedding_reinjection/reinjection.py) |
| Sequence axis — content-dependent receptive field | `SpanCtrl` | [src/span_ctrl/span_ctrl.py](src/span_ctrl/span_ctrl.py) |
| Sequence axis — certainty-modulated alignment bias | `AlignBias` | [src/align_bias/align_bias.py](src/align_bias/align_bias.py) |
| **PID attention controller** (P/I/D enrichment of `c_i`) | `PIDAttentionController` | [src/attention_entropy/pid_controller.py](src/attention_entropy/pid_controller.py) |
| Earlier P-only controller (AEC), kept for the ablation | `AttentionEntropyController` | [src/attention_entropy/controller.py](src/attention_entropy/controller.py) |
| Zero-cost LSE entropy proxy / exact Shannon entropy | `CausalSelfAttention.forward(return_lse=…, return_exact_entropy=…)` | [src/toy_transformer/attention.py](src/toy_transformer/attention.py) |
| Additive logit decomposition (content score + mask + bias) | `CausalSelfAttention` | [src/toy_transformer/attention.py](src/toy_transformer/attention.py) |
| Integrated per-layer pipeline | `LongitudinalAttentionLayer` | [src/longitudinal_attention/layer.py](src/longitudinal_attention/layer.py) |
| Full model, cross-layer certainty + PID state threading | `LongitudinalTransformer` | [src/longitudinal_attention/model.py](src/longitudinal_attention/model.py) |
| Training objective (LM + budget + gate) | `CombinedLoss`, `BudgetLoss`, `GateLoss` | [src/training/losses.py](src/training/losses.py) |
| 5-stage curriculum | `CurriculumScheduler` | [src/training/curriculum.py](src/training/curriculum.py) |
| Inference-time adaptive depth (layer skip) | `LayerSkipController`, `calibrate_skip_threshold` | [src/layer_skip/](src/layer_skip/) |
| Certainty-conditioned dense connections — **negative result** | `CertaintyConditionedDenseConnections` | [src/dense_connections/ccdc.py](src/dense_connections/ccdc.py) |
| Ablation ladder behind the paper's tables | ablation factories | [src/experiment/ablations.py](src/experiment/ablations.py) |

Every module states the equations it implements in its docstring. They are
independent `nn.Module`s with structured dataclass outputs, and none of them
reaches into another — which is what makes the ablation ladder honest, since
each rung toggles exactly one flag.

The two entropy paths are worth a look if you're checking the overhead claim.
`entropy_mode="lse_proxy"` (the default) reads the log-sum-exp the attention
kernel already produces — on CUDA it goes through
`_scaled_dot_product_efficient_attention`, which returns the LSE as a free side
product, so there is no second pass over the scores. `entropy_mode="exact"`
computes true Shannon entropy via `H = log_Z − E_w[z]` in a single batched
reduction. Both replace an earlier head-by-head loop that was the throughput
bottleneck. `tests/test_attention_return_lse.py`,
`tests/test_attention_sdpa_parity.py` and `tests/test_entropy_comparison.py`
pin the equivalences down.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"        # torch, plus pytest + hypothesis for the tests
```

Run the tests (CPU, ~1 minute):

```bash
pytest -q
```

Train any rung of the ablation ladder on character-level Shakespeare:

```bash
python examples/train_demo.py --list-ablations
python examples/train_demo.py --ablation ver_b --steps 400          # ~20s on CPU
python examples/train_demo.py --ablation full_framework --steps 400
python examples/train_demo.py --ablation baseline --steps 400
```

`ver_b` is the configuration the paper recommends: core framework + full PID
controller (LSE proxy) + CCEI.

### What the demo prints, and what to look at

```
[step    90] curriculum stage 2 — gate=True span=True bias=False (tau=5.00, lambda_budget=0.0010)
  step   100 | loss 3.3601 | lm 3.3535 | c_mean=0.560 c_std=0.307 c'_mean=0.656
              gate_l0=0.944 gate_lN=0.968 span=65.427 P=1.274 I=2.675 D=-0.025
  ...
  step   299 | loss 2.9116 | lm 2.8745 | c_mean=0.741 c_std=0.317 c'_mean=0.659
              gate_l0=0.925 gate_lN=0.967 span=44.905 P=1.559 I=1.430 D=0.369
```

- `c_mean` / `c_std` — the raw N-gram certainty, the signal everything else
  hangs off. A non-trivial `c_std` means the controller is discriminating
  between tokens rather than emitting a constant.
- `c'_mean` — the PID-enriched certainty that reaches the last layer.
- `gate_l0` vs `gate_lN` — DepthGate closing harder at layer 0 than at the top
  is the anti-drowning behaviour the paper describes.
- `span` — mean SpanCtrl receptive field, contracting as budget pressure comes
  on in stage 2.
- `P` / `I` / `D` — the PID terms at the last layer.

The stage banners show the curriculum switching modules on. At the end, PID runs
also print the learned per-layer `wP / wI / wD / wc / b`, so you can see which
control terms the model actually picked up:

```
learned PID weights, layer 0 → L-1 (the last layer's enriched certainty feeds
no further layer, so it stays at its passthrough init):
  wP    -0.0113  -0.0149  -0.0127  +0.0000
  wI    -0.0135  -0.0147  -0.0126  +0.0000
  wD    +0.0000  +0.0000  +0.0000  +0.0000     <- frozen: this is the PI rung
  wc    +0.9900  +0.9823  +0.9846  +1.0000
  bias  -0.0100  -0.0151  -0.0126  +0.0000
```

The `pid_p_only` / `pid_pi` / `pid_pd` rungs are defined by holding the excluded
terms at zero. The ablation factories construct all five scalars learnable and
document the freezing as the caller's responsibility;
`freeze_pid_terms()` in the demo applies it, and the header line tells you which
terms were frozen for the rung you ran.

Read all of this as a mechanism trace rather than as evidence. A 3M-parameter
character-level model is far too small for the depth-attenuation effect the
paper is about, and at a few hundred steps the five PID scalars have barely
moved off their passthrough initialization — so the ladder rungs will *not*
separate on perplexity here, and they aren't supposed to.

## Layout

```
src/
  ngram_embedding/         N-gram + Over-Encoding embedding (prior work)
  certainty_controller/    the shared certainty signal c_i
  depth_gate/              DepthGate  — depth axis, residual write
  embedding_reinjection/   CCEI       — depth axis, re-injection
  span_ctrl/               SpanCtrl   — sequence axis, receptive field
  align_bias/              AlignBias  — sequence axis, alignment prior
  attention_entropy/       PID controller + the earlier AEC
  layer_skip/              inference-time adaptive depth + threshold calibration
  dense_connections/       CCDC (negative result, appendix)
  toy_transformer/         attention (incl. both entropy paths), RoPE, FFN, block
  longitudinal_attention/  config, integrated layer, full model, outputs
  training/                combined objective + 5-stage curriculum
  experiment/              ExperimentConfig + the ablation factories
examples/train_demo.py     compact reference trainer — the sample training code
tests/                     353 unit and property tests over the above
data/shakespeare.txt       public-domain corpus, demo only
```

## Not in this release

The itemized version of "what's not here" above, so that nothing looks like an
accidental omission:

- production `Trainer` (FSDP, activation checkpointing, bf16, gradient
  accumulation, checkpoint/resume, preemption handling)
- data pipeline (BPE training, pre-tokenization, memmap shards, streaming loader)
- diagnostics and plotting (norm-ratio curves, gate heatmaps, PID-term plots)
- benchmark harness, run matrix, and the large-model YAML configs
- trained checkpoints and weights
- the analysis scripts that generate the paper's figures and tables

## Notes

- Tested on Python 3.10 with PyTorch 2.10, CPU and CUDA. PyTorch is the only
  runtime dependency; `pytest` and `hypothesis` are needed for the tests.
- `data/shakespeare.txt` is the standard public-domain tiny-Shakespeare corpus,
  included only so the demo runs offline with no download step.
- The distributed / mixed-precision / resilience fields on `ExperimentConfig`
  are kept verbatim so the ablation factories resolve exactly as they do in the
  paper's runs; the compact trainer here reads only the model, curriculum,
  optimizer and loss-weight fields.
- Layer skipping is inference-only and its threshold is meant to be calibrated
  on held-out data from a trained model (`src/layer_skip/calibration.py`), so
  the demo doesn't exercise it — adaptive depth is not a meaningful question at
  this scale.

## License

MIT — see [LICENSE](LICENSE).
