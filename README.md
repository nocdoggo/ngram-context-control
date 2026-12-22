# Context-Demand-Aware Control for N-gram Transformers

**Accepted at ICLR 2027** — core reference implementation.

**Wuyang Zhang**¹, **Que Anh Pham**², **Sonal Dattraj Doiphode**¹, **Shichao Pei**¹\*  
¹ Department of Computer Science, University of Massachusetts Boston  
² Developmental and Brain Sciences Program, University of Massachusetts Boston  
\* Corresponding author (`shichao.pei@umb.edu`)

> **Naming note:** The Python package (`longitudinal-attention`) and source tree
> (`src/longitudinal_attention/`) retain the project's earlier working name,
> *Longitudinal Attention*, so this repository stays verbatim with the code our
> experiments run on. The [Method → code](#method--code) table maps every ICLR
> 2027 paper name to its code symbol.

---

## Overview

N-gram embeddings encode local context before attention runs, yet using them only
as input features leaves their potential to guide later computation unexplored —
the enriched embedding is added once at the bottom of the stack and progressively
diluted with depth.

We repurpose the N-gram branch as a token-level runtime control signal. A learned
per-token **certainty** scalar `c_i` coordinates four actuators along two axes:

- **Depth axis:** `ResidualGate` scales the attention write into the residual
  stream using certainty and the attention-to-hidden norm ratio; `LocalRecall`
  re-injects the initial enriched embedding `e_0` into the residual base.
- **Sequence axis:** `SpanCtrl` assigns a per-query attention span; `LocalBias`
  modulates a per-head linear distance penalty on the attention logits.

A shared **predictive-reactive refinement controller** (five learned scalars
shared across layers, implementing proportional / integral / derivative feedback)
updates the certainty consumed by layer `l+1` from layer `l`'s attention
statistics. By default it reads the position-normalized log-sum-exp statistic
returned directly by the attention kernel (+0.5% training / +0.4% inference
overhead at 1.3B), with exact normalized Shannon entropy available as an
alternative.

---

## Key Results (ICLR 2027)

All main language-modeling models are trained on FineWeb-Edu with an Over-Encoding
N-gram backbone and evaluated on held-out FineWeb-Edu perplexity, public
WikiText-103 bits per byte (BPB), and LM Evaluation Harness v0.4.2.

### Matched 1.3B comparisons (32L, 50B tokens)

| Method | Held-out PPL ↓ | WikiText-103 BPB ↓ | ARC-C | HSwag | PIQA | WGr. | LMBD | Train ovhd |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| N-gram baseline (3 seeds) | 13.79 ± 0.04 | 0.860 ± 0.003 | 32.9 | 58.4 | 73.8 | 57.9 | 62.8 | 1.000× |
| + DenseFormer | 13.34 | — | 34.4 | 59.9 | 74.9 | 58.7 | 64.5 | 1.01× |
| + Hyper-Connections | 13.31 | — | 34.5 | 60.2 | 75.1 | 59.0 | 64.8 | 1.04× |
| + MUDDFormer | 13.23 | — | 34.7 | 60.3 | 75.1 | 59.2 | 64.9 | 1.00× |
| + Gated Attention | 13.21 | — | 34.8 | 60.5 | 75.2 | 59.2 | 65.0 | 1.02× |
| + Block AttnRes (3 seeds) | 13.19 ± 0.05 | 0.846 ± 0.004 | 35.0 | 60.7 | 75.3 | 59.4 | 65.3 | 1.04× |
| **Ours (full method, 3 seeds)** | **12.75 ± 0.06** | **0.832 ± 0.004** | **36.3** | **62.3** | **76.2** | **60.3** | **66.8** | **1.031×** |

- **Perplexity & public corpus:** **−7.5% PPL** over the N-gram backbone at
  **3.1% training overhead** (2.4% inference overhead without skipping), and
  **−0.028 BPB** on public WikiText-103 (95% document-bootstrap CI
  `[−0.045, −0.012]`; word PPL `24.23 → 21.84`). All five non-chance downstream
  tasks above have positive 95% item-bootstrap intervals (MMLU is near chance at
  1.3B and not interpreted as a gain).
- **Scaling (350M → 3.93B):** Relative PPL reduction rises from **−7.40%** at
  350M (`19.47 → 18.03`, 3 seeds) and **−7.54%** at 1.3B (`13.79 → 12.75`, 3
  seeds) to **−8.25%** at 2.8B (`12.72 → 11.67` vs. Block AttnRes `12.20`,
  single-seed descriptive) and **−8.31%** at 3.93B (`12.04 → 11.04` vs. HC
  `11.68`, single-seed descriptive; 2.5% training overhead on 8×H100).
- **Signal attribution (350M, 3 seeds):** Replacing certainty with learned
  constants in all four actuators retains **68%** of the 1.44 PPL gain over the
  backbone; reading per-token certainty adds **24%**; predictive-reactive
  refinement supplies the remaining **8%**.
- **Context-removal probe (1.3B):** Truncating context to 128 tokens (with
  `SpanCtrl` disabled) raises NLL by **+0.39 nats** in the lowest-certainty
  quintile (Q1) vs. **+0.05 nats** in Q5; `+0.16` nats persist under joint
  controls for frequency, local surprisal, full-context difficulty, position,
  and document, and the same ordering holds on a backbone trained without the
  controller.
- **Optional inference-time skipping (1.3B, `τ = 0.80`):** **10.7% measured
  speedup** for `+0.16` PPL (vs. `+0.41` for matched random skipping at 2.1
  skipped layers/token), retaining **90%** of the five-task downstream accuracy
  gain over the backbone (`16.8%` speedup for `+0.13` PPL at 2.8B).

---

## Release Status

This repository currently ships the **core reference implementation** (~3.9k
lines), kept compact so every equation in the paper can be inspected, tested,
and exercised on a laptop in one sitting.

### What's here now

Everything the paper's method section stands on: the certainty controller, all
four actuators (`ResidualGate`, `LocalRecall`, `SpanCtrl`, `LocalBias`), the
predictive-reactive PID controller with both its LSE-statistic and
exact-entropy paths, the integrated layer and full model, the pluggable
`CertaintySource` and ordinary-Transformer extension (Appendix A.2), the
executable architecture spec and `LocalRecall` routing provenance probe
(Appendix A.8), the training objective and 5-stage curriculum, the ablation and
complexity ladders, a compact laptop trainer, and **464 unit and property
tests**.

### Post-acceptance full release (in progress)

Following acceptance at ICLR 2027, we are preparing the complete open-source
artifact release alongside this repository:

- the production training stack (FSDP, activation checkpointing, BF16,
  checkpoint/resume, and preemption handling);
- the data pipeline (BPE tokenization, memmap shards, streaming loader);
- the diagnostics, plotting, and analysis scripts needed to regenerate every
  figure and table in the paper;
- the benchmark harness, run logs, and large-model YAML configurations;
- trained **checkpoints and weights** at each evaluated scale.

The full release will also be archived under a DOI-bearing repository (Zenodo /
Software Heritage) alongside this git remote so the artifact remains permanently
retrievable.

### Fidelity manifest

Every module implementing what the paper evaluates is a **verbatim copy** of our
training tree. The complete list of differences from that tree:

- `src/longitudinal_attention/layer.py`, `config.py` — added the explicit
  `recall_mode` field (`"residual"` default vs. `"attention_only"`, used for the
  weights-fixed routing diagnostic in Appendix A.8). The default `"residual"`
  path is bit-identical to the code without the branch.
- `src/toy_transformer/attention.py` — refreshed one stale comment on the legacy
  head-by-head entropy loop (retained for the AEC ablation); no executable line
  changed.
- `src/experiment/config.py` — added one docstring paragraph noting that the
  distributed / mixed-precision / resilience fields belong to the production
  trainer.
- `src/experiment/ablations.py` — removed one unused large-scale architecture
  preset. No ablation rung was added, removed, or altered.
- `src/experiment/__init__.py` — new; re-exports the ablation factories and
  complexity ladder without importing the unshipped production trainer.
- `examples/train_demo.py`, `examples/architecture_spec.py` — standalone scripts
  written for this repository.
- `src/introspection/spec.py`, `trace.py`, `src/experiment/complexity_ladder.py`,
  and the exploratory certainty sources (`draft_head`, `embedding`, `constant`)
  in `src/certainty_source/` — rolling-development inspection and ablation
  tooling included alongside the paper modules (nothing the paper reports
  depends on them; `local_conv`, `ngram_stats`, and `provenance.py` correspond
  to Appendices A.2 and A.8).

We also keep superseded and negative-result components rather than deleting
them: the earlier P-only `AttentionEntropyController` (AEC) remains for the
refinement ablations, and `CertaintyConditionedDenseConnections` (CCDC, Appendix
A.9) remains inspectable even though it consistently hurt perplexity and is not
part of the full method.

### Verification — and what is *not* evidence

- **Check the implementation:**
  - `pytest -q` runs all 464 tests in ~70s on CPU, with no GPU or download.
  - `tests/test_attention_return_lse.py`, `tests/test_attention_sdpa_parity.py`,
    and `tests/test_entropy_comparison.py` pin down the LSE-statistic and
    exact-entropy paths.
  - Every ablation factory in `src/experiment/ablations.py` toggles boolean
    flags and nothing else.
  - `python examples/architecture_spec.py --ablation ver_b --verify` checks the
    derived per-layer pipeline against a real forward pass.
- **What the demo does not prove:** All numbers in the paper come from the
  350M–3.93B FineWeb-Edu training pipeline, not from `examples/train_demo.py`.
  The demo trains a ~3M-parameter character-level model in ~20s on CPU to make
  the control signals inspectable without a GPU cluster; it will not reproduce
  paper-scale perplexity or ablation gaps.

---

## Method → Code

Because the camera-ready paper uses streamlined component names while the code
stays verbatim with our training tree, the table below maps each paper term to
its exact module:

| Paper (ICLR 2027) | Code symbol | File |
|---|---|---|
| N-gram embedding (Over-Encoding backbone) | `NgramEmbeddingLayer`, `OverEncoding`, `PolynomialRollingHash` | [src/ngram_embedding/](src/ngram_embedding/) |
| Certainty head / local certainty `c_i` (Sec. 3.1) | `CertaintyController` | [src/certainty_controller/controller.py](src/certainty_controller/controller.py) |
| **ResidualGate** — depth-axis gated attention write (Sec. 3.2) | `DepthGate` | [src/depth_gate/depth_gate.py](src/depth_gate/depth_gate.py) |
| **LocalRecall** — depth-axis `e_0` re-injection (Sec. 3.2, App. A.8) | `EmbeddingReinjection` (`CCEI`) | [src/embedding_reinjection/reinjection.py](src/embedding_reinjection/reinjection.py) |
| **SpanCtrl** — sequence-axis adaptive span (Sec. 3.3, App. A.5) | `SpanCtrl` | [src/span_ctrl/span_ctrl.py](src/span_ctrl/span_ctrl.py) |
| **LocalBias** — sequence-axis distance penalty (Sec. 3.3, App. A.6) | `AlignBias` | [src/align_bias/align_bias.py](src/align_bias/align_bias.py) |
| **Predictive-reactive certainty refinement** (shared 5-scalar P/I/D feedback, Sec. 3.4, App. A.10) | `PIDAttentionController` | [src/attention_entropy/pid_controller.py](src/attention_entropy/pid_controller.py) |
| Earlier P-only entropy controller (`AEC`, kept for ablations) | `AttentionEntropyController` | [src/attention_entropy/controller.py](src/attention_entropy/controller.py) |
| Normalized LSE statistic / exact Shannon entropy (Sec. 3.4, App. A.12.1, A.18) | `CausalSelfAttention.forward(return_lse=…, return_exact_entropy=…)` | [src/toy_transformer/attention.py](src/toy_transformer/attention.py) |
| Additive logit decomposition (content score + span mask + bias) | `CausalSelfAttention` | [src/toy_transformer/attention.py](src/toy_transformer/attention.py) |
| Integrated per-layer pipeline (App. A.1) | `LongitudinalAttentionLayer` | [src/longitudinal_attention/layer.py](src/longitudinal_attention/layer.py) |
| Full N-gram controlled Transformer | `LongitudinalTransformer` | [src/longitudinal_attention/model.py](src/longitudinal_attention/model.py) |
| Ordinary-Transformer extension & pluggable certainty sources (App. A.2) | `CertaintySource`, `DenseLongitudinalTransformer` | [src/certainty_source/](src/certainty_source/), [src/dense_longitudinal/](src/dense_longitudinal/) |
| Training objective (`L_LM + λ_budget L_budget + λ_gate L_gate`, Sec. 3.5, App. A.3) | `CombinedLoss`, `BudgetLoss`, `GateLoss` | [src/training/losses.py](src/training/losses.py) |
| 5-stage training curriculum (Sec. 3.5, App. A.4) | `CurriculumScheduler` | [src/training/curriculum.py](src/training/curriculum.py) |
| Optional inference-time layer skipping (Sec. 4.4, App. A.16, C.7) | `LayerSkipController`, `calibrate_skip_threshold` | [src/layer_skip/](src/layer_skip/) |
| Certainty-Conditioned Dense Connections — **negative result** (App. A.9) | `CertaintyConditionedDenseConnections` (`CCDC`) | [src/dense_connections/ccdc.py](src/dense_connections/ccdc.py) |
| Ablation ladder & complexity ladder | ablation factories, `build_rung` | [src/experiment/ablations.py](src/experiment/ablations.py), [src/experiment/complexity_ladder.py](src/experiment/complexity_ladder.py) |
| Executable architecture spec & `LocalRecall` provenance probe (App. A.8) | `render_pseudocode`, `verify_spec`, `compare_recall_modes` | [src/introspection/](src/introspection/) |

Every module states its equations in its docstring and exposes a structured
dataclass output without reaching into neighbouring modules — which lets the
ablation ladder toggle one mechanism at a time and makes the dense-backbone
extension a clean front-end swap.

### Feedback statistics: LSE proxy vs. exact entropy

- **`entropy_mode="lse_proxy"` (default):** Reads the head-averaged,
  position-normalized log-sum-exp statistic `P_l(i) = mean_k LSE(z) / log(i+1)`
  returned as a side product of `_scaled_dot_product_efficient_attention` on
  CUDA, avoiding a second pass over attention scores (+0.5% training / +0.4%
  inference overhead at 1.3B). As shown in Appendix A.12.1, this is an
  attention log-partition statistic rather than exact Shannon entropy.
- **`entropy_mode="exact"`:** Computes exact normalized Shannon entropy via
  `H = LSE(z) − E_w[z]` in a single batched reduction (+2.4% training / +1.9%
  inference overhead; `12.71` vs. `12.74` PPL in the single-seed 1.3B comparison
  in Appendix A.18).

---

## Ordinary-Transformer Extension & Introspection Tools

**1. Pluggable certainty sources for ordinary Transformers (`src/certainty_source/`, `src/dense_longitudinal/`).**  
`LongitudinalAttentionLayer` consumes generic `(certainty, features, embedding)`
tensors and never references the N-gram table directly. `CertaintySource` makes
that boundary explicit so the unmodified layer stack runs on an ordinary causal
Transformer:

| Source | Where the predictive signal comes from | Status in paper |
|---|---|---|
| `ngram` | Hashed N-gram branch behind the unified interface | Main method (Sec. 3–4) |
| `ngram_stats` | Fitted count-based backoff N-gram model: `c_i = 1 − H(p̂_i)/log V` | Table 8 & App. A.2 (`−4.8%` PPL on ordinary 350M pilot) |
| `local_conv` | Causal depthwise short convolution over token embeddings | App. A.2 (`−3.8%` PPL on ordinary 350M pilot) |
| `draft_head` | One minus normalized entropy of a weight-tied local draft head | Exploratory |
| `embedding` | Token embedding alone (control for single-token signal) | Exploratory |
| `constant` | `c ≡ 0.5`, isolating pure feedback control | Exploratory |

Every source is causal by construction and tested by future-token perturbation
in `tests/test_certainty_source.py`.

**2. Executable architecture specification & `LocalRecall` provenance (`examples/architecture_spec.py`, `src/introspection/`).**  
Derives the per-layer execution order directly from a config and verifies it
against a real forward pass so documentation cannot drift from implementation:

```bash
python examples/architecture_spec.py --ablation ver_b --verify
python examples/architecture_spec.py --ablation ver_b --format markdown
python examples/architecture_spec.py --dense --certainty-source ngram_stats
```

It also makes explicit what equations can leave ambiguous: the N-gram embedding
and `c_i` are computed once before the stack; layer `l`'s refined certainty
feeds layer `l+1`; and under the default `recall_mode="residual"`, the recalled
state `h'_l` becomes the residual base (propagating forward), whereas
`recall_mode="attention_only"` feeds only the attention sub-layer.
`src/introspection/provenance.py` implements the weights-fixed routing probe
behind Appendix A.8 (Table 16).

**3. Complexity ladder (`src/experiment/complexity_ladder.py`).**  
Builds from `plain_baseline` and `minimal_gate` (one actuator, no curriculum, no
regularizers) up to `full_system`, adding one piece of machinery per rung:

```bash
python examples/architecture_spec.py --list-rungs
```

---

## Quick Start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"        # torch, plus pytest + hypothesis for tests
```

Run the full test suite (CPU, ~70s):

```bash
pytest -q
```

Train any rung of the ablation ladder on offline character-level Shakespeare:

```bash
python examples/train_demo.py --list-ablations
python examples/train_demo.py --ablation ver_b --steps 400          # ~20s on CPU (paper's full method)
python examples/train_demo.py --ablation ver_b_exact --steps 400    # exact-entropy variant (App. A.18)
python examples/train_demo.py --ablation full_framework --steps 400 # 3-actuator core (no recall/refinement)
python examples/train_demo.py --ablation baseline --steps 400       # plain N-gram backbone
```

In the ablation factory names, `ver_b` is the complete method evaluated in the
ICLR 2027 paper (`ResidualGate` + `LocalRecall` + `SpanCtrl` + `LocalBias` +
shared predictive-reactive refinement using the LSE statistic), and `ver_b_exact`
switches refinement to exact Shannon entropy.

### What the demo prints, and what to look at

```text
[step    90] curriculum stage 2 — gate=True span=True bias=False (tau=5.00, lambda_budget=0.0010)
  step   100 | loss 3.3601 | lm 3.3535 | c_mean=0.560 c_std=0.307 c'_mean=0.656
              gate_l0=0.944 gate_lN=0.968 span=65.427 P=1.274 I=2.675 D=-0.025
  ...
  step   299 | loss 2.9116 | lm 2.8745 | c_mean=0.741 c_std=0.317 c'_mean=0.659
              gate_l0=0.925 gate_lN=0.967 span=44.905 P=1.559 I=1.430 D=0.369
```

- `c_mean` / `c_std` — raw N-gram certainty `c_i`; a non-trivial `c_std` shows
  the controller discriminating across tokens rather than collapsing to a
  constant.
- `c'_mean` — refined certainty reaching the top layer.
- `gate_l0` vs. `gate_lN` — `ResidualGate` closing tighter in early layers than
  at the top.
- `span` — mean `SpanCtrl` receptive field, contracting as budget pressure turns
  on in stage 2.
- `P` / `I` / `D` — predictive-reactive feedback terms at the last layer.

At completion, PID runs also print the learned `(wP, wI, wD, wc, bias)` weights.
For partial-feedback rungs (`pid_p_only`, `pid_pi`, `pid_pd`),
`freeze_pid_terms()` in the demo holds the excluded terms at zero so each rung
matches its definition in Table 11 / Appendix A.10.

---

## Repository Layout

```text
src/
  ngram_embedding/         Over-Encoding N-gram embedding backbone
  certainty_controller/    Certainty head producing c_i (Sec. 3.1)
  depth_gate/              ResidualGate — depth axis, gated attention write (Sec. 3.2)
  embedding_reinjection/   LocalRecall (CCEI) — depth axis, e_0 re-injection (Sec. 3.2)
  span_ctrl/               SpanCtrl — sequence axis, adaptive span (Sec. 3.3)
  align_bias/              LocalBias — sequence axis, distance penalty (Sec. 3.3)
  attention_entropy/       Predictive-reactive PID refinement + legacy AEC (Sec. 3.4)
  layer_skip/              Optional inference-time skipping + threshold calibration (Sec. 4.4)
  dense_connections/       CCDC — documented negative result (App. A.9)
  toy_transformer/         CausalSelfAttention (LSE & exact entropy), RoPE, FFN, block
  longitudinal_attention/  Config, integrated layer, full model, structured outputs
  training/                Combined objective + 5-stage curriculum (Sec. 3.5)
  experiment/              ExperimentConfig, ablation factories, complexity ladder
  certainty_source/        Pluggable control-signal front ends (App. A.2 + exploratory)
  dense_longitudinal/      Ordinary-Transformer extension reusing the same layers (App. A.2)
  introspection/           Executable architecture spec, tracer, LocalRecall provenance (App. A.8)
examples/
  train_demo.py            Compact laptop reference trainer
  architecture_spec.py     Execution-verified architecture specification CLI
tests/                     464 unit and property tests
data/shakespeare.txt       Public-domain corpus (demo only)
```

---

## Ongoing & Future Directions

- **Blocked / fused `SpanCtrl` kernel:** The reference implementation
  materializes a dense `(B, H, T, T)` soft mask, which is readable and matches
  the training runs; a grouped/blocked kernel implementation (Appendix A.5) is
  in progress to translate narrow spans into direct attention FLOP savings.
- **Ordinary (non-N-gram) Transformers at scale:** Appendix A.2 reports a
  single-seed 350M pilot (`−3.8%` to `−4.8%` PPL) using `src/certainty_source/`
  and `src/dense_longitudinal/`; multi-seed and larger-scale evaluation on dense
  backbones remains open.
- **Per-head certainty & sparse activations:** Extending the shared per-token
  scalar to per-head variants and exploring certainty-modulated sparse
  activations (Appendix A.11).
- **Multi-seed scaling & longer contexts:** Extending evaluation beyond single
  seeds at 2.8B/3.93B and beyond the 2,048-token pretraining length.

---

## Notes

- Tested on Python 3.10+ with PyTorch 2.x on CPU and CUDA (`torch` is the only
  runtime dependency; `pytest` and `hypothesis` are required for the test
  suite). Paper-scale training runs used PyTorch 2.3.1, CUDA 12.1, BF16, and
  FlashAttention-2 (Appendix C.1).
- `data/shakespeare.txt` is the public-domain tiny-Shakespeare corpus, bundled
  solely so the demo runs offline with no download step.
- Distributed / mixed-precision / resilience fields on `ExperimentConfig` are
  preserved verbatim so ablation factories match the full-scale configs; the
  compact demo trainer reads only the model, curriculum, optimizer, and
  loss-weight fields.
- Optional layer skipping (`src/layer_skip/`) is inference-only and requires a
  threshold calibrated on held-out data from a trained model
  (`calibrate_skip_threshold`), so the 3M demo does not exercise it.

---

## Acknowledgments

<table>
<thead>
<tr>
<th align="left">Special Thanks — <a href="https://modal.com">Modal</a> Academic Program</th>
</tr>
</thead>
<tbody>
<tr>
<td>

We would like to pay **special thanks to [Modal](https://modal.com)** for their
continuous support through the **Modal Academic Program**. Their generous
compute credits and responsive platform support have been instrumental in
enabling our model training, ablation studies, and ongoing research iterations.

</td>
</tr>
<tr>
<td>

**Additional Funding & Compute Resources**

- **National Science Foundation (NSF):** Supported under **Grant No. #2451605**.
- **National Artificial Intelligence Research Resource (NAIRR) Pilot:** We
  gratefully acknowledge the computing resources and support provided under
  **Award No. 250100**.

</td>
</tr>
</tbody>
</table>

---

## Citation

If you find this work or codebase useful, please cite our ICLR 2027 paper:

```bibtex
@inproceedings{zhang2027context,
  title     = {Context-Demand-Aware Control for N-gram Transformers},
  author    = {Zhang, Wuyang and Pham, Que Anh and Doiphode, Sonal Dattraj and Pei, Shichao},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

---

## License

MIT — see [LICENSE](LICENSE).
