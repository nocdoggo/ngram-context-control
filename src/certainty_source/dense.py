"""Certainty sources for dense (non-N-gram) Transformers.

The paper's control signal comes from the N-gram branch, which works because
that branch aggregates short-range dependencies and is good enough at local
prediction to serve as a speculative-decoding draft model — so its output
separates locally-resolved positions from locally-ambiguous ones.

An ordinary Transformer has no such branch. These four sources span the design
space of replacements, ordered from "no local context at all" to "an explicit
local predictor", and are meant to be run against each other as an ablation:

* ``EmbeddingCertaintySource``  — control. The head sees only the token
  embedding, no context. The paper argues a standard token embedding cannot
  carry enough local structure; this is the config that tests that claim.
* ``LocalConvCertaintySource``  — a causal depthwise short convolution over the
  embeddings, i.e. a *learned* n-gram. Kernel widths of 3-5 are the standard
  choice for short convolutions in LM Transformers.
* ``DraftHeadCertaintySource``  — the closest analogue of the paper's argument.
  A local draft distribution over the next token is computed from the same
  short convolution, and certainty is one minus its normalized entropy. The
  signal *means* local predictability by construction rather than by hope.
* ``ConstantCertaintySource``   — control. c ≡ 0.5, which disables the
  predictive half entirely and leaves the PID controller running purely as
  feedback. Isolates how much of the benefit is reactive.

All four are causal by construction; the convolution is left-padded so output
position ``t`` sees inputs ``[t-k+1, t]`` only.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from src.certainty_controller.controller import CertaintyController
from src.certainty_source.base import (
    CertaintySource,
    CertaintySourceOutput,
    FeatureHead,
)


class CausalShortConv(nn.Module):
    """Causal depthwise short convolution + pointwise mix.

    The dense stand-in for the N-gram lookup: at position ``i`` it aggregates
    the ``kernel_size`` most recent token embeddings, giving a local-context
    vector available *before* any attention runs. Depthwise + pointwise keeps
    the cost at ``O(T * d * k + T * d^2)`` with no quadratic term.
    """

    def __init__(self, d_model: int, kernel_size: int = 4) -> None:
        super().__init__()
        if kernel_size < 1:
            raise ValueError(f"kernel_size must be >= 1, got {kernel_size}")
        self.kernel_size = kernel_size
        self.depthwise = nn.Conv1d(
            d_model, d_model, kernel_size=kernel_size, groups=d_model, bias=False,
        )
        self.pointwise = nn.Linear(d_model, d_model, bias=False)
        nn.init.xavier_uniform_(self.pointwise.weight)

    def forward(self, embedding: torch.Tensor) -> torch.Tensor:
        """(batch, seq_len, d_model) → (batch, seq_len, d_model), causally."""
        x = embedding.transpose(1, 2)              # (B, D, T)
        # Left-pad only: output t depends on inputs [t-k+1, t]. This is the
        # single line that makes the whole source causal.
        x = F.pad(x, (self.kernel_size - 1, 0))
        x = self.depthwise(x).transpose(1, 2)      # (B, T, D)
        return self.pointwise(F.gelu(x))


class EmbeddingCertaintySource(CertaintySource):
    """Control: certainty read straight off the token embedding, no context."""

    def __init__(self, vocab_size: int, d_model: int, d_u: int) -> None:
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.controller = CertaintyController(d_model=d_model, d_u=d_u)

    def forward(
        self,
        token_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> CertaintySourceOutput:
        emb = self.token_embedding(token_ids)
        ctrl = self.controller(emb)
        return CertaintySourceOutput(
            embedding=emb, features=ctrl.features, certainty=ctrl.certainty,
        )


class LocalConvCertaintySource(CertaintySource):
    """A learned n-gram: causal short conv over embeddings drives the head.

    ``mix_into_embedding`` controls whether the local context also enriches the
    representation handed to layer 0. Default False, which keeps the comparison
    honest: any gain then comes from *control*, not from the extra local mixing
    capacity that the convolution adds. Setting it True mirrors the N-gram
    model, where the branch enriches the input as well.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        d_u: int,
        kernel_size: int = 4,
        mix_into_embedding: bool = False,
    ) -> None:
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.local_conv = CausalShortConv(d_model, kernel_size=kernel_size)
        self.controller = CertaintyController(d_model=d_model, d_u=d_u)
        self.mix_into_embedding = mix_into_embedding

    def forward(
        self,
        token_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> CertaintySourceOutput:
        emb = self.token_embedding(token_ids)
        local = self.local_conv(emb)
        ctrl = self.controller(local)
        # Match the N-gram model's (token + branch) / 2 when mixing is on.
        embedding = (emb + local) / 2 if self.mix_into_embedding else emb
        return CertaintySourceOutput(
            embedding=embedding, features=ctrl.features, certainty=ctrl.certainty,
        )


class DraftHeadCertaintySource(CertaintySource):
    """Certainty as one minus the normalized entropy of a local draft model.

    The N-gram branch earns its role as a control signal by being a usable
    draft model for the next token. This source makes that mechanism explicit:
    a weight-tied head over the causal short convolution produces a local
    next-token distribution, and

        c_i = 1 - H(p_i) / log(V)

    which is exactly "how predictable is this position from local context",
    with no free parameters to learn a different meaning. The draft head is
    trained by an auxiliary next-token loss returned in ``aux_loss``.

    Cost note: the draft logits are ``(B, T, V)``. At character-level or
    small-vocab scale this is free; at a 50k vocab it is a real allocation and
    would want a factored or sampled-softmax head. Weight tying at least keeps
    the parameter count at zero.

    Initialization note: the head is tied to an ``nn.Embedding`` table, whose
    default ``N(0, 1)`` entries make the raw dot-product logits scale with
    ``sqrt(d_model)``. Left alone, that produces a near-one-hot draft
    distribution, entropy ≈ 0, and therefore ``c_i ≈ 1`` for *every* token —
    the signal is dead before training starts. ``logit_scale`` is initialized
    to ``d_model ** -0.5`` so the draft distribution begins near-uniform, and
    is learnable so the model can sharpen it as the head becomes informative.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        d_u: int,
        kernel_size: int = 4,
        mix_into_embedding: bool = False,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.local_conv = CausalShortConv(d_model, kernel_size=kernel_size)
        self.feature_head = FeatureHead(d_model, d_u)
        self.draft_norm = nn.LayerNorm(d_model)
        self.logit_scale = nn.Parameter(torch.tensor(d_model ** -0.5))
        self.mix_into_embedding = mix_into_embedding

    def forward(
        self,
        token_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> CertaintySourceOutput:
        emb = self.token_embedding(token_ids)
        local = self.local_conv(emb)

        # Weight-tied draft head — a local-context-only next-token predictor.
        draft_logits = self.logit_scale * F.linear(
            self.draft_norm(local), self.token_embedding.weight,
        )

        # Normalized Shannon entropy via H = logZ - E_p[z]; avoids allocating
        # log_softmax on top of softmax.
        log_z = draft_logits.logsumexp(dim=-1)
        probs = torch.softmax(draft_logits, dim=-1)
        entropy = log_z - (probs * draft_logits).sum(dim=-1)
        norm_entropy = (entropy / math.log(self.vocab_size)).clamp(0.0, 1.0)
        certainty = 1.0 - norm_entropy

        aux_loss = None
        if targets is not None:
            aux_loss = F.cross_entropy(
                draft_logits[:, :-1, :].reshape(-1, self.vocab_size),
                targets[:, 1:].reshape(-1),
            )

        embedding = (emb + local) / 2 if self.mix_into_embedding else emb
        return CertaintySourceOutput(
            embedding=embedding,
            features=self.feature_head(local),
            certainty=certainty,
            aux_loss=aux_loss,
            local_entropy=norm_entropy,
        )


class ConstantCertaintySource(CertaintySource):
    """Control: c ≡ 0.5, no predictive signal at all.

    With the PID controller enabled this leaves a purely *reactive* system —
    everything the actuators do comes from attention entropy. It answers "how
    much of the framework survives without the predictive half?", which is the
    question a dense-Transformer adaptation has to face first.
    """

    def __init__(self, vocab_size: int, d_model: int, d_u: int) -> None:
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.d_u = d_u

    def forward(
        self,
        token_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> CertaintySourceOutput:
        emb = self.token_embedding(token_ids)
        B, T, _ = emb.shape
        return CertaintySourceOutput(
            embedding=emb,
            features=emb.new_zeros(B, T, self.d_u),
            certainty=emb.new_full((B, T), 0.5),
        )
