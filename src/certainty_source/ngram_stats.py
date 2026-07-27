"""Corpus-statistics certainty: local predictability without an N-gram branch.

The paper's control signal is justified by an empirical property of the N-gram
embedding: it separates locally-predictable positions from ambiguous ones well
enough to draft tokens. That property belongs to the *corpus*, not to the
architecture — count-based n-gram models recover it directly, which is why
suffix-array n-gram engines reach ~47% next-token accuracy and why n-gram
drafters work in speculative decoding without any learned draft network.

This source makes the signal explicit for a dense Transformer. A backoff
n-gram model is estimated once over the training corpus and stored in hashed
tables; at run time each position costs a hash and a few gathers, and yields

    c_i = 1 - H(p̂(· | x_{i-L+1..i})) / log V

the smoothed conditional entropy of the next token given local context. Three
properties matter:

1. **Parameter-free.** ``c`` has no learnable path, so what it means is fixed by
   the corpus rather than by the training objective. The signal is the same
   quantity at step 0 and at convergence.
2. **Causal.** The context for position ``i`` is the ``L`` tokens ending at
   ``i``; predicting ``x_{i+1}`` from it uses nothing later.
3. **Architecture-agnostic.** Nothing here assumes N-gram embeddings, so it
   drops onto an ordinary Transformer unchanged.

Estimation uses add-λ smoothing, which matters more than it looks: an
unsmoothed context seen once has a single observed continuation and therefore
zero entropy, so the rarest contexts would masquerade as the most predictable.
Smoothing sends sparsely-attested contexts toward maximum entropy instead, and
an entirely unseen context lands exactly at ``log V``.

Hash collisions merge distinct contexts into one bucket. That mixes their
continuation distributions and can only *raise* entropy, so the failure mode is
conservative: collisions make the model look less certain, never more.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from src.certainty_source.base import CertaintySource, CertaintySourceOutput
from src.ngram_embedding.hash import PolynomialRollingHash


class NgramStatsCertaintySource(CertaintySource):
    """Certainty from a fitted, hashed backoff n-gram model.

    Args:
        vocab_size: token vocabulary size.
        d_model: model width (the token embedding this source owns).
        d_u: controller feature width.
        max_context: longest context length L used for the conditional
            distribution. Backoff considers L, L-1, ..., 1.
        num_buckets: size of each hashed statistics table.
        smoothing: add-λ mass given to every vocabulary item.
        min_count: a context must be attested at least this many times for its
            order to be selected; otherwise the model backs off.
        hash_base: base of the polynomial rolling hash.

    The statistics live in buffers, so they travel with ``state_dict`` and
    ``.to(device)`` and never receive gradients.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        d_u: int,
        max_context: int = 3,
        num_buckets: int = 1 << 18,
        smoothing: float = 0.1,
        min_count: int = 5,
        hash_base: int = 31,
    ) -> None:
        super().__init__()
        if max_context < 1:
            raise ValueError(f"max_context must be >= 1, got {max_context}")
        if smoothing <= 0.0:
            raise ValueError(f"smoothing must be > 0, got {smoothing}")

        self.vocab_size = vocab_size
        self.max_context = max_context
        self.num_buckets = num_buckets
        self.smoothing = smoothing
        self.min_count = min_count
        self.hasher = PolynomialRollingHash(base=hash_base, num_buckets=num_buckets)

        self.token_embedding = nn.Embedding(vocab_size, d_model)

        # Conditional next-token statistics per context length 1..max_context:
        #   n_table — total observations of the context
        #   k_table — number of distinct continuations seen
        #   a_table — sum over seen continuations of (c + λ)·log(c + λ)
        # Together these give the smoothed entropy in closed form.
        shape = (max_context, num_buckets)
        self.register_buffer("n_table", torch.zeros(shape))
        self.register_buffer("k_table", torch.zeros(shape))
        self.register_buffer("a_table", torch.zeros(shape))
        # Raw window counts for lengths 1..max_context+1, used for surprisal.
        self.register_buffer(
            "win_count", torch.zeros(max_context + 1, num_buckets),
        )
        self.register_buffer("max_n", torch.ones(()))
        self.register_buffer("fitted", torch.zeros((), dtype=torch.bool))

        # The only learnable part: a projection of the statistics into the
        # controller feature space. The certainty scalar itself stays fixed.
        self.feature_proj = nn.Linear(4, d_u)
        nn.init.xavier_uniform_(self.feature_proj.weight)
        nn.init.zeros_(self.feature_proj.bias)

    # -- fitting ---------------------------------------------------------

    @torch.no_grad()
    def fit(self, tokens: torch.Tensor, chunk_size: int = 1 << 22) -> None:
        """Estimate the n-gram statistics from a 1-D stream of token ids.

        Args:
            tokens: 1-D ``torch.long`` tensor of the training corpus.
            chunk_size: positions processed per pass, bounding the peak memory
                of the unique-and-count step on long corpora.
        """
        if tokens.ndim != 1:
            raise ValueError(f"tokens must be 1-D, got {tokens.ndim}-D")
        if tokens.numel() < 2:
            raise ValueError("need at least 2 tokens to fit")

        device = self.n_table.device
        tokens = tokens.to(device=device, dtype=torch.long)
        V = self.vocab_size
        lam = self.smoothing

        self.n_table.zero_()
        self.k_table.zero_()
        self.a_table.zero_()
        self.win_count.zero_()

        for length in range(1, self.max_context + 2):
            buckets = self._window_buckets(tokens.unsqueeze(0), length)[0]
            self.win_count[length - 1].scatter_add_(
                0, buckets, torch.ones_like(buckets, dtype=self.win_count.dtype),
            )

            if length > self.max_context:
                continue  # this length exists only as a surprisal numerator

            # Conditional statistics: pair each context with its continuation.
            ctx = buckets[:-1]
            nxt = tokens[1:]
            row = length - 1
            for start in range(0, ctx.numel(), chunk_size):
                sl = slice(start, start + chunk_size)
                key = ctx[sl] * V + nxt[sl]
                uniq, counts = torch.unique(key, return_counts=True)
                bucket_of = torch.div(uniq, V, rounding_mode="floor")
                counts_f = counts.to(self.n_table.dtype)
                self.n_table[row].scatter_add_(0, bucket_of, counts_f)
                self.k_table[row].scatter_add_(
                    0, bucket_of, torch.ones_like(counts_f),
                )
                smoothed = counts_f + lam
                self.a_table[row].scatter_add_(
                    0, bucket_of, smoothed * smoothed.log(),
                )

        self.max_n.fill_(float(self.n_table.max().clamp(min=1.0)))
        self.fitted.fill_(True)

    @classmethod
    def from_corpus(
        cls, tokens: torch.Tensor, **kwargs,
    ) -> "NgramStatsCertaintySource":
        """Build and fit in one call."""
        source = cls(**kwargs)
        source.fit(tokens)
        return source

    # -- statistics ------------------------------------------------------

    def _window_buckets(self, token_ids: torch.Tensor, length: int) -> torch.Tensor:
        """Hash the ``length``-token window ending at each position.

        Left-padding only, so the window at position ``i`` covers
        ``[i-length+1, i]`` and never reaches forward. Fitting and inference
        share this function, so padded prefixes hash identically in both.
        """
        padded = F.pad(token_ids, (length - 1, 0), value=0)
        windows = padded.unfold(dimension=-1, size=length, step=1)
        return self.hasher(windows)

    def _smoothed_entropy(
        self, n: torch.Tensor, k: torch.Tensor, a: torch.Tensor,
    ) -> torch.Tensor:
        """Entropy of the add-λ smoothed conditional distribution.

        For seen continuations ``p_w = (c_w + λ)/Z`` and for the ``V - k``
        unseen ones ``p_0 = λ/Z``, with ``Z = N + λV``. Expanding
        ``H = -Σ p log p`` and grouping the unseen mass gives

            H = -A/Z + (log Z / Z)·(N + λk) + (V - k)·(λ/Z)·(log Z - log λ)

        which needs only the three accumulators. An unseen context has
        ``N = k = A = 0`` and reduces exactly to ``log V``.
        """
        lam = self.smoothing
        V = float(self.vocab_size)
        z = n + lam * V
        log_z = z.log()
        seen = -a / z + (log_z / z) * (n + lam * k)
        unseen = (V - k) * (lam / z) * (log_z - math.log(lam))
        return (seen + unseen).clamp(min=0.0)

    def local_statistics(self, token_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        """Per-position n-gram statistics, with backoff across context lengths.

        Returns a dict of ``(batch, seq_len)`` tensors:
            ``entropy``   — normalized smoothed entropy in [0, 1]
            ``certainty`` — ``1 - entropy``
            ``confidence``— how well-attested the selected context is, in [0, 1]
            ``surprisal`` — normalized ``-log p̂(x_i | context)`` in [0, 1]
            ``order``     — selected context length / ``max_context``
        """
        if not bool(self.fitted):
            raise RuntimeError(
                "NgramStatsCertaintySource is unfitted — call .fit(tokens) with "
                "the training corpus before running the model."
            )

        B, T = token_ids.shape
        log_v = math.log(self.vocab_size)
        lam = self.smoothing

        # Longest context first, so the first sufficiently-attested order wins.
        entropy = token_ids.new_full((B, T), 0.0, dtype=self.n_table.dtype)
        n_sel = torch.zeros_like(entropy)
        surprisal = torch.zeros_like(entropy)
        order = torch.zeros_like(entropy)
        chosen = torch.zeros((B, T), dtype=torch.bool, device=token_ids.device)

        for length in range(self.max_context, 0, -1):
            row = length - 1
            ctx_buckets = self._window_buckets(token_ids, length)
            n = self.n_table[row][ctx_buckets]
            k = self.k_table[row][ctx_buckets]
            a = self.a_table[row][ctx_buckets]

            h = self._smoothed_entropy(n, k, a)

            # p̂(x_i | ctx ending at i-1): the (length+1)-window ending at i
            # over the length-window ending at i-1.
            joint = self._window_buckets(token_ids, length + 1)
            joint_count = self.win_count[length][joint]
            prev_n = F.pad(n[:, :-1], (1, 0), value=0.0)
            s = -((joint_count + lam) / (prev_n + lam * self.vocab_size)).log()

            # Take this order where it is attested and nothing was chosen yet;
            # length 1 is the floor and is taken unconditionally.
            take = (~chosen) & ((n >= self.min_count) | (length == 1))
            entropy = torch.where(take, h, entropy)
            n_sel = torch.where(take, n, n_sel)
            surprisal = torch.where(take, s, surprisal)
            order = torch.where(
                take, torch.full_like(order, float(length)), order,
            )
            chosen = chosen | take

        return {
            "entropy": (entropy / log_v).clamp(0.0, 1.0),
            "certainty": (1.0 - entropy / log_v).clamp(0.0, 1.0),
            "confidence": (
                torch.log1p(n_sel) / math.log1p(float(self.max_n))
            ).clamp(0.0, 1.0),
            "surprisal": (surprisal / log_v).clamp(0.0, 1.0),
            "order": order / self.max_context,
        }

    # -- forward ---------------------------------------------------------

    def forward(
        self,
        token_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> CertaintySourceOutput:
        stats = self.local_statistics(token_ids)
        emb = self.token_embedding(token_ids)

        feature_stack = torch.stack(
            [
                stats["certainty"],
                stats["confidence"],
                stats["surprisal"],
                stats["order"],
            ],
            dim=-1,
        ).to(emb.dtype)

        return CertaintySourceOutput(
            embedding=emb,
            features=self.feature_proj(feature_stack),
            certainty=stats["certainty"].to(emb.dtype),
            local_entropy=stats["entropy"].to(emb.dtype),
        )
