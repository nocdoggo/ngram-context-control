"""CausalSelfAttention — multi-head attention with causal masking, RoPE, and GQA.

Supports optional additive ``attn_mask`` and ``attn_bias`` on the logits
(Eq. 2 of the paper) for SpanCtrl and AlignBias integration.  Returns the
attention output *before* the residual add so that DepthGate can intercept it.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from src.toy_transformer.config import TransformerConfig
from src.toy_transformer.rope import RotaryPositionEmbedding


# Chunk size for the queries dim in :meth:`_compute_lse_chunked`. 256 keeps
# the per-chunk score tensor at ~92 MB for B=8/H=22/T=2048/bf16 — well below
# H200 L2 capacity, so the matmul stays bandwidth-friendly.
_LSE_CHUNK_SIZE = 256


def _build_combined_mask(
    T: int,
    device: torch.device,
    dtype: torch.dtype,
    attn_mask: torch.Tensor | None,
    attn_bias: torch.Tensor | None,
) -> torch.Tensor:
    """Causal mask + optional additive ``attn_mask`` + ``attn_bias``.

    Returned tensor is broadcastable to ``(B, H, T, T)``. Used by the
    SDPA-based ``return_lse`` path so the causal constraint and any
    SpanCtrl/AlignBias terms can be passed as a single ``attn_mask`` to
    ``F.scaled_dot_product_attention`` (which can't combine ``is_causal``
    with a custom additive mask).
    """
    combined = torch.triu(
        torch.full((T, T), float("-inf"), device=device, dtype=dtype),
        diagonal=1,
    )
    if attn_mask is not None:
        combined = combined + attn_mask
    if attn_bias is not None:
        combined = combined + attn_bias
    return combined


class CausalSelfAttention(nn.Module):
    """Multi-head self-attention with causal masking.

    Supports Grouped Query Attention (GQA) when ``num_kv_heads < num_heads``.
    Accepts optional additive *attn_mask* and *attn_bias* tensors that are
    added to the attention logits before softmax.

    Parameters
    ----------
    config:
        A :class:`TransformerConfig` instance holding all hyperparameters.
    """

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()

        self.num_heads = config.num_heads
        self.num_kv_heads = config.num_kv_heads  # type: ignore[assignment]
        self.d_head = config.d_head

        # Q projects to full num_heads * d_head = d_model
        self.q_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        # K, V project to num_kv_heads * d_head (may be smaller for GQA)
        kv_dim = config.num_kv_heads * config.d_head  # type: ignore[operator]
        self.k_proj = nn.Linear(config.d_model, kv_dim, bias=False)
        self.v_proj = nn.Linear(config.d_model, kv_dim, bias=False)
        # Output projection: d_model → d_model
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=False)

        self.rope = RotaryPositionEmbedding(
            config.d_head, config.max_seq_len, config.rope_base,
        )
        self.attn_dropout = nn.Dropout(config.dropout)

    @staticmethod
    def _compute_lse_chunked(
        q: torch.Tensor,
        k: torch.Tensor,
        combined_mask: torch.Tensor | None,
        scale: float,
        chunk_size: int = _LSE_CHUNK_SIZE,
    ) -> torch.Tensor:
        """Per-head ``logsumexp(q @ k.T * scale + combined_mask)`` in tiles.

        Tiles over the query dimension to keep peak memory at
        ``O(B * H * chunk_size * T)`` instead of ``O(B * H * T * T)``. Total
        FLOPs are unchanged, but tiles fit in cache and don't compete with
        the SDPA workspace for HBM bandwidth.

        ``combined_mask`` may be ``None`` (no mask), shape ``(T, T)``,
        ``(1, 1, T, T)``, or fully expanded ``(B, H, T, T)``. Slicing
        happens along the query dim (dim ``-2``).
        """
        B, H, T, d_head = q.shape
        log_Z = torch.empty(B, H, T, device=q.device, dtype=q.dtype)
        for start in range(0, T, chunk_size):
            end = min(start + chunk_size, T)
            q_chunk = q[:, :, start:end, :]                    # (B, H, c, d)
            scores = (q_chunk @ k.transpose(-2, -1)) * scale   # (B, H, c, T)
            if combined_mask is not None:
                if combined_mask.dim() == 2:
                    scores = scores + combined_mask[start:end, :]
                else:
                    scores = scores + combined_mask[..., start:end, :]
            log_Z[:, :, start:end] = scores.logsumexp(dim=-1)
        return log_Z

    @staticmethod
    def _compute_entropy(
        weights: torch.Tensor, eps: float = 1e-8,
    ) -> torch.Tensor:
        """Compute per-head attention entropy without extra large intermediates.

        Processes one head at a time to avoid allocating a full
        (B, H, T, T) intermediate for the log computation.

        Parameters
        ----------
        weights:
            Post-softmax attention weights ``(B, H, T, T)``.
        eps:
            Small constant to prevent log(0).

        Returns
        -------
        torch.Tensor
            Per-head entropy ``(B, H, T)``.
        """
        B, H, T, _ = weights.shape
        entropy = torch.empty(B, H, T, device=weights.device, dtype=weights.dtype)
        for h in range(H):
            w_h = weights[:, h, :, :]  # (B, T, T)
            entropy[:, h, :] = -(w_h * torch.log(w_h + eps)).sum(dim=-1)
        return entropy

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        attn_bias: torch.Tensor | None = None,
        return_weights: bool = False,
        return_entropy: bool = False,
        return_lse: bool = False,
        return_exact_entropy: bool = False,
        entropy_eps: float = 1e-8,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Compute causal self-attention.

        Parameters
        ----------
        x:
            Pre-normed input of shape ``(batch, seq_len, d_model)``.
        attn_mask:
            Optional additive mask broadcastable to
            ``(batch, num_heads, seq_len, seq_len)``.
        attn_bias:
            Optional additive bias broadcastable to
            ``(batch, num_heads, seq_len, seq_len)``.
        return_weights:
            If True, return a tuple ``(attn_output, attn_weights)`` where
            ``attn_weights`` are the post-softmax, pre-dropout weights of
            shape ``(batch, num_heads, seq_len, seq_len)``.
        return_entropy:
            If True, return a tuple ``(attn_output, per_head_entropy)``
            where ``per_head_entropy`` has shape ``(batch, num_heads, seq_len)``.
            This is memory-efficient: the full weight tensor is computed
            head-by-head and never returned. Mutually exclusive with
            ``return_weights`` and ``return_lse``.
        return_lse:
            If True, return a tuple ``(attn_output, lse)`` where ``lse``
            has shape ``(batch, num_heads, seq_len)`` containing the
            per-head log-sum-exp values. Uses batched softmax (no
            head-by-head loop). Mutually exclusive with ``return_weights``
            and ``return_entropy``.
        return_exact_entropy:
            If True, return a tuple ``(attn_output, per_head_entropy)``
            where ``per_head_entropy`` has shape ``(batch, num_heads, seq_len)``.
            Computes exact Shannon entropy via the batched identity
            ``H = log_Z - sum(softmax(s) * s)`` in a single pass across all
            heads (no head-by-head loop). Faster than ``return_entropy`` on
            GPUs with enough memory to hold the full ``(B, H, T, T)`` weight
            tensor (80GB+ class). Mutually exclusive with the other return
            flags.
        entropy_eps:
            Epsilon for entropy computation (only used when return_entropy=True).

        Returns
        -------
        torch.Tensor or tuple[torch.Tensor, torch.Tensor]
            Attention output of shape ``(batch, seq_len, d_model)``
            (*before* the residual add), optionally paired with
            attention weights, per-head entropy, or LSE values.
        """
        if sum(
            [return_weights, return_entropy, return_lse, return_exact_entropy]
        ) > 1:
            raise ValueError(
                "At most one of return_weights, return_entropy, return_lse, "
                "return_exact_entropy can be True"
            )
        B, T, _ = x.shape

        # --- 1. Project to Q, K, V and reshape to multi-head layout ----------
        q = self.q_proj(x).view(B, T, self.num_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.num_kv_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.num_kv_heads, self.d_head).transpose(1, 2)
        # q: (B, num_heads, T, d_head)
        # k, v: (B, num_kv_heads, T, d_head)

        # --- 2. Apply RoPE to Q and K ----------------------------------------
        q, k = self.rope(q, k, T)

        # --- 3. GQA expansion ------------------------------------------------
        if self.num_kv_heads < self.num_heads:
            repeats = self.num_heads // self.num_kv_heads
            k = k.repeat_interleave(repeats, dim=1)
            v = v.repeat_interleave(repeats, dim=1)
        # k, v now: (B, num_heads, T, d_head)

        scale = 1.0 / math.sqrt(self.d_head)

        # --- 7a. return_lse path: single-pass fused attention + LSE -----------
        # The PID controller's "lse_proxy" entropy mode needs per-head LSE but
        # NOT the full attention weight matrix. The CUDA "efficient attention"
        # op computes both the output AND log-sumexp in a single tiled kernel
        # pass — LSE is a free side product because the backward pass needs
        # it anyway. This avoids the 2x compute of a separate LSE pass.
        #
        # Falls back to a public-API path (SDPA + chunked LSE) on CPU or if
        # the op is unavailable — that path is correct but ~2x slower.
        if return_lse:
            combined_mask = _build_combined_mask(
                T, x.device, q.dtype, attn_mask, attn_bias,
            )
            dropout_p = self.attn_dropout.p if self.training else 0.0
            if q.is_cuda and hasattr(
                torch.ops.aten, "_scaled_dot_product_efficient_attention",
            ):
                # The efficient-attention op requires bias dtype == query dtype.
                # SpanCtrl / AlignBias may emit fp32 tensors (computed outside
                # autocast scope) that promote the combined mask to fp32;
                # cast back to q.dtype so the bf16 forward path stays valid.
                if combined_mask.dtype != q.dtype:
                    combined_mask = combined_mask.to(q.dtype)
                # Fused kernel returns (output, log_sumexp, seed, offset)
                output, log_Z, _, _ = (
                    torch.ops.aten._scaled_dot_product_efficient_attention(
                        q.contiguous(), k.contiguous(), v.contiguous(),
                        combined_mask,
                        True,             # compute_log_sumexp
                        dropout_p,
                        False,            # is_causal (causal baked into mask)
                        scale=scale,
                    )
                )
                # The op may return LSE padded along the seq dim (multiples of
                # the kernel's tile size). Crop back to T and cast to model dtype.
                log_Z = log_Z[..., :T].to(q.dtype)
            else:
                # CPU / fallback path — slower but always correct.
                output = F.scaled_dot_product_attention(
                    q, k, v,
                    attn_mask=combined_mask,
                    dropout_p=dropout_p,
                    is_causal=False,
                )
                log_Z = self._compute_lse_chunked(q, k, combined_mask, scale)
            output = output.transpose(1, 2).contiguous().view(B, T, -1)
            attn_out = self.out_proj(output)
            return attn_out, log_Z

        # --- 4. Scaled dot-product attention logits (legacy paths below) ------
        scores = (q @ k.transpose(-2, -1)) * scale
        # scores: (B, num_heads, T, T)

        # --- 5. Causal mask (upper-triangular -inf) ---------------------------
        causal_mask = torch.triu(
            torch.full((T, T), float("-inf"), device=x.device, dtype=x.dtype),
            diagonal=1,
        )
        scores = scores + causal_mask  # broadcasts over B and H

        # --- 6. Optional additive mask and bias -------------------------------
        if attn_mask is not None:
            scores = scores + attn_mask
        if attn_bias is not None:
            scores = scores + attn_bias

        # --- 7. Softmax → dropout → weighted sum ------------------------------

        # --- 7b. return_entropy path: head-by-head loop (memory-efficient) ----
        # TODO(perf): The head-by-head entropy loop serializes H=32 heads,
        # bottlenecking H100 throughput to ~2,500 tok/s (vs ~15K+ expected).
        # Options to fix:
        #   1. Compute scores head-by-head too (avoid full (B,H,T,T) allocation)
        #      and use flash-attention for the non-entropy path
        #   2. Use a chunked approach: process K heads at a time (e.g. 4)
        #   3. Approximate entropy from a sampled subset of heads
        # With batch=8 on 4×H100, this limits us to ~415 steps in 12 hours.
        # See configs/2b_h100.yaml for current H100 profile.
        #
        # Compute entropy BEFORE softmax using the logsumexp identity:
        #   H(softmax(s)) = logsumexp(s) - sum(softmax(s) * s)
        # This avoids allocating log(weights) which would OOM under
        # activation checkpointing on 24GB GPUs.
        #
        # When return_entropy=True we also compute the attention output
        # head-by-head to avoid materializing the full (B, H, T, T)
        # weight matrix.  This is critical for large batch sizes on
        # H100 (80 GB) where B=16+ with 32 heads and T=2048 would
        # require ~8 GB+ for the weight tensor alone.
        per_head_entropy = None
        if return_entropy:
            per_head_entropy = torch.empty(
                B, self.num_heads, T, device=x.device, dtype=x.dtype,
            )
            output = torch.empty(
                B, self.num_heads, T, self.d_head, device=x.device, dtype=x.dtype,
            )
            log_Z = scores.logsumexp(dim=-1)  # (B, H, T) — small
            for h in range(self.num_heads):
                s_h = scores[:, h, :, :]   # (B, T, T) view — no alloc
                p_h = torch.softmax(s_h, dim=-1)  # (B, T, T) one head
                # E_p[s]: mask out causal positions (s=-inf) BEFORE multiply
                # to avoid 0 * (-inf) = NaN and keep gradients clean.
                s_safe = torch.where(s_h > float("-inf"), s_h, torch.zeros_like(s_h))
                per_head_entropy[:, h, :] = log_Z[:, h, :] - (p_h * s_safe).sum(dim=-1)
                # Compute attention output for this head while we have p_h
                p_h = self.attn_dropout(p_h)
                output[:, h, :, :] = p_h @ v[:, h, :, :]  # (B, T, d_head)
                del p_h, s_safe
            del log_Z, scores

            # --- 8. Reshape and output projection -----------------------------
            output = output.transpose(1, 2).contiguous().view(B, T, -1)
            attn_out = self.out_proj(output)

            return attn_out, per_head_entropy

        # --- 7c. return_exact_entropy path: batched Shannon entropy -----------
        # Uses the identity H = log_Z - sum(softmax(s) * s) with a single
        # batched reduction across all heads. Faster than the head-by-head
        # loop above on GPUs with 80GB+ (A100/H100). Expected overhead vs
        # plain attention: ~2-5% (one extra batched reduction + softmax alloc)
        # compared to ~30% for the head-by-head loop.
        if return_exact_entropy:
            log_Z = scores.logsumexp(dim=-1)  # (B, H, T)
            # Zero out masked positions (s=-inf) before the weighted sum to
            # avoid 0 * (-inf) = NaN under autograd.
            s_safe = torch.where(
                scores > float("-inf"), scores, torch.zeros_like(scores),
            )
            p = torch.softmax(scores, dim=-1)  # (B, H, T, T)
            per_head_entropy = log_Z - (p * s_safe).sum(dim=-1)  # (B, H, T)
            del log_Z, s_safe, scores
            p = self.attn_dropout(p)
            output = p @ v  # (B, H, T, d_head)
            del p

            output = output.transpose(1, 2).contiguous().view(B, T, -1)
            attn_out = self.out_proj(output)
            return attn_out, per_head_entropy

        weights = torch.softmax(scores, dim=-1)
        del scores  # free logits memory immediately

        pre_dropout_weights = weights if return_weights else None
        weights = self.attn_dropout(weights)
        output = weights @ v  # (B, num_heads, T, d_head)
        del weights  # free attention weights memory

        # --- 8. Reshape and output projection ---------------------------------
        output = output.transpose(1, 2).contiguous().view(B, T, -1)
        attn_out = self.out_proj(output)

        if return_weights:
            return attn_out, pre_dropout_weights
        if return_entropy:
            return attn_out, per_head_entropy
        return attn_out
