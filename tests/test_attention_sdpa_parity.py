"""Parity tests for the new SDPA-based ``return_lse`` path.

Validates that the new implementation matches a manually-computed
reference (causal scaled-dot-product attention with optional additive
mask + bias) on:
- Attention output (within bf16/fp32 numerical tolerance)
- Per-head logsumexp of scores (within tight tolerance)

These guard against regressions when the SDPA dispatcher chooses
different backends (Flash-Attention vs memory-efficient vs math).
"""

from __future__ import annotations

import math

import pytest
import torch

from src.toy_transformer.attention import (
    CausalSelfAttention,
    _build_combined_mask,
)
from src.toy_transformer.config import TransformerConfig


def _make_attn(
    d_model: int = 64, num_heads: int = 4, num_kv_heads: int | None = None,
    max_seq_len: int = 128, dropout: float = 0.0,
) -> CausalSelfAttention:
    cfg = TransformerConfig(
        vocab_size=100,
        d_model=d_model,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads or num_heads,
        d_ff=d_model * 4,
        num_layers=1,
        max_seq_len=max_seq_len,
        dropout=dropout,
    )
    return CausalSelfAttention(cfg).eval()


def _reference_attention(
    attn: CausalSelfAttention,
    x: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
    attn_bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Manual scaled-dot-product attention; reference for parity assertions."""
    B, T, _ = x.shape
    H, d = attn.num_heads, attn.d_head
    q = attn.q_proj(x).view(B, T, H, d).transpose(1, 2)
    k = attn.k_proj(x).view(B, T, attn.num_kv_heads, d).transpose(1, 2)
    v = attn.v_proj(x).view(B, T, attn.num_kv_heads, d).transpose(1, 2)
    q, k = attn.rope(q, k, T)
    if attn.num_kv_heads < H:
        repeats = H // attn.num_kv_heads
        k = k.repeat_interleave(repeats, dim=1)
        v = v.repeat_interleave(repeats, dim=1)
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(d)
    causal = torch.triu(
        torch.full((T, T), float("-inf"), device=x.device, dtype=x.dtype),
        diagonal=1,
    )
    scores = scores + causal
    if attn_mask is not None:
        scores = scores + attn_mask
    if attn_bias is not None:
        scores = scores + attn_bias
    log_Z = scores.logsumexp(dim=-1)
    weights = torch.softmax(scores, dim=-1)
    output = weights @ v
    output = output.transpose(1, 2).contiguous().view(B, T, -1)
    return attn.out_proj(output), log_Z


# ---------------------------------------------------------------------------
# Output parity: new path vs manual reference
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("B,T,d_model,H", [
    (1, 32, 64, 4),
    (2, 64, 128, 8),
    (1, 96, 96, 6),
    (3, 16, 32, 2),
])
def test_output_parity_no_mask(B: int, T: int, d_model: int, H: int) -> None:
    """SDPA output matches manual reference on random input, no extra mask."""
    torch.manual_seed(0)
    attn = _make_attn(d_model=d_model, num_heads=H, max_seq_len=T)
    x = torch.randn(B, T, d_model)
    with torch.no_grad():
        out_new, lse_new = attn(x, return_lse=True)
        out_ref, lse_ref = _reference_attention(attn, x)
    assert torch.allclose(out_new, out_ref, atol=1e-5, rtol=1e-4)
    assert torch.allclose(lse_new, lse_ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("B,T,d_model,H", [
    (2, 32, 64, 4),
    (1, 64, 128, 8),
])
def test_output_parity_with_attn_mask(B: int, T: int, d_model: int, H: int) -> None:
    """SDPA output matches reference when an additive attn_mask is provided."""
    torch.manual_seed(1)
    attn = _make_attn(d_model=d_model, num_heads=H, max_seq_len=T)
    x = torch.randn(B, T, d_model)
    attn_mask = -torch.rand(B, H, T, T).abs() * 2.0  # negative, like SpanCtrl
    with torch.no_grad():
        out_new, lse_new = attn(x, attn_mask=attn_mask, return_lse=True)
        out_ref, lse_ref = _reference_attention(attn, x, attn_mask=attn_mask)
    assert torch.allclose(out_new, out_ref, atol=1e-5, rtol=1e-4)
    assert torch.allclose(lse_new, lse_ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("B,T,d_model,H", [
    (2, 32, 64, 4),
    (1, 64, 128, 8),
])
def test_output_parity_with_attn_bias(B: int, T: int, d_model: int, H: int) -> None:
    """SDPA output matches reference when an additive attn_bias is provided."""
    torch.manual_seed(2)
    attn = _make_attn(d_model=d_model, num_heads=H, max_seq_len=T)
    x = torch.randn(B, T, d_model)
    attn_bias = torch.randn(B, H, T, T) * 0.3
    with torch.no_grad():
        out_new, lse_new = attn(x, attn_bias=attn_bias, return_lse=True)
        out_ref, lse_ref = _reference_attention(attn, x, attn_bias=attn_bias)
    assert torch.allclose(out_new, out_ref, atol=1e-5, rtol=1e-4)
    assert torch.allclose(lse_new, lse_ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("B,T,d_model,H", [
    (2, 64, 128, 8),
    (1, 96, 96, 6),
])
def test_output_parity_mask_and_bias(B: int, T: int, d_model: int, H: int) -> None:
    """Both attn_mask and attn_bias active simultaneously."""
    torch.manual_seed(3)
    attn = _make_attn(d_model=d_model, num_heads=H, max_seq_len=T)
    x = torch.randn(B, T, d_model)
    attn_mask = -torch.rand(B, H, T, T).abs()
    attn_bias = torch.randn(B, H, T, T) * 0.2
    with torch.no_grad():
        out_new, lse_new = attn(
            x, attn_mask=attn_mask, attn_bias=attn_bias, return_lse=True,
        )
        out_ref, lse_ref = _reference_attention(
            attn, x, attn_mask=attn_mask, attn_bias=attn_bias,
        )
    assert torch.allclose(out_new, out_ref, atol=1e-5, rtol=1e-4)
    assert torch.allclose(lse_new, lse_ref, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA-only fused kernel")
def test_dtype_mismatch_promoted_mask_handled() -> None:
    """Regression: SpanCtrl/AlignBias may emit fp32 → combined mask is fp32,
    but autocast q is bf16. The fused kernel rejects mismatched bias dtype.
    The forward path must cast the mask back to q.dtype before calling the op.
    """
    torch.manual_seed(11)
    attn = _make_attn(d_model=64, num_heads=4, max_seq_len=32).cuda()
    x = torch.randn(2, 32, 64, device="cuda", dtype=torch.bfloat16)
    # Cast model params to bf16 to match the autocast/FSDP scenario
    attn = attn.to(torch.bfloat16)
    # Promoted-fp32 mask (the realistic case: SpanCtrl outputs fp32)
    attn_mask = -torch.rand(2, 4, 32, 32, device="cuda", dtype=torch.float32)
    attn_bias = torch.randn(2, 4, 32, 32, device="cuda", dtype=torch.float32) * 0.1
    with torch.no_grad():
        out, lse = attn(x, attn_mask=attn_mask, attn_bias=attn_bias, return_lse=True)
    assert out.shape == (2, 32, 64)
    assert lse.shape == (2, 4, 32)
    assert torch.isfinite(out).all()
    assert torch.isfinite(lse).all()


def test_gqa_parity() -> None:
    """Grouped-query attention (num_kv_heads < num_heads) matches reference."""
    torch.manual_seed(4)
    attn = _make_attn(d_model=64, num_heads=8, num_kv_heads=2, max_seq_len=32)
    x = torch.randn(2, 32, 64)
    with torch.no_grad():
        out_new, lse_new = attn(x, return_lse=True)
        out_ref, lse_ref = _reference_attention(attn, x)
    assert torch.allclose(out_new, out_ref, atol=1e-5, rtol=1e-4)
    assert torch.allclose(lse_new, lse_ref, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# Chunked LSE parity (independent of SDPA path)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("T,chunk", [
    (8, 4),       # multiple chunks, T not divisible
    (16, 8),      # multiple chunks, T divisible
    (32, 256),    # chunk larger than T → single tile
    (3, 1),       # tiny T, chunk=1
    (256, 64),    # large T, several chunks
])
def test_chunked_lse_matches_full(T: int, chunk: int) -> None:
    """``_compute_lse_chunked`` matches a single-shot logsumexp of the same
    expression for any chunk size (incl. chunks larger or smaller than T)."""
    torch.manual_seed(5)
    B, H, d = 2, 4, 16
    q = torch.randn(B, H, T, d)
    k = torch.randn(B, H, T, d)
    scale = 1.0 / math.sqrt(d)
    mask = _build_combined_mask(T, q.device, q.dtype, None, None)

    chunked = CausalSelfAttention._compute_lse_chunked(q, k, mask, scale, chunk_size=chunk)
    scores = (q @ k.transpose(-2, -1)) * scale + mask
    full = scores.logsumexp(dim=-1)
    assert torch.allclose(chunked, full, atol=1e-6, rtol=1e-5)


def test_chunked_lse_with_4d_mask() -> None:
    """Chunked LSE handles a fully-broadcast (B, H, T, T) mask correctly."""
    torch.manual_seed(6)
    B, H, T, d = 2, 4, 32, 16
    q = torch.randn(B, H, T, d)
    k = torch.randn(B, H, T, d)
    scale = 1.0 / math.sqrt(d)
    causal = _build_combined_mask(T, q.device, q.dtype, None, None)
    extra = torch.randn(B, H, T, T) * 0.3
    combined = causal + extra

    chunked = CausalSelfAttention._compute_lse_chunked(q, k, combined, scale, chunk_size=8)
    scores = (q @ k.transpose(-2, -1)) * scale + combined
    full = scores.logsumexp(dim=-1)
    assert torch.allclose(chunked, full, atol=1e-6, rtol=1e-5)


def test_chunked_lse_no_mask() -> None:
    """``combined_mask=None`` short-circuits cleanly."""
    torch.manual_seed(7)
    B, H, T, d = 1, 2, 16, 8
    q = torch.randn(B, H, T, d)
    k = torch.randn(B, H, T, d)
    scale = 1.0 / math.sqrt(d)
    chunked = CausalSelfAttention._compute_lse_chunked(q, k, None, scale, chunk_size=4)
    scores = (q @ k.transpose(-2, -1)) * scale
    full = scores.logsumexp(dim=-1)
    assert torch.allclose(chunked, full, atol=1e-6, rtol=1e-5)


# ---------------------------------------------------------------------------
# Combined-mask helper
# ---------------------------------------------------------------------------


def test_build_combined_mask_causal_only() -> None:
    """No extras → pure causal upper-triangular -inf mask."""
    T = 8
    m = _build_combined_mask(T, torch.device("cpu"), torch.float32, None, None)
    # Upper triangle (excluding diagonal) must be -inf
    assert torch.isinf(m[1, 2]) and m[1, 2] < 0
    assert torch.isinf(m[5, 6]) and m[5, 6] < 0
    # Lower triangle and diagonal must be 0
    assert m[3, 0] == 0.0
    assert m[3, 3] == 0.0


def test_build_combined_mask_propagates_inf() -> None:
    """Adding finite values to -inf entries keeps them -inf (causal preserved)."""
    T = 4
    extra = torch.randn(2, 3, T, T)
    m = _build_combined_mask(T, torch.device("cpu"), torch.float32, extra, None)
    # Upper-triangular position should still be -inf despite the bias add
    assert torch.isinf(m[1, 0, 1, 2]) and m[1, 0, 1, 2] < 0
    # Lower-triangular position should equal the bias (causal contributes 0)
    assert torch.isclose(m[1, 0, 2, 1], extra[1, 0, 2, 1])
