"""Tier 8b — tests for the batched exact-entropy path and LSE/exact comparison.

Covers:
1. Shape and type contract of ``return_exact_entropy``.
2. Numerical equivalence: batched exact entropy matches the head-by-head
   ``return_entropy`` loop to within floating-point tolerance.
3. Mutual-exclusivity with other return flags.
4. End-to-end routing through ``LongitudinalTransformer`` with
   ``entropy_mode='exact'`` produces finite outputs and identical shapes
   to the ``'lse_proxy'`` path.
5. ``LongitudinalConfig`` validation of ``entropy_mode``.
6. ``pid_exact_full_config`` / ``ver_b_exact_config`` ablation factories.
"""

from __future__ import annotations

import pytest
import torch
from hypothesis import given, settings
import hypothesis.strategies as st

from src.toy_transformer.attention import CausalSelfAttention
from src.toy_transformer.config import TransformerConfig
from src.longitudinal_attention.config import LongitudinalConfig
from src.longitudinal_attention.model import LongitudinalTransformer
from src.experiment.ablations import (
    pid_exact_full_config,
    pid_full_config,
    ver_b_config,
    ver_b_exact_config,
)


def _make_attention(d_model: int, num_heads: int) -> CausalSelfAttention:
    config = TransformerConfig(
        vocab_size=100,
        d_model=d_model,
        num_heads=num_heads,
        num_kv_heads=num_heads,
        d_ff=d_model * 4,
        num_layers=1,
        max_seq_len=64,
    )
    return CausalSelfAttention(config)


# ---------------------------------------------------------------------------
# Shape + type contract
# ---------------------------------------------------------------------------


@given(
    batch_size=st.integers(min_value=1, max_value=3),
    seq_len=st.integers(min_value=1, max_value=16),
    d_model=st.sampled_from([16, 32]),
    num_heads=st.sampled_from([1, 2, 4]),
)
@settings(max_examples=200, deadline=None)
def test_property_exact_entropy_shape(
    batch_size: int, seq_len: int, d_model: int, num_heads: int,
) -> None:
    attn = _make_attention(d_model, num_heads)
    x = torch.randn(batch_size, seq_len, d_model)

    with torch.no_grad():
        result = attn(x, return_exact_entropy=True)
    assert isinstance(result, tuple)
    attn_out, entropy = result
    assert attn_out.shape == (batch_size, seq_len, d_model)
    assert entropy.shape == (batch_size, num_heads, seq_len)
    assert torch.isfinite(entropy).all()


# ---------------------------------------------------------------------------
# Numerical equivalence with the head-by-head loop
# ---------------------------------------------------------------------------


@given(
    batch_size=st.integers(min_value=1, max_value=3),
    seq_len=st.integers(min_value=2, max_value=12),
    d_model=st.sampled_from([16, 32]),
    num_heads=st.sampled_from([1, 2, 4]),
)
@settings(max_examples=100, deadline=None)
def test_property_batched_entropy_matches_head_loop(
    batch_size: int, seq_len: int, d_model: int, num_heads: int,
) -> None:
    """Batched return_exact_entropy output must match return_entropy's
    head-by-head loop to within floating-point tolerance.
    """
    attn = _make_attention(d_model, num_heads)
    attn.eval()
    x = torch.randn(batch_size, seq_len, d_model)

    with torch.no_grad():
        _, entropy_batched = attn(x, return_exact_entropy=True)
        _, entropy_loop = attn(x, return_entropy=True)

    # Both paths compute the same quantity: the per-head Shannon entropy
    # with the LSE-based identity. Differences come only from the eps
    # in ``return_entropy``'s log(w + eps) formulation, so tolerance is
    # loose but clearly sub-1e-4 for normal inputs.
    assert torch.allclose(entropy_batched, entropy_loop, atol=1e-4, rtol=1e-3)


# ---------------------------------------------------------------------------
# Mutual-exclusivity
# ---------------------------------------------------------------------------


def test_exact_entropy_mutually_exclusive_with_lse() -> None:
    attn = _make_attention(d_model=16, num_heads=2)
    x = torch.randn(1, 4, 16)
    with pytest.raises(ValueError, match="At most one of"):
        attn(x, return_lse=True, return_exact_entropy=True)


def test_exact_entropy_mutually_exclusive_with_weights() -> None:
    attn = _make_attention(d_model=16, num_heads=2)
    x = torch.randn(1, 4, 16)
    with pytest.raises(ValueError, match="At most one of"):
        attn(x, return_weights=True, return_exact_entropy=True)


def test_exact_entropy_mutually_exclusive_with_entropy() -> None:
    attn = _make_attention(d_model=16, num_heads=2)
    x = torch.randn(1, 4, 16)
    with pytest.raises(ValueError, match="At most one of"):
        attn(x, return_entropy=True, return_exact_entropy=True)


# ---------------------------------------------------------------------------
# LongitudinalConfig validation
# ---------------------------------------------------------------------------


def test_entropy_mode_default_is_lse_proxy() -> None:
    cfg = LongitudinalConfig()
    assert cfg.entropy_mode == "lse_proxy"


def test_entropy_mode_accepts_exact() -> None:
    cfg = LongitudinalConfig(entropy_mode="exact")
    assert cfg.entropy_mode == "exact"


def test_entropy_mode_rejects_unknown() -> None:
    with pytest.raises(ValueError, match="entropy_mode must be"):
        LongitudinalConfig(entropy_mode="shannon")


# ---------------------------------------------------------------------------
# Model-level integration: routing via entropy_mode
# ---------------------------------------------------------------------------


def _build_longitudinal(entropy_mode: str) -> LongitudinalTransformer:
    cfg = LongitudinalConfig(
        vocab_size=64,
        d_model=16,
        num_heads=2,
        num_kv_heads=2,
        d_ff=32,
        num_layers=2,
        max_seq_len=16,
        use_span_ctrl=False,
        use_align_bias=False,
        use_depth_gate=True,
        use_pid_controller=True,
        use_entropy_controller=False,
        entropy_mode=entropy_mode,
    )
    return LongitudinalTransformer(cfg)


def test_pid_with_exact_entropy_forward_runs() -> None:
    torch.manual_seed(0)
    model = _build_longitudinal("exact")
    model.eval()
    tokens = torch.randint(0, 64, (2, 8))
    with torch.no_grad():
        out = model(tokens)
    assert out.logits.shape == (2, 8, 64)
    assert torch.isfinite(out.logits).all()


def test_pid_exact_and_lse_proxy_same_shapes() -> None:
    """Both entropy modes must produce identical output shapes."""
    torch.manual_seed(0)
    m_lse = _build_longitudinal("lse_proxy")
    torch.manual_seed(0)
    m_exact = _build_longitudinal("exact")
    m_lse.eval()
    m_exact.eval()

    tokens = torch.randint(0, 64, (2, 8))
    with torch.no_grad():
        out_lse = m_lse(tokens)
        out_exact = m_exact(tokens)

    assert out_lse.logits.shape == out_exact.logits.shape
    assert out_lse.certainty.shape == out_exact.certainty.shape


# ---------------------------------------------------------------------------
# Ablation factories
# ---------------------------------------------------------------------------


def test_pid_exact_full_config_sets_exact_mode() -> None:
    cfg = pid_exact_full_config()
    assert cfg.model.use_pid_controller is True
    assert cfg.model.entropy_mode == "exact"


def test_ver_b_exact_config_sets_exact_mode_and_ccei() -> None:
    cfg = ver_b_exact_config()
    assert cfg.model.use_pid_controller is True
    assert cfg.model.use_embedding_reinjection is True
    assert cfg.model.entropy_mode == "exact"


def test_pid_full_config_defaults_to_lse_proxy() -> None:
    cfg = pid_full_config()
    assert cfg.model.entropy_mode == "lse_proxy"


def test_ver_b_config_defaults_to_lse_proxy() -> None:
    cfg = ver_b_config()
    assert cfg.model.entropy_mode == "lse_proxy"
