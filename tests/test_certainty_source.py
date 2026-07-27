"""Tests for the pluggable certainty sources.

The load-bearing test here is causality. A certainty source feeds the attention
mask, the alignment bias and the residual gate, so if ``c_i`` depended on a
token at position ``> i`` the model would be quietly non-causal and every
perplexity it produced would be invalid. ``test_source_is_causal`` checks that
by perturbation for every source, which is the only check that would actually
catch a mis-padded convolution.
"""

from __future__ import annotations

import math

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from src.certainty_source import (
    SOURCE_NAMES,
    CausalShortConv,
    ConstantCertaintySource,
    DraftHeadCertaintySource,
    build_certainty_source,
)
from src.dense_longitudinal.config import DenseLongitudinalConfig

VOCAB = 37


def make_config(**overrides) -> DenseLongitudinalConfig:
    base = dict(
        num_layers=2, d_model=32, num_heads=4, d_u=8, d_ff=64,
        vocab_size=VOCAB, max_seq_len=32, dropout=0.0,
        num_buckets=256, num_sub_tables=2, sub_table_dim=8,
    )
    base.update(overrides)
    return DenseLongitudinalConfig(**base)


def fit_if_needed(source, vocab_size=None):
    """Fit statistics-based sources so parametrized sweeps can use them."""
    fit = getattr(source, "fit", None)
    if fit is not None:
        torch.manual_seed(0)
        fit(torch.randint(0, vocab_size or source.vocab_size, (2000,)))
    return source


@pytest.mark.parametrize("name", SOURCE_NAMES)
def test_source_shapes_and_range(name):
    src = fit_if_needed(build_certainty_source(make_config(certainty_source=name)), VOCAB)
    ids = torch.randint(0, VOCAB, (3, 12))
    out = src(ids, targets=ids)

    assert out.embedding.shape == (3, 12, 32)
    assert out.features.shape == (3, 12, 8)
    assert out.certainty.shape == (3, 12)
    assert torch.all(out.certainty >= 0.0) and torch.all(out.certainty <= 1.0)
    assert torch.isfinite(out.embedding).all()
    assert torch.isfinite(out.certainty).all()


@pytest.mark.parametrize("name", SOURCE_NAMES)
def test_source_is_causal(name):
    """c_i and u_i must not move when a token at position > i changes."""
    torch.manual_seed(0)
    src = fit_if_needed(build_certainty_source(make_config(certainty_source=name)), VOCAB)
    src.eval()

    ids = torch.randint(0, VOCAB, (2, 16))
    cut = 9  # perturb everything from here on

    perturbed = ids.clone()
    perturbed[:, cut:] = (perturbed[:, cut:] + 1) % VOCAB

    with torch.no_grad():
        a = src(ids)
        b = src(perturbed)

    assert torch.allclose(a.certainty[:, :cut], b.certainty[:, :cut], atol=1e-6), (
        f"{name}: certainty at positions < {cut} changed when future tokens changed"
    )
    assert torch.allclose(a.features[:, :cut], b.features[:, :cut], atol=1e-6), (
        f"{name}: features at positions < {cut} changed when future tokens changed"
    )


@pytest.mark.parametrize("name", ["local_conv", "draft_head"])
def test_local_sources_do_use_recent_context(name):
    """The mirror of the causality test: the signal must not ignore context.

    A convolution that was accidentally made position-wise would pass the
    causality test trivially, so assert the opposite direction too.
    """
    torch.manual_seed(0)
    src = build_certainty_source(
        make_config(certainty_source=name, local_conv_kernel=4)
    )
    src.eval()

    ids = torch.randint(0, VOCAB, (2, 16))
    perturbed = ids.clone()
    perturbed[:, 5] = (perturbed[:, 5] + 1) % VOCAB

    with torch.no_grad():
        a = src(ids)
        b = src(perturbed)

    # Position 6 is inside the kernel-4 window of position 5 → must react.
    assert not torch.allclose(a.certainty[:, 6], b.certainty[:, 6], atol=1e-8), (
        f"{name}: certainty ignores the preceding token; conv is not mixing"
    )


@given(
    kernel=st.integers(min_value=1, max_value=6),
    seq_len=st.integers(min_value=1, max_value=24),
)
@settings(max_examples=25, deadline=None)
def test_causal_short_conv_shape_and_causality(kernel, seq_len):
    torch.manual_seed(0)
    conv = CausalShortConv(d_model=16, kernel_size=kernel)
    x = torch.randn(2, seq_len, 16)
    out = conv(x)
    assert out.shape == x.shape

    if seq_len >= 2:
        perturbed = x.clone()
        perturbed[:, -1, :] += 5.0
        with torch.no_grad():
            assert torch.allclose(conv(x)[:, :-1], conv(perturbed)[:, :-1], atol=1e-6)


def test_causal_short_conv_rejects_bad_kernel():
    with pytest.raises(ValueError, match="kernel_size"):
        CausalShortConv(d_model=8, kernel_size=0)


def test_constant_source_is_exactly_neutral():
    src = ConstantCertaintySource(vocab_size=VOCAB, d_model=32, d_u=8)
    out = src(torch.randint(0, VOCAB, (2, 7)))
    assert torch.all(out.certainty == 0.5)
    assert torch.all(out.features == 0.0)


def test_draft_head_certainty_is_one_minus_normalized_entropy():
    torch.manual_seed(0)
    src = DraftHeadCertaintySource(vocab_size=VOCAB, d_model=32, d_u=8)
    ids = torch.randint(0, VOCAB, (2, 10))
    out = src(ids, targets=ids)

    assert out.local_entropy is not None
    assert torch.all(out.local_entropy >= 0.0) and torch.all(out.local_entropy <= 1.0)
    assert torch.allclose(out.certainty, 1.0 - out.local_entropy, atol=1e-6)

    assert out.aux_loss is not None
    assert out.aux_loss.ndim == 0 and torch.isfinite(out.aux_loss)
    # An untrained draft head should start near-uniform, so loss ≈ log(V).
    assert out.aux_loss.item() == pytest.approx(math.log(VOCAB), rel=0.25)


def test_draft_head_certainty_is_not_saturated_at_init():
    """Guards the logit-scale fix.

    Tied to an N(0, 1) embedding table, unscaled dot-product logits grow with
    sqrt(d_model), the draft distribution collapses to near-one-hot, and the
    certainty signal is a constant 1.0 before a single gradient step — a dead
    controller. Assert the signal is both off the ceiling and non-degenerate.
    """
    torch.manual_seed(0)
    src = DraftHeadCertaintySource(vocab_size=VOCAB, d_model=64, d_u=8)
    out = src(torch.randint(0, VOCAB, (4, 32)))

    assert out.certainty.mean().item() < 0.5, (
        "draft certainty saturated toward 1 at init — logits are too large"
    )
    assert out.certainty.std().item() > 1e-3, (
        "draft certainty is constant across tokens — no discriminative signal"
    )


def test_draft_head_aux_loss_is_none_without_targets():
    src = DraftHeadCertaintySource(vocab_size=VOCAB, d_model=32, d_u=8)
    assert src(torch.randint(0, VOCAB, (2, 6))).aux_loss is None


@pytest.mark.parametrize("name", SOURCE_NAMES)
def test_source_gradients_flow(name):
    src = fit_if_needed(build_certainty_source(make_config(certainty_source=name)), VOCAB)
    ids = torch.randint(0, VOCAB, (2, 8))
    out = src(ids, targets=ids)
    (out.certainty.sum() + out.embedding.sum()).backward()

    trainable = [p for p in src.parameters() if p.requires_grad]
    assert trainable, f"{name}: source has no trainable parameters"
    if name not in ("constant", "ngram_stats"):  # no learnable path from certainty
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in trainable), (
            f"{name}: no gradient reached any parameter"
        )


def test_mix_into_embedding_changes_the_input_representation():
    torch.manual_seed(0)
    ids = torch.randint(0, VOCAB, (2, 8))

    plain = build_certainty_source(
        make_config(certainty_source="local_conv", mix_local_into_embedding=False)
    )
    torch.manual_seed(0)
    mixed = build_certainty_source(
        make_config(certainty_source="local_conv", mix_local_into_embedding=True)
    )

    with torch.no_grad():
        # Default keeps e_0 as the bare token embedding.
        assert torch.allclose(
            plain(ids).embedding, plain.token_embedding(ids), atol=1e-6
        )
        assert not torch.allclose(
            mixed(ids).embedding, mixed.token_embedding(ids), atol=1e-6
        )


class _UnknownSourceConfig:
    """Bypasses ``DenseLongitudinalConfig`` validation to reach the factory."""

    certainty_source = "definitely_not_a_source"
    vocab_size = VOCAB
    d_model = 32
    d_u = 8


def test_unknown_source_name_raises_in_factory():
    with pytest.raises(ValueError, match="unknown certainty_source"):
        build_certainty_source(_UnknownSourceConfig())


def test_unknown_source_name_raises_in_config():
    with pytest.raises(ValueError, match="certainty_source must be one of"):
        make_config(certainty_source="definitely_not_a_source")
