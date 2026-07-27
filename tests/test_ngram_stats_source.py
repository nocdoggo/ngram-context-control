"""Tests for the corpus-statistics certainty source.

The signal is only worth anything if the estimator is right, so the central
test here compares the closed-form smoothed entropy against a brute-force
computation over the full vocabulary, on a corpus small enough to reason about
by hand. The rest covers the properties the framework depends on: causality,
the unseen-context floor, backoff, and persistence through ``state_dict``.
"""

from __future__ import annotations

import math

import pytest
import torch

from src.certainty_source.ngram_stats import NgramStatsCertaintySource
from src.dense_longitudinal import (
    DenseLongitudinalConfig,
    DenseLongitudinalTransformer,
)


def make_source(vocab_size=8, **kwargs) -> NgramStatsCertaintySource:
    params = dict(
        vocab_size=vocab_size, d_model=16, d_u=8,
        max_context=2, num_buckets=4096, smoothing=0.1, min_count=2,
    )
    params.update(kwargs)
    return NgramStatsCertaintySource(**params)


def test_unfitted_source_raises_rather_than_returning_a_constant():
    src = make_source()
    with pytest.raises(RuntimeError, match="unfitted"):
        src(torch.zeros(1, 4, dtype=torch.long))


def test_unseen_context_sits_exactly_at_maximum_entropy():
    """An unobserved context must report log V, i.e. certainty 0.

    This is what add-λ smoothing buys. Without it an unseen bucket has no
    observed continuations and would report zero entropy — maximum certainty
    for the position we know least about.
    """
    V = 8
    src = make_source(vocab_size=V)
    # Fit on a corpus that only ever uses token 0, so any other context is unseen.
    src.fit(torch.zeros(200, dtype=torch.long))

    n = torch.zeros(1)
    h = src._smoothed_entropy(n, torch.zeros(1), torch.zeros(1))
    assert h.item() == pytest.approx(math.log(V), rel=1e-6)

    stats = src.local_statistics(torch.full((1, 4), 7, dtype=torch.long))
    assert stats["entropy"][0, 1:].max().item() == pytest.approx(1.0, abs=1e-5)
    assert stats["certainty"][0, 1:].max().item() == pytest.approx(0.0, abs=1e-5)


def test_closed_form_entropy_matches_brute_force():
    """Validate the accumulator algebra against an explicit distribution."""
    V = 6
    lam = 0.25
    src = make_source(vocab_size=V, smoothing=lam, max_context=1, num_buckets=65536)

    # Context token 1 is followed by 2 three times and by 3 once.
    corpus = torch.tensor([1, 2, 1, 2, 1, 2, 1, 3], dtype=torch.long)
    src.fit(corpus)

    counts = torch.zeros(V)
    counts[2] = 3.0
    counts[3] = 1.0
    z = counts.sum() + lam * V
    probs = (counts + lam) / z
    expected = float(-(probs * probs.log()).sum())

    bucket = src._window_buckets(torch.tensor([[1]]), 1)[0, 0]
    got = src._smoothed_entropy(
        src.n_table[0][bucket].reshape(1),
        src.k_table[0][bucket].reshape(1),
        src.a_table[0][bucket].reshape(1),
    )
    assert got.item() == pytest.approx(expected, rel=1e-5)


def test_predictable_corpus_yields_higher_certainty_than_random_one():
    V = 8
    torch.manual_seed(0)

    periodic = torch.tensor([1, 2, 3, 4] * 500, dtype=torch.long)
    predictable = make_source(vocab_size=V, min_count=2)
    predictable.fit(periodic)

    noise = torch.randint(0, V, (2000,))
    unpredictable = make_source(vocab_size=V, min_count=2)
    unpredictable.fit(noise)

    probe = periodic[:64].unsqueeze(0)
    c_pred = predictable.local_statistics(probe)["certainty"].mean()
    c_rand = unpredictable.local_statistics(
        noise[:64].unsqueeze(0)
    )["certainty"].mean()

    assert c_pred > 0.8, f"deterministic corpus gave low certainty {c_pred:.3f}"
    assert c_rand < 0.3, f"random corpus gave high certainty {c_rand:.3f}"


def test_source_is_causal():
    V = 8
    torch.manual_seed(0)
    src = make_source(vocab_size=V)
    src.fit(torch.randint(0, V, (2000,)))

    ids = torch.randint(0, V, (2, 16))
    cut = 9
    perturbed = ids.clone()
    perturbed[:, cut:] = (perturbed[:, cut:] + 1) % V

    a = src(ids)
    b = src(perturbed)
    assert torch.allclose(a.certainty[:, :cut], b.certainty[:, :cut], atol=1e-6)
    assert torch.allclose(a.features[:, :cut], b.features[:, :cut], atol=1e-6)


def test_backoff_selects_the_longest_attested_order():
    V = 8
    src = make_source(vocab_size=V, max_context=2, min_count=3)
    # (1,2) -> 3 occurs many times, so order 2 is attested for that context.
    src.fit(torch.tensor([1, 2, 3] * 100, dtype=torch.long))

    stats = src.local_statistics(torch.tensor([[1, 2, 3, 1, 2, 3]]))
    # Position 1 sees context (1,2): well attested, so the longer order wins.
    assert stats["order"][0, 1].item() == pytest.approx(1.0)
    # Position 0's 2-window is (pad, 1), which the corpus never contains, so it
    # must back off to order 1.
    assert stats["order"][0, 0].item() == pytest.approx(0.5)

    # A context the corpus never contains must fall back everywhere.
    rare = make_source(vocab_size=V, max_context=2, min_count=50)
    rare.fit(torch.tensor([1, 2, 3] * 100, dtype=torch.long))
    stats_rare = rare.local_statistics(torch.tensor([[7, 7, 7, 7]]))
    assert torch.allclose(
        stats_rare["order"], torch.full_like(stats_rare["order"], 0.5),
    )


def test_statistics_survive_state_dict_round_trip():
    V = 8
    torch.manual_seed(0)
    src = make_source(vocab_size=V)
    src.fit(torch.randint(0, V, (1000,)))

    ids = torch.randint(0, V, (2, 12))
    before = src(ids).certainty

    restored = make_source(vocab_size=V)
    restored.load_state_dict(src.state_dict())
    assert bool(restored.fitted)
    assert torch.allclose(restored(ids).certainty, before, atol=1e-6)


def test_statistics_carry_no_gradient():
    """The certainty scalar must be immune to the budget loss's pull on c."""
    V = 8
    src = make_source(vocab_size=V)
    src.fit(torch.randint(0, V, (500,)))
    out = src(torch.randint(0, V, (2, 8)))

    assert not out.certainty.requires_grad
    for name in ("n_table", "k_table", "a_table", "win_count"):
        assert not getattr(src, name).requires_grad


def test_all_statistics_stay_in_range():
    V = 12
    torch.manual_seed(0)
    src = make_source(vocab_size=V, max_context=3)
    src.fit(torch.randint(0, V, (3000,)))
    stats = src.local_statistics(torch.randint(0, V, (3, 20)))

    for key in ("entropy", "certainty", "confidence", "surprisal", "order"):
        v = stats[key]
        assert torch.isfinite(v).all(), f"{key} has non-finite values"
        assert v.min() >= 0.0 and v.max() <= 1.0, f"{key} out of [0, 1]"


def test_fit_rejects_bad_input():
    src = make_source()
    with pytest.raises(ValueError, match="1-D"):
        src.fit(torch.zeros(2, 4, dtype=torch.long))
    with pytest.raises(ValueError, match="at least 2 tokens"):
        src.fit(torch.zeros(1, dtype=torch.long))


def test_config_rejects_non_positive_smoothing():
    with pytest.raises(ValueError, match="stats_smoothing"):
        DenseLongitudinalConfig(
            certainty_source="ngram_stats", vocab_size=8,
            num_layers=1, d_model=16, num_heads=2, d_u=4, d_ff=32,
            stats_smoothing=0.0,
        )


def test_end_to_end_model_with_fitted_statistics():
    V = 16
    torch.manual_seed(0)
    cfg = DenseLongitudinalConfig(
        certainty_source="ngram_stats",
        num_layers=2, d_model=32, num_heads=4, d_u=8, d_ff=64,
        vocab_size=V, max_seq_len=32, dropout=0.0,
        s_min=4.0, s_max_init=16.0,
        stats_max_context=2, stats_num_buckets=4096, stats_min_count=2,
        use_depth_gate=True, use_span_ctrl=True, use_align_bias=True,
        use_embedding_reinjection=True, use_pid_controller=True,
        content_align=True,
    )
    model = DenseLongitudinalTransformer(cfg)
    model.fit_certainty_source(torch.randint(0, V, (2000,)))

    ids = torch.randint(0, V, (2, 12))
    out = model(ids, targets=ids)
    assert out.logits.shape == (2, 12, V)
    assert torch.isfinite(out.loss)

    out.loss.backward()
    # The statistics are frozen, but the projection of them into the controller
    # feature space still learns — via AlignBias's content-alignment term.
    assert model.source.feature_proj.weight.grad is not None
    assert model.source.feature_proj.weight.grad.abs().sum() > 0


def test_source_is_entirely_frozen_without_content_alignment():
    """With ``content_align=False`` nothing consumes ``features``.

    That makes ``ngram_stats`` a fully non-learnable control signal, which is
    the point: what certainty means is fixed by the corpus statistics rather
    than by the training objective.
    """
    V = 16
    cfg = DenseLongitudinalConfig(
        certainty_source="ngram_stats",
        num_layers=2, d_model=32, num_heads=4, d_u=8, d_ff=64,
        vocab_size=V, max_seq_len=32, dropout=0.0,
        stats_max_context=2, stats_num_buckets=4096, stats_min_count=2,
        use_span_ctrl=True, use_depth_gate=True, content_align=False,
    )
    model = DenseLongitudinalTransformer(cfg)
    model.fit_certainty_source(torch.randint(0, V, (2000,)))
    ids = torch.randint(0, V, (2, 10))
    model(ids, targets=ids).loss.backward()

    assert model.source.feature_proj.weight.grad is None
    # The token embedding is shared with the LM head, so it still trains.
    assert model.source.token_embedding.weight.grad is not None

    model.eval()
    cut = 7
    perturbed = ids.clone()
    perturbed[:, cut:] = (perturbed[:, cut:] + 1) % V
    with torch.no_grad():
        assert torch.allclose(
            model(ids).logits[:, :cut], model(perturbed).logits[:, :cut], atol=1e-5,
        )


def test_model_rejects_fitting_a_source_without_statistics():
    cfg = DenseLongitudinalConfig(
        certainty_source="local_conv", vocab_size=8,
        num_layers=1, d_model=16, num_heads=2, d_u=4, d_ff=32,
    )
    model = DenseLongitudinalTransformer(cfg)
    with pytest.raises(TypeError, match="no statistics to fit"):
        model.fit_certainty_source(torch.zeros(10, dtype=torch.long))
