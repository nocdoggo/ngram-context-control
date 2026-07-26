"""Unit tests for ToyTransformer and TransformerOutput."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from src.toy_transformer.config import TransformerConfig
from src.toy_transformer.model import ToyTransformer, TransformerOutput


def _small_config(**overrides) -> TransformerConfig:
    """Return a small config suitable for fast CPU tests."""
    defaults = dict(
        num_layers=2,
        d_model=64,
        num_heads=2,
        vocab_size=128,
        max_seq_len=32,
        dropout=0.0,
        n_gram_order=2,
        num_buckets=500,
        num_sub_tables=2,
        sub_table_dim=32,
    )
    defaults.update(overrides)
    return TransformerConfig(**defaults)


class TestTransformerOutput:
    """Tests for the TransformerOutput dataclass."""

    def test_fields_present(self):
        out = TransformerOutput(
            logits=torch.zeros(1, 4, 128),
            loss=None,
            attn_outs=[],
            ngram_contribution=torch.zeros(1, 4, 64),
        )
        assert out.logits is not None
        assert out.loss is None
        assert out.attn_outs == []
        assert out.ngram_contribution is not None

    def test_mutable(self):
        """TransformerOutput is a plain (non-frozen) dataclass."""
        out = TransformerOutput(
            logits=torch.zeros(1),
            loss=None,
            attn_outs=[],
            ngram_contribution=torch.zeros(1),
        )
        out.loss = torch.tensor(1.0)
        assert out.loss.item() == 1.0


class TestToyTransformerConstruction:
    """Tests for ToyTransformer __init__."""

    def test_weight_tying(self):
        cfg = _small_config()
        model = ToyTransformer(cfg)
        assert model.lm_head.weight.data_ptr() == model.embedding.token_embedding.weight.data_ptr()

    def test_correct_number_of_blocks(self):
        cfg = _small_config(num_layers=3)
        model = ToyTransformer(cfg)
        assert len(model.blocks) == 3

    def test_config_stored(self):
        cfg = _small_config()
        model = ToyTransformer(cfg)
        assert model.config is cfg

    def test_all_params_registered(self):
        cfg = _small_config()
        model = ToyTransformer(cfg)
        param_names = [n for n, _ in model.named_parameters()]
        assert len(param_names) > 0
        # Key submodules should appear
        assert any("embedding" in n for n in param_names)
        assert any("blocks" in n for n in param_names)
        assert any("final_norm" in n for n in param_names)


class TestToyTransformerForward:
    """Tests for ToyTransformer forward pass."""

    def test_output_type_and_shapes(self):
        cfg = _small_config()
        model = ToyTransformer(cfg)
        model.eval()
        B, T = 2, 8
        token_ids = torch.randint(0, cfg.vocab_size, (B, T))
        out = model(token_ids)

        assert isinstance(out, TransformerOutput)
        assert out.logits.shape == (B, T, cfg.vocab_size)
        assert out.loss is None
        assert len(out.attn_outs) == cfg.num_layers
        for attn_out in out.attn_outs:
            assert attn_out.shape == (B, T, cfg.d_model)
        assert out.ngram_contribution.shape == (B, T, cfg.d_model)

    def test_with_targets_produces_loss(self):
        cfg = _small_config()
        model = ToyTransformer(cfg)
        model.eval()
        B, T = 2, 8
        token_ids = torch.randint(0, cfg.vocab_size, (B, T))
        targets = torch.randint(0, cfg.vocab_size, (B, T))
        out = model(token_ids, targets=targets)

        assert out.loss is not None
        assert out.loss.ndim == 0  # scalar
        assert out.loss.item() > 0  # cross-entropy on random data should be positive

    def test_loss_matches_manual_computation(self):
        cfg = _small_config()
        model = ToyTransformer(cfg)
        model.eval()
        B, T = 2, 8
        token_ids = torch.randint(0, cfg.vocab_size, (B, T))
        targets = torch.randint(0, cfg.vocab_size, (B, T))

        out = model(token_ids, targets=targets)
        V = cfg.vocab_size
        expected_loss = F.cross_entropy(
            out.logits[:, :-1].reshape(-1, V),
            targets[:, 1:].reshape(-1),
        )
        torch.testing.assert_close(out.loss, expected_loss)

    def test_seq_len_1(self):
        """Sequence length 1 should produce valid output (Requirement 7.2)."""
        cfg = _small_config()
        model = ToyTransformer(cfg)
        model.eval()
        token_ids = torch.randint(0, cfg.vocab_size, (1, 1))
        out = model(token_ids)

        assert out.logits.shape == (1, 1, cfg.vocab_size)
        assert out.loss is None

    def test_seq_len_1_with_targets(self):
        """Loss with seq_len=1: shifted logits/targets have length 0, loss should still compute."""
        cfg = _small_config()
        model = ToyTransformer(cfg)
        model.eval()
        token_ids = torch.randint(0, cfg.vocab_size, (1, 1))
        targets = torch.randint(0, cfg.vocab_size, (1, 1))
        # With seq_len=1, logits[:, :-1] is empty → cross_entropy on empty tensors
        # PyTorch returns 0.0 for empty cross_entropy by default
        out = model(token_ids, targets=targets)
        assert out.loss is not None

    def test_gqa_configuration(self):
        """GQA with num_kv_heads < num_heads should work correctly."""
        cfg = _small_config(num_heads=4, num_kv_heads=2)
        model = ToyTransformer(cfg)
        model.eval()
        B, T = 2, 8
        token_ids = torch.randint(0, cfg.vocab_size, (B, T))
        out = model(token_ids)

        assert out.logits.shape == (B, T, cfg.vocab_size)
        assert len(out.attn_outs) == cfg.num_layers

    def test_forward_with_attn_mask(self):
        cfg = _small_config()
        model = ToyTransformer(cfg)
        model.eval()
        B, T = 1, 4
        token_ids = torch.randint(0, cfg.vocab_size, (B, T))
        attn_mask = torch.zeros(B, cfg.num_heads, T, T)
        out = model(token_ids, attn_mask=attn_mask)
        assert out.logits.shape == (B, T, cfg.vocab_size)

    def test_forward_with_attn_bias(self):
        cfg = _small_config()
        model = ToyTransformer(cfg)
        model.eval()
        B, T = 1, 4
        token_ids = torch.randint(0, cfg.vocab_size, (B, T))
        attn_bias = torch.zeros(B, cfg.num_heads, T, T)
        out = model(token_ids, attn_bias=attn_bias)
        assert out.logits.shape == (B, T, cfg.vocab_size)

    def test_gradient_flow(self):
        """All parameters should receive gradients (Requirement 7.3)."""
        cfg = _small_config(dropout=0.0)
        model = ToyTransformer(cfg)
        model.train()
        B, T = 2, 6
        token_ids = torch.randint(0, cfg.vocab_size, (B, T))
        targets = torch.randint(0, cfg.vocab_size, (B, T))

        out = model(token_ids, targets=targets)
        out.loss.backward()

        for name, param in model.named_parameters():
            assert param.grad is not None, f"No gradient for {name}"


# ---------------------------------------------------------------------------
# Property-Based Tests (hypothesis)
# ---------------------------------------------------------------------------

from hypothesis import given, settings, strategies as st


# Strategy: generate small valid TransformerConfig kwargs
@st.composite
def _config_kwargs(draw):
    """Draw random but valid TransformerConfig keyword arguments (small configs)."""
    d_model = draw(st.sampled_from([64, 128]))
    num_heads = draw(st.sampled_from([2, 4]))
    # num_kv_heads must divide num_heads
    num_kv_heads = draw(st.sampled_from([h for h in [1, 2, 4] if num_heads % h == 0]))
    return dict(
        num_layers=1,
        d_model=d_model,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        vocab_size=128,
        max_seq_len=32,
        dropout=0.0,
        n_gram_order=2,
        num_buckets=500,
        num_sub_tables=2,
        sub_table_dim=32,
    )


# Feature: toy-transformer, Property 7: Weight tying between embedding and output head
# Validates: Requirements 6.4
class TestPropertyWeightTying:
    """Property 7 — lm_head.weight is the same tensor as embedding.token_embedding.weight."""

    @given(kwargs=_config_kwargs())
    @settings(max_examples=200, deadline=None)
    def test_weight_tying_data_ptr(self, kwargs):
        """**Validates: Requirements 6.4**"""
        cfg = TransformerConfig(**kwargs)
        model = ToyTransformer(cfg)
        assert (
            model.lm_head.weight.data_ptr()
            == model.embedding.token_embedding.weight.data_ptr()
        ), "lm_head.weight must be the exact same tensor as embedding.token_embedding.weight"


# Feature: toy-transformer, Property 8: Autoregressive loss correctness
# Validates: Requirements 6.5
class TestPropertyAutoRegressiveLoss:
    """Property 8 — model loss matches manual cross-entropy on shifted logits/targets."""

    @given(
        kwargs=_config_kwargs(),
        batch_size=st.integers(min_value=1, max_value=2),
        seq_len=st.integers(min_value=2, max_value=8),
    )
    @settings(max_examples=200, deadline=None)
    def test_loss_matches_manual_cross_entropy(self, kwargs, batch_size, seq_len):
        """**Validates: Requirements 6.5**"""
        cfg = TransformerConfig(**kwargs)
        model = ToyTransformer(cfg)
        model.eval()

        token_ids = torch.randint(0, cfg.vocab_size, (batch_size, seq_len))
        targets = torch.randint(0, cfg.vocab_size, (batch_size, seq_len))

        out = model(token_ids, targets=targets)

        V = cfg.vocab_size
        expected_loss = F.cross_entropy(
            out.logits[:, :-1].reshape(-1, V),
            targets[:, 1:].reshape(-1),
        )
        torch.testing.assert_close(out.loss, expected_loss)


# Feature: toy-transformer, Property 9: All parameters receive gradients
# Validates: Requirements 7.3
class TestPropertyGradientFlow:
    """Property 9 — all parameters receive non-None gradients after backward."""

    @given(
        kwargs=_config_kwargs(),
        batch_size=st.integers(min_value=1, max_value=2),
        seq_len=st.integers(min_value=2, max_value=8),
    )
    @settings(max_examples=200, deadline=None)
    def test_all_params_have_gradients(self, kwargs, batch_size, seq_len):
        """**Validates: Requirements 7.3**"""
        cfg = TransformerConfig(**kwargs)
        model = ToyTransformer(cfg)
        model.train()

        token_ids = torch.randint(0, cfg.vocab_size, (batch_size, seq_len))
        targets = torch.randint(0, cfg.vocab_size, (batch_size, seq_len))

        out = model(token_ids, targets=targets)
        out.loss.backward()

        for name, param in model.named_parameters():
            assert param.grad is not None, f"No gradient for parameter: {name}"


# ---------------------------------------------------------------------------
# Edge case / integration tests (Task 9.2)
# Validates: Requirements 6.6, 7.1, 7.2
# ---------------------------------------------------------------------------


class TestEdgeCasesIntegration:
    """Additional edge-case and integration tests."""

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_cuda_device_placement(self):
        """All outputs should reside on the same CUDA device as the input."""
        cfg = _small_config()
        model = ToyTransformer(cfg).cuda()
        model.eval()
        B, T = 1, 4
        token_ids = torch.randint(0, cfg.vocab_size, (B, T)).cuda()
        targets = torch.randint(0, cfg.vocab_size, (B, T)).cuda()

        out = model(token_ids, targets=targets)

        assert out.logits.is_cuda
        assert out.loss.is_cuda
        for a in out.attn_outs:
            assert a.is_cuda
        assert out.ngram_contribution.is_cuda
