"""Unit tests for the FeedForward module."""

from __future__ import annotations

import torch

from src.toy_transformer.config import TransformerConfig
from src.toy_transformer.feedforward import FeedForward


def _make_config(**overrides) -> TransformerConfig:
    defaults = dict(d_model=64, num_heads=4, vocab_size=128, max_seq_len=32, dropout=0.0)
    defaults.update(overrides)
    return TransformerConfig(**defaults)


class TestFeedForwardStructure:
    """Verify layer construction and parameter properties."""

    def test_no_bias_on_linear_layers(self) -> None:
        cfg = _make_config()
        ffn = FeedForward(cfg)
        assert ffn.w1.bias is None
        assert ffn.w2.bias is None

    def test_w1_dimensions(self) -> None:
        cfg = _make_config(d_model=64)
        ffn = FeedForward(cfg)
        assert ffn.w1.in_features == 64
        assert ffn.w1.out_features == 256  # 4 * d_model

    def test_w2_dimensions(self) -> None:
        cfg = _make_config(d_model=64)
        ffn = FeedForward(cfg)
        assert ffn.w2.in_features == 256
        assert ffn.w2.out_features == 64

    def test_custom_d_ff(self) -> None:
        cfg = _make_config(d_model=64, d_ff=128)
        ffn = FeedForward(cfg)
        assert ffn.w1.out_features == 128
        assert ffn.w2.in_features == 128


class TestFeedForwardForward:
    """Verify forward pass behaviour."""

    def test_output_shape_matches_input(self) -> None:
        cfg = _make_config(d_model=64, dropout=0.0)
        ffn = FeedForward(cfg)
        ffn.eval()
        x = torch.randn(2, 8, 64)
        out = ffn(x)
        assert out.shape == x.shape

    def test_output_shape_batch1_seq1(self) -> None:
        cfg = _make_config(d_model=64, dropout=0.0)
        ffn = FeedForward(cfg)
        ffn.eval()
        x = torch.randn(1, 1, 64)
        out = ffn(x)
        assert out.shape == (1, 1, 64)

    def test_deterministic_in_eval_mode(self) -> None:
        cfg = _make_config(d_model=64, dropout=0.1)
        ffn = FeedForward(cfg)
        ffn.eval()
        x = torch.randn(2, 4, 64)
        out1 = ffn(x)
        out2 = ffn(x)
        assert torch.equal(out1, out2)

    def test_gradients_flow(self) -> None:
        cfg = _make_config(d_model=64, dropout=0.0)
        ffn = FeedForward(cfg)
        x = torch.randn(1, 4, 64, requires_grad=True)
        out = ffn(x)
        out.sum().backward()
        assert x.grad is not None
        for p in ffn.parameters():
            assert p.grad is not None
