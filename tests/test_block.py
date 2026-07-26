"""Unit tests for TransformerBlock and BlockOutput."""

from __future__ import annotations

import torch

from src.toy_transformer.block import BlockOutput, TransformerBlock
from src.toy_transformer.config import TransformerConfig


def _small_config(**overrides) -> TransformerConfig:
    """Return a small config suitable for fast CPU tests."""
    defaults = dict(
        num_layers=2,
        d_model=64,
        num_heads=4,
        vocab_size=128,
        max_seq_len=32,
        dropout=0.0,
        n_gram_order=2,
        num_buckets=100,
        num_sub_tables=2,
        sub_table_dim=32,
    )
    defaults.update(overrides)
    return TransformerConfig(**defaults)


class TestBlockOutput:
    """Tests for the BlockOutput dataclass."""

    def test_fields_accessible(self) -> None:
        h = torch.randn(1, 4, 64)
        a = torch.randn(1, 4, 64)
        out = BlockOutput(hidden_states=h, attn_out=a)
        assert out.hidden_states is h
        assert out.attn_out is a

    def test_not_frozen(self) -> None:
        """BlockOutput is a plain (non-frozen) dataclass."""
        out = BlockOutput(hidden_states=torch.zeros(1), attn_out=torch.zeros(1))
        out.hidden_states = torch.ones(1)
        assert out.hidden_states.item() == 1.0


class TestTransformerBlock:
    """Tests for TransformerBlock."""

    def test_output_type(self) -> None:
        cfg = _small_config()
        block = TransformerBlock(cfg)
        block.eval()
        x = torch.randn(2, 8, cfg.d_model)
        out = block(x)
        assert isinstance(out, BlockOutput)

    def test_output_shapes(self) -> None:
        cfg = _small_config()
        block = TransformerBlock(cfg)
        block.eval()
        B, T = 2, 8
        x = torch.randn(B, T, cfg.d_model)
        out = block(x)
        assert out.hidden_states.shape == (B, T, cfg.d_model)
        assert out.attn_out.shape == (B, T, cfg.d_model)

    def test_residual_connection(self) -> None:
        """hidden_states should differ from input (non-trivial transform)."""
        cfg = _small_config()
        block = TransformerBlock(cfg)
        block.eval()
        x = torch.randn(1, 4, cfg.d_model)
        out = block(x)
        # The block applies attention + FFN, so output should differ from input
        assert not torch.allclose(out.hidden_states, x, atol=1e-5)

    def test_attn_out_before_residual(self) -> None:
        """attn_out should be the raw attention output (before residual add)."""
        cfg = _small_config()
        block = TransformerBlock(cfg)
        block.eval()
        x = torch.randn(1, 4, cfg.d_model)
        out = block(x)
        # attn_out + x should give the intermediate h before FFN
        # We can verify attn_out is not the same as hidden_states
        assert not torch.allclose(out.attn_out, out.hidden_states, atol=1e-5)

    def test_forwards_attn_mask(self) -> None:
        """Passing a non-uniform attn_mask should change the output."""
        cfg = _small_config()
        block = TransformerBlock(cfg)
        block.eval()
        B, T = 1, 8
        x = torch.randn(B, T, cfg.d_model)

        out_none = block(x)
        # Block out specific positions with a non-uniform mask so softmax distribution changes
        mask = torch.zeros(B, cfg.num_heads, T, T)
        mask[:, :, :, 1:] = -1e9  # only allow attending to position 0
        out_mask = block(x, attn_mask=mask)
        assert not torch.allclose(out_none.hidden_states, out_mask.hidden_states, atol=1e-3)

    def test_forwards_attn_bias(self) -> None:
        """Passing a non-uniform attn_bias should change the output."""
        cfg = _small_config()
        block = TransformerBlock(cfg)
        block.eval()
        B, T = 1, 8
        x = torch.randn(B, T, cfg.d_model)

        out_none = block(x)
        # Non-uniform bias that shifts attention distribution
        bias = torch.zeros(B, cfg.num_heads, T, T)
        bias[:, :, :, 0] = 10.0  # strongly bias toward position 0
        out_bias = block(x, attn_bias=bias)
        assert not torch.allclose(out_none.hidden_states, out_bias.hidden_states, atol=1e-3)

    def test_gqa_config(self) -> None:
        """Block works with GQA (num_kv_heads < num_heads)."""
        cfg = _small_config(num_heads=4, num_kv_heads=2)
        block = TransformerBlock(cfg)
        block.eval()
        x = torch.randn(1, 4, cfg.d_model)
        out = block(x)
        assert out.hidden_states.shape == (1, 4, cfg.d_model)
        assert out.attn_out.shape == (1, 4, cfg.d_model)

    def test_seq_len_one(self) -> None:
        """Block handles sequence length 1 without errors."""
        cfg = _small_config()
        block = TransformerBlock(cfg)
        block.eval()
        x = torch.randn(1, 1, cfg.d_model)
        out = block(x)
        assert out.hidden_states.shape == (1, 1, cfg.d_model)

    def test_submodules_registered(self) -> None:
        """All submodules should be registered and visible to parameters()."""
        cfg = _small_config()
        block = TransformerBlock(cfg)
        named = dict(block.named_modules())
        assert "attn_norm" in named
        assert "ffn_norm" in named
        assert "attn" in named
        assert "ffn" in named
        # Should have learnable parameters
        params = list(block.parameters())
        assert len(params) > 0
