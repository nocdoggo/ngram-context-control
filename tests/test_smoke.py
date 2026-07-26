"""Final checkpoint smoke tests for the ngram-embedding module.

Comprehensive verification of the full module: imports, forward pass,
output shapes/types, averaging formula, gradient flow, causal masking,
and edge cases.
"""

import torch
import torch.nn as nn
import pytest

from src.ngram_embedding import (
    NgramEmbeddingLayer,
    NgramEmbeddingOutput,
    OverEncoding,
    PolynomialRollingHash,
)


# ---------------------------------------------------------------------------
# Import & construction
# ---------------------------------------------------------------------------

class TestImportsAndConstruction:
    def test_all_public_classes_importable(self):
        """All four public names are importable from the package."""
        assert PolynomialRollingHash is not None
        assert OverEncoding is not None
        assert NgramEmbeddingLayer is not None
        assert NgramEmbeddingOutput is not None

    def test_layer_is_nn_module(self, default_config):
        layer = NgramEmbeddingLayer(**default_config)
        assert isinstance(layer, nn.Module)

    def test_over_encoding_is_nn_module(self):
        oe = OverEncoding(num_buckets=100, num_sub_tables=4, sub_table_dim=16, d_model=64)
        assert isinstance(oe, nn.Module)

    def test_layer_parameters_registered(self, default_config):
        layer = NgramEmbeddingLayer(**default_config)
        param_names = {n for n, _ in layer.named_parameters()}
        # token embedding
        assert "token_embedding.weight" in param_names
        # at least one sub-table and projection per order
        assert any("over_encodings" in n for n in param_names)
        assert any("projection" in n for n in param_names)
        assert any("sub_tables" in n for n in param_names)


# ---------------------------------------------------------------------------
# Forward pass basics
# ---------------------------------------------------------------------------

class TestForwardPass:
    def test_output_type(self, default_config, random_token_ids):
        layer = NgramEmbeddingLayer(**default_config)
        ids = random_token_ids(batch_size=2, seq_len=10, vocab_size=default_config["vocab_size"])
        out = layer(ids)
        assert isinstance(out, NgramEmbeddingOutput)

    def test_output_shapes(self, default_config, random_token_ids):
        layer = NgramEmbeddingLayer(**default_config)
        batch, seq_len = 3, 12
        ids = random_token_ids(batch_size=batch, seq_len=seq_len, vocab_size=default_config["vocab_size"])
        out = layer(ids)
        assert out.combined.shape == (batch, seq_len, default_config["d_model"])
        assert out.ngram_contribution.shape == (batch, seq_len, default_config["d_model"])

    def test_output_dtype_float(self, default_config, random_token_ids):
        layer = NgramEmbeddingLayer(**default_config)
        ids = random_token_ids()
        out = layer(ids)
        assert out.combined.dtype == torch.float32
        assert out.ngram_contribution.dtype == torch.float32


# ---------------------------------------------------------------------------
# Averaging formula: combined == (token_emb + ngram_contribution) / 2
# ---------------------------------------------------------------------------

class TestAveragingFormula:
    def test_combined_equals_average(self, default_config, random_token_ids):
        layer = NgramEmbeddingLayer(**default_config)
        ids = random_token_ids(batch_size=2, seq_len=8, vocab_size=default_config["vocab_size"])
        out = layer(ids)

        token_emb = layer.token_embedding(ids)
        expected = (token_emb + out.ngram_contribution) / 2
        torch.testing.assert_close(out.combined, expected)


# ---------------------------------------------------------------------------
# Gradient flow
# ---------------------------------------------------------------------------

class TestGradientFlow:
    def test_all_params_receive_gradients(self, default_config):
        layer = NgramEmbeddingLayer(**default_config)
        # seq_len >= n_gram_order so all orders are exercised
        ids = torch.randint(0, default_config["vocab_size"], (2, default_config["n_gram_order"] + 2))
        out = layer(ids)
        loss = out.combined.sum()
        loss.backward()

        for name, param in layer.named_parameters():
            assert param.grad is not None, f"No gradient for {name}"


# ---------------------------------------------------------------------------
# Causal masking
# ---------------------------------------------------------------------------

class TestCausalMasking:
    def test_future_tokens_dont_affect_past(self, default_config):
        layer = NgramEmbeddingLayer(**default_config)
        layer.eval()

        ids = torch.randint(0, default_config["vocab_size"], (1, 8))
        out_original = layer(ids)

        # Modify the last 3 tokens (positions 5, 6, 7)
        ids_modified = ids.clone()
        ids_modified[0, 5:] = torch.randint(0, default_config["vocab_size"], (3,))

        out_modified = layer(ids_modified)

        # Positions 0-4 should be unchanged
        torch.testing.assert_close(
            out_original.combined[0, :5],
            out_modified.combined[0, :5],
        )
        torch.testing.assert_close(
            out_original.ngram_contribution[0, :5],
            out_modified.ngram_contribution[0, :5],
        )

    def test_causal_single_position_modification(self, default_config):
        """Modifying token at position j should not affect any position i < j."""
        layer = NgramEmbeddingLayer(**default_config)
        layer.eval()

        ids = torch.randint(0, default_config["vocab_size"], (1, 10))
        out_original = layer(ids)

        # Modify only position 6
        ids_modified = ids.clone()
        ids_modified[0, 6] = (ids[0, 6] + 1) % default_config["vocab_size"]

        out_modified = layer(ids_modified)

        # All positions 0-5 must be identical
        torch.testing.assert_close(
            out_original.combined[0, :6],
            out_modified.combined[0, :6],
        )


# ---------------------------------------------------------------------------
# Edge case: seq_len = 1
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_seq_len_one(self, default_config):
        layer = NgramEmbeddingLayer(**default_config)
        ids = torch.randint(0, default_config["vocab_size"], (1, 1))
        out = layer(ids)
        assert out.combined.shape == (1, 1, default_config["d_model"])
        assert out.ngram_contribution.shape == (1, 1, default_config["d_model"])
        # Should not crash or produce NaN
        assert not torch.isnan(out.combined).any()
        assert not torch.isnan(out.ngram_contribution).any()

    def test_bigram_only(self):
        """n_gram_order=2 means only bigrams, no trigrams."""
        layer = NgramEmbeddingLayer(
            vocab_size=500, d_model=32, n_gram_order=2,
            num_buckets=1000, num_sub_tables=2, sub_table_dim=16,
        )
        ids = torch.randint(0, 500, (2, 6))
        out = layer(ids)
        assert out.combined.shape == (2, 6, 32)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_cuda_device_placement(self, default_config):
        layer = NgramEmbeddingLayer(**default_config).cuda()
        ids = torch.randint(0, default_config["vocab_size"], (2, 8)).cuda()
        out = layer(ids)
        assert out.combined.device.type == "cuda"
        assert out.ngram_contribution.device.type == "cuda"


# ---------------------------------------------------------------------------
# PolynomialRollingHash standalone checks
# ---------------------------------------------------------------------------

class TestPolynomialRollingHash:
    def test_known_value(self):
        """hash([1, 2, 3]) with base=31, buckets=1000 should match manual calc."""
        hasher = PolynomialRollingHash(base=31, num_buckets=1000)
        ids = torch.tensor([[1, 2, 3]])
        result = hasher(ids)
        expected = (1 * 31**2 + 2 * 31 + 3) % 1000
        assert result.item() == expected

    def test_determinism(self):
        hasher = PolynomialRollingHash(base=31, num_buckets=10000)
        ids = torch.tensor([[5, 10, 15]])
        assert hasher(ids).item() == hasher(ids).item()

    def test_output_range(self):
        hasher = PolynomialRollingHash(base=31, num_buckets=100)
        ids = torch.randint(0, 1000, (4, 8, 5))
        result = hasher(ids)
        assert result.shape == (4, 8)
        assert (result >= 0).all()
        assert (result < 100).all()


# ---------------------------------------------------------------------------
# OverEncoding standalone checks
# ---------------------------------------------------------------------------

class TestOverEncoding:
    def test_output_shape(self):
        oe = OverEncoding(num_buckets=500, num_sub_tables=4, sub_table_dim=16, d_model=64)
        indices = torch.randint(0, 500, (2, 10))
        out = oe(indices)
        assert out.shape == (2, 10, 64)

    def test_projection_no_bias(self):
        oe = OverEncoding(num_buckets=500, num_sub_tables=4, sub_table_dim=16, d_model=64)
        assert oe.projection.bias is None

    def test_num_sub_tables(self):
        oe = OverEncoding(num_buckets=500, num_sub_tables=3, sub_table_dim=8, d_model=32)
        assert len(oe.sub_tables) == 3
