"""Property-based tests for NgramEmbeddingLayer.

# Feature: ngram-embedding, Property 3: Causal masking — future tokens do not affect current embeddings
# Validates: Requirements 2.1, 2.2
"""

import torch
from hypothesis import given, settings
import hypothesis.strategies as st

from src.ngram_embedding import NgramEmbeddingLayer

# ---------------------------------------------------------------------------
# Constants — small values for speed
# ---------------------------------------------------------------------------
VOCAB_SIZE = 500
D_MODEL = 32
NUM_BUCKETS = 1000
NUM_SUB_TABLES = 2
SUB_TABLE_DIM = 8


def _make_layer(n_gram_order: int = 3) -> NgramEmbeddingLayer:
    """Create a small NgramEmbeddingLayer in eval mode with fixed seed."""
    torch.manual_seed(42)
    layer = NgramEmbeddingLayer(
        vocab_size=VOCAB_SIZE,
        d_model=D_MODEL,
        n_gram_order=n_gram_order,
        num_buckets=NUM_BUCKETS,
        num_sub_tables=NUM_SUB_TABLES,
        sub_table_dim=SUB_TABLE_DIM,
    )
    layer.eval()
    return layer


# ---------------------------------------------------------------------------
# Property 3: Causal masking — future tokens do not affect current embeddings
# ---------------------------------------------------------------------------

class TestCausalMaskingProperty:
    """**Validates: Requirements 2.1, 2.2**"""

    @given(data=st.data())
    @settings(max_examples=200)
    def test_future_tokens_do_not_affect_current_position(self, data):
        """Modifying tokens at positions j > i does not change combined or
        ngram_contribution at position i, for any sequence and position."""
        seq_len = data.draw(st.integers(min_value=2, max_value=64), label="seq_len")
        pos_i = data.draw(st.integers(min_value=0, max_value=seq_len - 2), label="pos_i")

        token_ids = data.draw(
            st.lists(
                st.integers(min_value=1, max_value=VOCAB_SIZE - 1),
                min_size=seq_len,
                max_size=seq_len,
            ),
            label="token_ids",
        )

        layer = _make_layer()
        original = torch.tensor([token_ids], dtype=torch.long)

        # Build modified version: change all positions j > i
        modified = original.clone()
        for j in range(pos_i + 1, seq_len):
            new_val = data.draw(
                st.integers(min_value=1, max_value=VOCAB_SIZE - 1),
                label=f"new_token_{j}",
            )
            # Ensure at least one position actually differs
            modified[0, j] = new_val

        with torch.no_grad():
            out_orig = layer(original)
            out_mod = layer(modified)

        assert torch.equal(
            out_orig.combined[0, pos_i],
            out_mod.combined[0, pos_i],
        ), (
            f"combined at position {pos_i} changed when future tokens were modified "
            f"(seq_len={seq_len})"
        )
        assert torch.equal(
            out_orig.ngram_contribution[0, pos_i],
            out_mod.ngram_contribution[0, pos_i],
        ), (
            f"ngram_contribution at position {pos_i} changed when future tokens "
            f"were modified (seq_len={seq_len})"
        )

    @given(data=st.data())
    @settings(max_examples=200)
    def test_causal_masking_boundary_positions(self, data):
        """Causal masking holds at boundary positions where i < n-1
        (zero-padded prefix region)."""
        n_gram_order = data.draw(st.integers(min_value=2, max_value=4), label="n_gram_order")
        # seq_len must be > 1 so we have a future position to modify
        seq_len = data.draw(
            st.integers(min_value=2, max_value=32), label="seq_len"
        )
        # Pick a boundary position: i < n_gram_order - 1, clamped to valid range
        max_boundary = min(n_gram_order - 2, seq_len - 2)
        if max_boundary < 0:
            max_boundary = 0
        pos_i = data.draw(
            st.integers(min_value=0, max_value=min(max_boundary, seq_len - 2)),
            label="pos_i",
        )

        token_ids = data.draw(
            st.lists(
                st.integers(min_value=1, max_value=VOCAB_SIZE - 1),
                min_size=seq_len,
                max_size=seq_len,
            ),
            label="token_ids",
        )

        layer = _make_layer(n_gram_order=n_gram_order)
        original = torch.tensor([token_ids], dtype=torch.long)

        modified = original.clone()
        for j in range(pos_i + 1, seq_len):
            modified[0, j] = data.draw(
                st.integers(min_value=1, max_value=VOCAB_SIZE - 1),
                label=f"new_token_{j}",
            )

        with torch.no_grad():
            out_orig = layer(original)
            out_mod = layer(modified)

        assert torch.equal(
            out_orig.combined[0, pos_i],
            out_mod.combined[0, pos_i],
        ), f"combined changed at boundary position {pos_i} (n={n_gram_order})"
        assert torch.equal(
            out_orig.ngram_contribution[0, pos_i],
            out_mod.ngram_contribution[0, pos_i],
        ), f"ngram_contribution changed at boundary position {pos_i} (n={n_gram_order})"

    @given(
        token_val=st.integers(min_value=1, max_value=VOCAB_SIZE - 1),
    )
    @settings(max_examples=200)
    def test_causal_masking_length_one_sequence(self, token_val):
        """For a sequence of length 1, there are no future tokens to modify,
        so the output must be deterministic and well-formed."""
        layer = _make_layer()
        token_ids = torch.tensor([[token_val]], dtype=torch.long)

        with torch.no_grad():
            out = layer(token_ids)

        # Output shapes are correct
        assert out.combined.shape == (1, 1, D_MODEL)
        assert out.ngram_contribution.shape == (1, 1, D_MODEL)

        # Running again produces identical results (determinism, no future leakage)
        with torch.no_grad():
            out2 = layer(token_ids)

        assert torch.equal(out.combined, out2.combined)
        assert torch.equal(out.ngram_contribution, out2.ngram_contribution)


# ---------------------------------------------------------------------------
# Property 2: Output shape consistency
# Feature: ngram-embedding, Property 2: Output shape consistency
# Validates: Requirements 1.3, 2.3, 3.3, 4.2, 5.2
# ---------------------------------------------------------------------------

from src.ngram_embedding.over_encoding import OverEncoding


class TestOutputShapeConsistency:
    """**Validates: Requirements 1.3, 2.3, 3.3, 4.2, 5.2**"""

    @given(
        batch_size=st.integers(1, 8),
        seq_len=st.integers(1, 64),
        d_model=st.sampled_from([16, 32, 64]),
        n_gram_order=st.integers(2, 4),
        num_buckets=st.sampled_from([100, 500, 1000]),
        num_sub_tables=st.integers(1, 4),
        sub_table_dim=st.sampled_from([4, 8, 16]),
    )
    @settings(max_examples=200)
    def test_forward_output_shapes(
        self,
        batch_size,
        seq_len,
        d_model,
        n_gram_order,
        num_buckets,
        num_sub_tables,
        sub_table_dim,
    ):
        """Forward pass produces combined and ngram_contribution with correct shapes."""
        vocab_size = 500
        torch.manual_seed(0)
        layer = NgramEmbeddingLayer(
            vocab_size=vocab_size,
            d_model=d_model,
            n_gram_order=n_gram_order,
            num_buckets=num_buckets,
            num_sub_tables=num_sub_tables,
            sub_table_dim=sub_table_dim,
        )
        layer.eval()

        token_ids = torch.randint(0, vocab_size, (batch_size, seq_len))

        with torch.no_grad():
            out = layer(token_ids)

        assert out.combined.shape == (batch_size, seq_len, d_model), (
            f"Expected combined shape {(batch_size, seq_len, d_model)}, "
            f"got {out.combined.shape}"
        )
        assert out.ngram_contribution.shape == (batch_size, seq_len, d_model), (
            f"Expected ngram_contribution shape {(batch_size, seq_len, d_model)}, "
            f"got {out.ngram_contribution.shape}"
        )

    @given(
        batch_size=st.integers(1, 8),
        seq_len=st.integers(1, 64),
        d_model=st.sampled_from([16, 32, 64]),
        n_gram_order=st.integers(2, 4),
        num_buckets=st.sampled_from([100, 500, 1000]),
        num_sub_tables=st.integers(1, 4),
        sub_table_dim=st.sampled_from([4, 8, 16]),
    )
    @settings(max_examples=200)
    def test_ngram_indices_shape(
        self,
        batch_size,
        seq_len,
        d_model,
        n_gram_order,
        num_buckets,
        num_sub_tables,
        sub_table_dim,
    ):
        """Intermediate hash indices have shape (batch, seq_len) for each order."""
        vocab_size = 500
        torch.manual_seed(0)
        layer = NgramEmbeddingLayer(
            vocab_size=vocab_size,
            d_model=d_model,
            n_gram_order=n_gram_order,
            num_buckets=num_buckets,
            num_sub_tables=num_sub_tables,
            sub_table_dim=sub_table_dim,
        )
        layer.eval()

        token_ids = torch.randint(0, vocab_size, (batch_size, seq_len))

        for n in range(2, n_gram_order + 1):
            indices = layer._compute_ngram_indices(token_ids, n)
            assert indices.shape == (batch_size, seq_len), (
                f"Expected indices shape {(batch_size, seq_len)} for order {n}, "
                f"got {indices.shape}"
            )

    @given(
        batch_size=st.integers(1, 8),
        seq_len=st.integers(1, 64),
        d_model=st.sampled_from([16, 32, 64]),
        num_buckets=st.sampled_from([100, 500, 1000]),
        num_sub_tables=st.integers(1, 4),
        sub_table_dim=st.sampled_from([4, 8, 16]),
    )
    @settings(max_examples=200)
    def test_over_encoding_output_shape(
        self,
        batch_size,
        seq_len,
        d_model,
        num_buckets,
        num_sub_tables,
        sub_table_dim,
    ):
        """OverEncoding output has shape (batch, seq_len, d_model)."""
        torch.manual_seed(0)
        oe = OverEncoding(
            num_buckets=num_buckets,
            num_sub_tables=num_sub_tables,
            sub_table_dim=sub_table_dim,
            d_model=d_model,
        )
        oe.eval()

        bucket_indices = torch.randint(0, num_buckets, (batch_size, seq_len))

        with torch.no_grad():
            result = oe(bucket_indices)

        assert result.shape == (batch_size, seq_len, d_model), (
            f"Expected OverEncoding output shape {(batch_size, seq_len, d_model)}, "
            f"got {result.shape}"
        )


# ---------------------------------------------------------------------------
# Property 5: Combined embedding follows the averaging formula
# Feature: ngram-embedding, Property 5: Combined embedding follows the averaging formula
# Validates: Requirements 5.1
# ---------------------------------------------------------------------------


class TestCombinedEmbeddingFormula:
    """**Validates: Requirements 5.1**"""

    @given(
        batch_size=st.integers(1, 4),
        seq_len=st.integers(1, 64),
    )
    @settings(max_examples=200)
    def test_combined_equals_average_of_token_emb_and_ngram_contribution(
        self, batch_size, seq_len
    ):
        """For random inputs, combined == (token_emb + ngram_contribution) / 2
        within floating-point tolerance."""
        layer = _make_layer()
        token_ids = torch.randint(0, VOCAB_SIZE, (batch_size, seq_len))

        with torch.no_grad():
            out = layer(token_ids)
            token_emb = layer.token_embedding(token_ids)

        expected = (token_emb + out.ngram_contribution) / 2
        torch.testing.assert_close(
            out.combined,
            expected,
            msg=lambda m: (
                f"combined != (token_emb + ngram_contribution) / 2 "
                f"for batch_size={batch_size}, seq_len={seq_len}: {m}"
            ),
        )


# ---------------------------------------------------------------------------
# Property 4: N-gram contribution equals sum of per-order Over-Encoding outputs
# Feature: ngram-embedding, Property 4: N-gram contribution equals sum of per-order Over-Encoding outputs
# Validates: Requirements 4.1
# ---------------------------------------------------------------------------


class TestAggregationCorrectness:
    """**Validates: Requirements 4.1**"""

    @given(
        batch_size=st.integers(1, 4),
        seq_len=st.integers(1, 64),
    )
    @settings(max_examples=200)
    def test_ngram_contribution_equals_sum_of_per_order_outputs(
        self, batch_size, seq_len
    ):
        """For random inputs, ngram_contribution equals the sum of individually
        computing each n-gram order's hash indices and passing them through the
        corresponding OverEncoding module."""
        layer = _make_layer()
        token_ids = torch.randint(0, VOCAB_SIZE, (batch_size, seq_len))

        with torch.no_grad():
            out = layer(token_ids)

            expected = torch.zeros(batch_size, seq_len, D_MODEL)
            for n in range(2, layer.n_gram_order + 1):
                indices = layer._compute_ngram_indices(token_ids, n)
                expected += layer.over_encodings[str(n)](indices)

        torch.testing.assert_close(
            out.ngram_contribution,
            expected,
            msg=lambda m: (
                f"ngram_contribution != sum of per-order Over-Encoding outputs "
                f"for batch_size={batch_size}, seq_len={seq_len}: {m}"
            ),
        )


# ---------------------------------------------------------------------------
# Property 6: All parameters receive gradients
# Feature: ngram-embedding, Property 6: All parameters receive gradients
# Validates: Requirements 6.3
# ---------------------------------------------------------------------------


class TestGradientFlow:
    """**Validates: Requirements 6.3**"""

    @given(data=st.data())
    @settings(max_examples=200, deadline=None)
    def test_all_parameters_receive_gradients(self, data):
        """For random inputs with seq_len >= n_gram_order, computing the sum of
        the combined output and calling backward produces non-None gradients on
        every parameter returned by module.parameters()."""
        n_gram_order = data.draw(st.integers(2, 4), label="n_gram_order")
        seq_len = data.draw(
            st.integers(min_value=n_gram_order, max_value=64), label="seq_len"
        )
        batch_size = data.draw(st.integers(1, 4), label="batch_size")

        torch.manual_seed(42)
        layer = NgramEmbeddingLayer(
            vocab_size=VOCAB_SIZE,
            d_model=D_MODEL,
            n_gram_order=n_gram_order,
            num_buckets=NUM_BUCKETS,
            num_sub_tables=NUM_SUB_TABLES,
            sub_table_dim=SUB_TABLE_DIM,
        )
        layer.train()

        # Zero all gradients
        layer.zero_grad()

        token_ids = torch.randint(0, VOCAB_SIZE, (batch_size, seq_len))

        out = layer(token_ids)
        loss = out.combined.sum()
        loss.backward()

        for name, param in layer.named_parameters():
            assert param.grad is not None, (
                f"Parameter '{name}' has None gradient after backward pass "
                f"(n_gram_order={n_gram_order}, seq_len={seq_len}, "
                f"batch_size={batch_size})"
            )
