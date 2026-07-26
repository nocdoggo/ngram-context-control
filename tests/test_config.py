"""Property-based tests for TransformerConfig validation.

# Feature: toy-transformer, Property 1: Config validation rejects invalid configurations
# Validates: Requirements 1.4
"""

import pytest
from hypothesis import given, settings, assume
import hypothesis.strategies as st

from src.toy_transformer.config import TransformerConfig


# ---------------------------------------------------------------------------
# Hypothesis strategies
# ---------------------------------------------------------------------------

# Keep ranges small for speed
d_model_strategy = st.integers(min_value=1, max_value=512)
num_heads_strategy = st.integers(min_value=1, max_value=32)
num_kv_heads_strategy = st.integers(min_value=1, max_value=32)


# ---------------------------------------------------------------------------
# Property 1: Config validation rejects invalid configurations
# ---------------------------------------------------------------------------

class TestConfigValidationRejectsInvalid:
    """**Validates: Requirements 1.4**"""

    @given(
        d_model=d_model_strategy,
        num_heads=num_heads_strategy,
    )
    @settings(max_examples=200)
    def test_rejects_d_model_not_divisible_by_num_heads(self, d_model, num_heads):
        """For any d_model and num_heads where d_model % num_heads != 0,
        constructing a TransformerConfig SHALL raise an AssertionError."""
        assume(d_model % num_heads != 0)

        with pytest.raises(AssertionError):
            TransformerConfig(d_model=d_model, num_heads=num_heads)

    @given(
        num_heads=num_heads_strategy,
        num_kv_heads=num_kv_heads_strategy,
    )
    @settings(max_examples=200)
    def test_rejects_num_heads_not_divisible_by_num_kv_heads(self, num_heads, num_kv_heads):
        """For any num_heads and num_kv_heads where num_heads % num_kv_heads != 0,
        constructing a TransformerConfig SHALL raise an AssertionError."""
        assume(num_heads % num_kv_heads != 0)

        # Use a d_model that IS divisible by num_heads so we isolate the kv_heads check
        d_model = num_heads * 16

        with pytest.raises(AssertionError):
            TransformerConfig(d_model=d_model, num_heads=num_heads, num_kv_heads=num_kv_heads)


# ---------------------------------------------------------------------------
# Unit tests for TransformerConfig defaults
# Validates: Requirements 1.2, 1.3
# ---------------------------------------------------------------------------

class TestTransformerConfigDefaults:
    """Unit tests for TransformerConfig default values and computed properties."""

    def test_num_kv_heads_defaults_to_num_heads(self):
        """When num_kv_heads is not provided, it defaults to num_heads."""
        cfg = TransformerConfig(d_model=128, num_heads=4)
        assert cfg.num_kv_heads == 4

    def test_d_ff_defaults_to_4x_d_model(self):
        """When d_ff is not provided, it defaults to 4 * d_model."""
        cfg = TransformerConfig(d_model=128, num_heads=4)
        assert cfg.d_ff == 512

    def test_d_head_property(self):
        """d_head returns d_model // num_heads."""
        cfg = TransformerConfig(d_model=128, num_heads=4)
        assert cfg.d_head == 32
