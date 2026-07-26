"""Shared pytest fixtures for ngram-embedding tests."""

import pytest
import torch


@pytest.fixture
def default_config():
    """Default configuration values for NgramEmbeddingLayer."""
    return {
        "vocab_size": 1000,
        "d_model": 64,
        "n_gram_order": 3,
        "num_buckets": 5000,
        "num_sub_tables": 4,
        "sub_table_dim": 16,
        "hash_base": 31,
    }


@pytest.fixture
def random_token_ids():
    """Generate a random batch of token IDs."""
    def _generate(batch_size=2, seq_len=10, vocab_size=1000):
        return torch.randint(0, vocab_size, (batch_size, seq_len))
    return _generate


@pytest.fixture
def device():
    """Return the best available device."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
