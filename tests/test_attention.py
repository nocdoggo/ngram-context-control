"""Property-based tests for CausalSelfAttention.

# Feature: toy-transformer, Property 5: Causal masking — future tokens do not affect past outputs
# Validates: Requirements 3.3
"""

from __future__ import annotations

import torch
from hypothesis import given, settings, strategies as st

from src.toy_transformer.attention import CausalSelfAttention
from src.toy_transformer.config import TransformerConfig

# Small, fixed config for deterministic testing (dropout=0.0, eval mode)
_CFG = TransformerConfig(
    num_layers=1,
    d_model=64,
    num_heads=2,
    vocab_size=128,
    max_seq_len=32,
    dropout=0.0,
)


@settings(max_examples=200, deadline=None)
@given(
    seq_len=st.integers(min_value=2, max_value=16),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
def test_causal_masking_future_tokens_do_not_affect_past(
    seq_len: int,
    seed: int,
) -> None:
    """**Validates: Requirements 3.3**

    For any input sequence and any position i, modifying tokens at positions
    j > i shall NOT change the CausalSelfAttention output at position i.
    """
    gen = torch.Generator().manual_seed(seed)

    # Build the module once per example and put in eval mode
    torch.manual_seed(seed)
    attn = CausalSelfAttention(_CFG)
    attn.eval()

    d_model = _CFG.d_model

    # Random input: (1, seq_len, d_model)
    x_orig = torch.randn(1, seq_len, d_model, generator=gen)

    # Pick a random position i with at least one future position
    i = torch.randint(0, seq_len - 1, (1,), generator=gen).item()

    # Create a modified copy where positions j > i have different random values
    x_modified = x_orig.clone()
    x_modified[:, i + 1 :, :] = torch.randn(
        1, seq_len - i - 1, d_model, generator=gen,
    )

    # Run attention on both inputs
    with torch.no_grad():
        out_orig = attn(x_orig)
        out_modified = attn(x_modified)

    # Output at position i must be identical
    assert torch.allclose(out_orig[:, i, :], out_modified[:, i, :], atol=1e-5), (
        f"Causal masking violated at position {i}: "
        f"max diff = {(out_orig[:, i, :] - out_modified[:, i, :]).abs().max().item()}"
    )



# Feature: toy-transformer, Property 6: Zero attn_mask and attn_bias are identity operations
# Validates: Requirements 3.4, 3.5


@settings(max_examples=200, deadline=None)
@given(
    seq_len=st.integers(min_value=1, max_value=16),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
def test_zero_mask_and_bias_are_identity(
    seq_len: int,
    seed: int,
) -> None:
    """**Validates: Requirements 3.4, 3.5**

    Passing attn_mask=torch.zeros(...) SHALL produce the same output as
    attn_mask=None.  The same SHALL hold for attn_bias.
    """
    torch.manual_seed(seed)
    attn = CausalSelfAttention(_CFG)
    attn.eval()

    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(1, seq_len, _CFG.d_model, generator=gen)

    zero_mask = torch.zeros(1, _CFG.num_heads, seq_len, seq_len)

    with torch.no_grad():
        out_none = attn(x)

        # attn_mask=zeros should be identical to attn_mask=None
        out_zero_mask = attn(x, attn_mask=zero_mask)
        assert torch.allclose(out_none, out_zero_mask, atol=1e-5), (
            f"attn_mask=zeros differs from None: "
            f"max diff = {(out_none - out_zero_mask).abs().max().item()}"
        )

        # attn_bias=zeros should be identical to attn_bias=None
        out_zero_bias = attn(x, attn_bias=zero_mask)
        assert torch.allclose(out_none, out_zero_bias, atol=1e-5), (
            f"attn_bias=zeros differs from None: "
            f"max diff = {(out_none - out_zero_bias).abs().max().item()}"
        )
