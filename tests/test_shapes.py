# Feature: toy-transformer, Property 4: Output shape consistency
# Validates: Requirements 2.3, 3.1, 3.8, 4.2
"""Property-based test verifying output shapes of all transformer components.

**Validates: Requirements 2.3, 3.1, 3.8, 4.2**

For any valid TransformerConfig (including GQA), batch size, and sequence length,
every component must produce outputs with the correct shapes.
"""

from __future__ import annotations

import torch
from hypothesis import given, settings, HealthCheck
from hypothesis import strategies as st

from src.toy_transformer.config import TransformerConfig
from src.toy_transformer.attention import CausalSelfAttention
from src.toy_transformer.feedforward import FeedForward
from src.toy_transformer.block import TransformerBlock
from src.toy_transformer.model import ToyTransformer


# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------

@st.composite
def valid_transformer_config(draw: st.DrawFn) -> TransformerConfig:
    """Generate a valid TransformerConfig with small dimensions for speed."""
    d_model = draw(st.sampled_from([64, 128]))
    num_heads = draw(st.sampled_from([2, 4]))
    # num_kv_heads must divide num_heads
    kv_choices = [h for h in [1, 2, 4] if num_heads % h == 0]
    num_kv_heads = draw(st.sampled_from(kv_choices))

    return TransformerConfig(
        num_layers=1,
        d_model=d_model,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        vocab_size=128,
        max_seq_len=64,
        dropout=0.0,
        n_gram_order=2,
        num_buckets=500,
        num_sub_tables=2,
        sub_table_dim=32,
    )


# ---------------------------------------------------------------------------
# Property test
# ---------------------------------------------------------------------------

@given(
    config=valid_transformer_config(),
    batch_size=st.integers(min_value=1, max_value=4),
    seq_len=st.integers(min_value=1, max_value=16),
)
@settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_output_shape_consistency(
    config: TransformerConfig,
    batch_size: int,
    seq_len: int,
) -> None:
    """All components produce tensors with the expected shapes.

    **Validates: Requirements 2.3, 3.1, 3.8, 4.2**
    """
    B, T, D = batch_size, seq_len, config.d_model
    V = config.vocab_size

    # Shared random input for attention, feedforward, and block
    x = torch.randn(B, T, D)

    # --- 1. CausalSelfAttention: (B, T, D) → (B, T, D) ---
    attn = CausalSelfAttention(config)
    attn.eval()
    with torch.no_grad():
        attn_out = attn(x)
    assert attn_out.shape == (B, T, D), (
        f"CausalSelfAttention shape mismatch: {attn_out.shape} != {(B, T, D)}"
    )

    # --- 2. FeedForward: (B, T, D) → (B, T, D) ---
    ffn = FeedForward(config)
    ffn.eval()
    with torch.no_grad():
        ffn_out = ffn(x)
    assert ffn_out.shape == (B, T, D), (
        f"FeedForward shape mismatch: {ffn_out.shape} != {(B, T, D)}"
    )

    # --- 3. TransformerBlock: (B, T, D) → BlockOutput with correct shapes ---
    block = TransformerBlock(config)
    block.eval()
    with torch.no_grad():
        block_out = block(x)
    assert block_out.hidden_states.shape == (B, T, D), (
        f"TransformerBlock hidden_states shape mismatch: "
        f"{block_out.hidden_states.shape} != {(B, T, D)}"
    )
    assert block_out.attn_out.shape == (B, T, D), (
        f"TransformerBlock attn_out shape mismatch: "
        f"{block_out.attn_out.shape} != {(B, T, D)}"
    )

    # --- 4. ToyTransformer: (B, T) token_ids → logits (B, T, V) ---
    model = ToyTransformer(config)
    model.eval()
    token_ids = torch.randint(0, V, (B, T))
    with torch.no_grad():
        output = model(token_ids)
    assert output.logits.shape == (B, T, V), (
        f"ToyTransformer logits shape mismatch: "
        f"{output.logits.shape} != {(B, T, V)}"
    )
