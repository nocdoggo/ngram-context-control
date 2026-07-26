# Feature: toy-transformer, Property 2: RoPE frequency correctness
# Validates: Requirements 2.1

"""Property-based test verifying that RotaryPositionEmbedding precomputed
cos/sin caches match the reference RoPE frequency formula."""

from __future__ import annotations

import math

import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from src.toy_transformer.rope import RotaryPositionEmbedding


MAX_SEQ_LEN = 128
BASE = 10000.0


@settings(max_examples=200)
@given(
    d_head=st.sampled_from([4, 8, 16, 32, 64]),
    pos=st.integers(min_value=0, max_value=MAX_SEQ_LEN - 1),
)
def test_rope_frequency_correctness(d_head: int, pos: int) -> None:
    """**Validates: Requirements 2.1**

    For any even d_head and position index pos in [0, max_seq_len),
    the precomputed cos_cache and sin_cache values SHALL match the
    reference formula:
        freq_i = 1 / (base^(2i / d_head))
        cos_val = cos(pos * freq_i)
        sin_val = sin(pos * freq_i)

    The cache uses repeat_interleave(2, dim=-1), so:
        cos_cache[pos, 2*i] == cos_cache[pos, 2*i+1] == cos(pos * freq_i)
        sin_cache[pos, 2*i] == sin_cache[pos, 2*i+1] == sin(pos * freq_i)
    """
    rope = RotaryPositionEmbedding(d_head, max_seq_len=MAX_SEQ_LEN, base=BASE)

    cos_row = rope.cos_cache[pos]  # shape (d_head,)
    sin_row = rope.sin_cache[pos]  # shape (d_head,)

    for i in range(d_head // 2):
        freq_i = 1.0 / (BASE ** (2.0 * i / d_head))
        angle = pos * freq_i

        expected_cos = math.cos(angle)
        expected_sin = math.sin(angle)

        # Both interleaved slots should equal the reference value
        assert torch.allclose(
            cos_row[2 * i].unsqueeze(0),
            torch.tensor([expected_cos], dtype=torch.float32),
            atol=1e-5,
            rtol=1e-5,
        ), f"cos mismatch at d_head={d_head}, pos={pos}, i={i}: got {cos_row[2*i].item()}, expected {expected_cos}"

        assert torch.allclose(
            cos_row[2 * i + 1].unsqueeze(0),
            torch.tensor([expected_cos], dtype=torch.float32),
            atol=1e-5,
            rtol=1e-5,
        ), f"cos interleave mismatch at d_head={d_head}, pos={pos}, i={i}"

        assert torch.allclose(
            sin_row[2 * i].unsqueeze(0),
            torch.tensor([expected_sin], dtype=torch.float32),
            atol=1e-5,
            rtol=1e-5,
        ), f"sin mismatch at d_head={d_head}, pos={pos}, i={i}: got {sin_row[2*i].item()}, expected {expected_sin}"

        assert torch.allclose(
            sin_row[2 * i + 1].unsqueeze(0),
            torch.tensor([expected_sin], dtype=torch.float32),
            atol=1e-5,
            rtol=1e-5,
        ), f"sin interleave mismatch at d_head={d_head}, pos={pos}, i={i}"


# Feature: toy-transformer, Property 3: RoPE relative position invariance
# Validates: Requirements 2.2


@st.composite
def relative_position_pairs(draw: st.DrawFn):
    """Generate two (query_pos, key_pos) pairs with the same relative distance.

    Returns (i1, j1, i2, j2) such that i1 - j1 == i2 - j2 and all
    positions lie in [0, MAX_SEQ_LEN).
    """
    max_pos = MAX_SEQ_LEN  # 128

    # Pick a relative distance in (-max_pos, max_pos)
    rel_dist = draw(st.integers(min_value=-(max_pos - 1), max_value=max_pos - 1))

    # i must satisfy: 0 <= i < max_pos  AND  0 <= i - rel_dist < max_pos
    lo = max(0, rel_dist)
    hi = min(max_pos, max_pos + rel_dist)
    # hi > lo is guaranteed because |rel_dist| < max_pos

    i1 = draw(st.integers(min_value=lo, max_value=hi - 1))
    i2 = draw(st.integers(min_value=lo, max_value=hi - 1))

    j1 = i1 - rel_dist
    j2 = i2 - rel_dist

    return i1, j1, i2, j2


@settings(max_examples=200)
@given(
    d_head=st.sampled_from([16, 32]),
    positions=relative_position_pairs(),
    data=st.data(),
)
def test_rope_relative_position_invariance(
    d_head: int,
    positions: tuple[int, int, int, int],
    data: st.SearchStrategy,
) -> None:
    """**Validates: Requirements 2.2**

    For any two query vectors at positions i1 and i2, and two key vectors
    at positions j1 and j2, if i1 - j1 == i2 - j2 (same relative distance),
    then the dot product of the RoPE-rotated query and key SHALL be equal
    (within floating-point tolerance).
    """
    i1, j1, i2, j2 = positions

    rope = RotaryPositionEmbedding(d_head, max_seq_len=MAX_SEQ_LEN, base=BASE)

    # Random query and key vectors — same vectors used for both pairs
    q_vec = torch.randn(1, 1, 1, d_head)
    k_vec = torch.randn(1, 1, 1, d_head)

    # Helper: apply RoPE to a single vector at a specific position
    # by placing it in a sequence-length tensor and extracting the result.
    def apply_rope_at(vec: torch.Tensor, pos: int, is_query: bool) -> torch.Tensor:
        seq_len = pos + 1
        full = torch.zeros(1, 1, seq_len, d_head)
        full[:, :, pos, :] = vec
        if is_query:
            rotated, _ = rope(full, torch.zeros_like(full), seq_len)
        else:
            _, rotated = rope(torch.zeros_like(full), full, seq_len)
        return rotated[:, :, pos, :]  # (1, 1, d_head)

    # Rotate q at i1 and i2, k at j1 and j2
    q_at_i1 = apply_rope_at(q_vec, i1, is_query=True)
    k_at_j1 = apply_rope_at(k_vec, j1, is_query=False)
    q_at_i2 = apply_rope_at(q_vec, i2, is_query=True)
    k_at_j2 = apply_rope_at(k_vec, j2, is_query=False)

    # Dot products
    dot1 = (q_at_i1 * k_at_j1).sum()
    dot2 = (q_at_i2 * k_at_j2).sum()

    assert torch.allclose(dot1, dot2, atol=1e-4), (
        f"RoPE relative position invariance violated: "
        f"dot(q@{i1}, k@{j1})={dot1.item():.6f} != "
        f"dot(q@{i2}, k@{j2})={dot2.item():.6f}, "
        f"rel_dist={i1 - j1}"
    )
