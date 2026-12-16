"""Unit tests for causal multi-head self-attention invariants."""

import mlx.core as mx
import pytest
from attention import CausalSelfAttention
from embeddings import precompute_rope_freqs


def test_causal_attention_output_shape() -> None:
    attn = CausalSelfAttention(d_model=256, n_heads=8)
    x = mx.random.normal((2, 32, 256))
    cos, sin = precompute_rope_freqs(head_dim=32, max_seq_len=128)
    out, _ = attn(x, cos, sin)
    mx.eval(out)
    assert out.shape == (2, 32, 256)


def test_causal_mask_prevents_future_leakage() -> None:
    attn = CausalSelfAttention(d_model=256, n_heads=8)
    cos, sin = precompute_rope_freqs(head_dim=32, max_seq_len=128)

    x_base = mx.random.normal((1, 8, 256))
    # Perturb only token at index 5; tokens 0..4 must remain invariant under causality.
    x_mutated = mx.concatenate(
        [
            x_base[:, :5, :],
            mx.random.normal((1, 1, 256)) + 10.0,
            x_base[:, 6:, :],
        ],
        axis=1,
    )

    out_base, _ = attn(x_base, cos, sin)
    out_mutated, _ = attn(x_mutated, cos, sin)
    mx.eval(out_base, out_mutated)

    assert mx.allclose(out_base[:, :5, :], out_mutated[:, :5, :], atol=1e-5).item()


def test_invalid_head_split_raises() -> None:
    with pytest.raises(ValueError, match="divisible"):
        CausalSelfAttention(d_model=256, n_heads=6)
