"""Unit tests for token embeddings and RoPE invariants."""

import mlx.core as mx
import pytest
from embeddings import TokenEmbedding, apply_rope, precompute_rope_freqs


def test_token_embedding_shape_and_eval() -> None:
    emb = TokenEmbedding(vocab_size=512, d_model=256)
    tokens = mx.array([[1, 4, 9, 16], [2, 3, 5, 7]], dtype=mx.int32)
    out = emb(tokens)
    mx.eval(out)
    assert out.shape == (2, 4, 256)


def test_rope_preserves_norm_and_shape() -> None:
    x = mx.random.normal((2, 8, 128, 32))
    cos, sin = precompute_rope_freqs(head_dim=32, max_seq_len=4096)
    rotated = apply_rope(x, cos, sin)
    mx.eval(x, rotated)

    assert rotated.shape == x.shape
    orig_norm = mx.sqrt(mx.sum(x * x, axis=-1))
    rot_norm = mx.sqrt(mx.sum(rotated * rotated, axis=-1))
    mx.eval(orig_norm, rot_norm)
    assert mx.allclose(orig_norm, rot_norm, atol=1e-4).item()


def test_rope_rejects_odd_head_dim() -> None:
    with pytest.raises(ValueError, match="even"):
        precompute_rope_freqs(head_dim=31, max_seq_len=128)
