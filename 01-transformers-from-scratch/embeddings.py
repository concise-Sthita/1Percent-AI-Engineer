"""Token embeddings and Rotary Positional Embeddings (RoPE) in Apple MLX."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn


class TokenEmbedding(nn.Module):
    """Lookup table mapping token IDs [B, T] to dense vectors [B, T, d_model]."""

    def __init__(self, vocab_size: int, d_model: int) -> None:
        super().__init__()
        self.weight = mx.random.normal((vocab_size, d_model)) * 0.02

    def __call__(self, token_ids: mx.array) -> mx.array:
        return self.weight[token_ids]


def precompute_rope_freqs(
    head_dim: int, max_seq_len: int, base: float = 10000.0
) -> tuple[mx.array, mx.array]:
    """Compute cosine and sine frequency tables of shape [max_seq_len, head_dim // 2]."""
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")

    half_dim = head_dim // 2
    exponents = mx.arange(0, half_dim, dtype=mx.float32) / half_dim
    inv_freq = 1.0 / (base**exponents)

    positions = mx.arange(max_seq_len, dtype=mx.float32)[:, None]
    angles = positions * inv_freq[None, :]
    return mx.cos(angles), mx.sin(angles)


def apply_rope(x: mx.array, cos: mx.array, sin: mx.array, offset: int = 0) -> mx.array:
    """Apply RoPE rotation to tensor x of shape [B, n_heads, T, head_dim]."""
    _, _, seq_len, head_dim = x.shape
    half_dim = head_dim // 2

    cos_slice = cos[offset : offset + seq_len][None, None, :, :]
    sin_slice = sin[offset : offset + seq_len][None, None, :, :]

    x_even = x[..., :half_dim]
    x_odd = x[..., half_dim:]

    rotated_even = x_even * cos_slice - x_odd * sin_slice
    rotated_odd = x_even * sin_slice + x_odd * cos_slice
    return mx.concatenate([rotated_even, rotated_odd], axis=-1)
