"""Causal multi-head self-attention with RoPE and KV cache in Apple MLX."""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn
from embeddings import apply_rope

KVCache = tuple[mx.array, mx.array]


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention over [B, T, d_model] tensors."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def __call__(
        self,
        x: mx.array,
        cos: mx.array,
        sin: mx.array,
        offset: int = 0,
        cache: KVCache | None = None,
    ) -> tuple[mx.array, KVCache]:
        batch_size, seq_len, _ = x.shape

        q = (
            self.q_proj(x)
            .reshape(batch_size, seq_len, self.n_heads, self.head_dim)
            .transpose(0, 2, 1, 3)
        )
        k = (
            self.k_proj(x)
            .reshape(batch_size, seq_len, self.n_heads, self.head_dim)
            .transpose(0, 2, 1, 3)
        )
        v = (
            self.v_proj(x)
            .reshape(batch_size, seq_len, self.n_heads, self.head_dim)
            .transpose(0, 2, 1, 3)
        )

        q = apply_rope(q, cos, sin, offset=offset)
        k = apply_rope(k, cos, sin, offset=offset)

        if cache is not None:
            prev_k, prev_v = cache
            k = mx.concatenate([prev_k, k], axis=2)
            v = mx.concatenate([prev_v, v], axis=2)

        total_k_len = k.shape[2]
        scores = (q @ k.transpose(0, 1, 3, 2)) * self.scale

        # Causal mask: query at `offset + i` cannot attend to keys at `j > offset + i`.
        q_positions = mx.arange(offset, offset + seq_len, dtype=mx.int32)[:, None]
        k_positions = mx.arange(total_k_len, dtype=mx.int32)[None, :]
        causal_mask = q_positions < k_positions
        scores = mx.where(causal_mask[None, None, :, :], -1e9, scores)

        weights = mx.softmax(scores, axis=-1)
        context = (weights @ v).transpose(0, 2, 1, 3).reshape(batch_size, seq_len, self.d_model)
        return self.out_proj(context), (k, v)
