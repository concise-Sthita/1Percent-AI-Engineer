"""Pre-norm Transformer decoder block with RMSNorm and SwiGLU in Apple MLX."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
from attention import CausalSelfAttention, KVCache


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization over the last feature dimension."""

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = mx.ones((d_model,))

    def __call__(self, x: mx.array) -> mx.array:
        rms = mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + self.eps)
        return x * rms * self.weight


class SwiGLU(nn.Module):
    """Gated feed-forward network using SiLU (Swish) activation."""

    def __init__(self, d_model: int, hidden_dim: int | None = None) -> None:
        super().__init__()
        ffn_dim = hidden_dim if hidden_dim is not None else int(8 * d_model / 3)
        self.gate_proj = nn.Linear(d_model, ffn_dim, bias=False)
        self.up_proj = nn.Linear(d_model, ffn_dim, bias=False)
        self.down_proj = nn.Linear(ffn_dim, d_model, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    """Pre-norm causal Transformer block with residual connections."""

    def __init__(self, d_model: int, n_heads: int, hidden_dim: int | None = None) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(d_model)
        self.attn = CausalSelfAttention(d_model=d_model, n_heads=n_heads)
        self.ffn_norm = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model=d_model, hidden_dim=hidden_dim)

    def __call__(
        self,
        x: mx.array,
        cos: mx.array,
        sin: mx.array,
        offset: int = 0,
        cache: KVCache | None = None,
    ) -> tuple[mx.array, KVCache]:
        attn_out, next_cache = self.attn(self.attn_norm(x), cos, sin, offset=offset, cache=cache)
        x = x + attn_out
        x = x + self.ffn(self.ffn_norm(x))
        return x, next_cache
