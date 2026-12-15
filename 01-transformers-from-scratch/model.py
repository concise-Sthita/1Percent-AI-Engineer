"""Full decoder-only Transformer language model and token generation in Apple MLX."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
from block import RMSNorm, TransformerBlock
from embeddings import TokenEmbedding, precompute_rope_freqs


class DecoderLM(nn.Module):
    """Decoder-only Transformer producing next-token logits [B, T, vocab_size]."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        n_heads: int = 8,
        n_layers: int = 4,
        max_seq_len: int = 4096,
        hidden_dim: int | None = None,
        rope_base: float = 10000.0,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.max_seq_len = max_seq_len

        self.tok_emb = TokenEmbedding(vocab_size=vocab_size, d_model=d_model)
        head_dim = d_model // n_heads
        cos, sin = precompute_rope_freqs(
            head_dim=head_dim,
            max_seq_len=max_seq_len,
            base=rope_base,
        )
        self._cos = cos
        self._sin = sin

        self.blocks = [
            TransformerBlock(
                d_model=d_model,
                n_heads=n_heads,
                hidden_dim=hidden_dim,
            )
            for _ in range(n_layers)
        ]
        self.norm = RMSNorm(d_model=d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def __call__(self, token_ids: mx.array, offset: int = 0) -> mx.array:
        _, seq_len = token_ids.shape
        if offset + seq_len > self.max_seq_len:
            raise ValueError(
                f"Sequence length ({offset + seq_len}) exceeds max_seq_len ({self.max_seq_len})"
            )

        x = self.tok_emb(token_ids)
        for block in self.blocks:
            x = block(x, self._cos, self._sin, offset=offset)
        x = self.norm(x)
        return self.lm_head(x)


def generate(
    model: DecoderLM,
    prompt_ids: mx.array,
    max_new_tokens: int,
    temperature: float = 0.0,
) -> mx.array:
    """Autoregressively generate tokens from prompt_ids of shape [B, T_prompt]."""
    if max_new_tokens < 0:
        raise ValueError(f"max_new_tokens must be non-negative, got {max_new_tokens}")
    if max_new_tokens == 0:
        return prompt_ids

    tokens = prompt_ids
    for _ in range(max_new_tokens):
        # Crop window if total context approaches max_seq_len.
        context = tokens[:, -model.max_seq_len :]
        logits = model(context, offset=0)
        next_logits = logits[:, -1, :]

        if temperature <= 0.0:
            next_token = mx.argmax(next_logits, axis=-1, keepdims=True)
        else:
            scaled = next_logits / temperature
            next_token = mx.random.categorical(scaled, axis=-1)[:, None]

        mx.eval(next_token)
        tokens = mx.concatenate([tokens, next_token], axis=1)

    return tokens
