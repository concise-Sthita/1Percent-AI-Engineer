"""Decoder Transformer with KV cache, cross-entropy loss, and MLX grad step."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from attention import KVCache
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

    def __call__(
        self,
        token_ids: mx.array,
        offset: int = 0,
        caches: list[KVCache] | None = None,
    ) -> tuple[mx.array, list[KVCache]]:
        _, seq_len = token_ids.shape
        if offset + seq_len > self.max_seq_len:
            raise ValueError(
                f"Sequence length ({offset + seq_len}) exceeds max_seq_len ({self.max_seq_len})"
            )

        x = self.tok_emb(token_ids)
        next_caches: list[KVCache] = []
        for idx, block in enumerate(self.blocks):
            layer_cache = caches[idx] if caches is not None else None
            x, layer_next_cache = block(
                x,
                self._cos,
                self._sin,
                offset=offset,
                cache=layer_cache,
            )
            next_caches.append(layer_next_cache)

        x = self.norm(x)
        return self.lm_head(x), next_caches


def generate_with_cache(
    model: DecoderLM,
    prompt_ids: mx.array,
    max_new_tokens: int,
    temperature: float = 0.0,
) -> mx.array:
    """Autoregressively generate tokens using a per-layer KV cache."""
    if max_new_tokens < 0:
        raise ValueError(f"max_new_tokens must be non-negative, got {max_new_tokens}")
    if max_new_tokens == 0:
        return prompt_ids

    prompt_len = prompt_ids.shape[1]
    if prompt_len + max_new_tokens > model.max_seq_len:
        raise ValueError(
            f"Total length ({prompt_len + max_new_tokens}) "
            f"exceeds max_seq_len ({model.max_seq_len})"
        )

    # Prefill prompt once to populate K/V caches.
    logits, caches = model(prompt_ids, offset=0, caches=None)
    next_logits = logits[:, -1, :]
    if temperature <= 0.0:
        first_token = mx.argmax(next_logits, axis=-1, keepdims=True)
    else:
        first_token = mx.random.categorical(next_logits / temperature, axis=-1)[:, None]

    # Materialize first token and KV caches before stepping.
    mx.eval(first_token, *[t for pair in caches for t in pair])
    tokens = mx.concatenate([prompt_ids, first_token], axis=1)
    offset = prompt_len

    for _ in range(max_new_tokens - 1):
        step_input = tokens[:, -1:]
        step_logits, caches = model(step_input, offset=offset, caches=caches)
        step_next_logits = step_logits[:, -1, :]

        if temperature <= 0.0:
            next_token = mx.argmax(step_next_logits, axis=-1, keepdims=True)
        else:
            next_token = mx.random.categorical(step_next_logits / temperature, axis=-1)[:, None]

        mx.eval(next_token, *[t for pair in caches for t in pair])
        tokens = mx.concatenate([tokens, next_token], axis=1)
        offset += 1

    return tokens


def causal_lm_loss(
    model: DecoderLM,
    input_ids: mx.array,
    target_ids: mx.array,
) -> mx.array:
    """Compute mean cross-entropy loss over [B, T] next-token targets."""
    logits, _ = model(input_ids, offset=0, caches=None)
    vocab_size = logits.shape[-1]
    flat_logits = logits.reshape(-1, vocab_size)
    flat_targets = target_ids.reshape(-1)
    return nn.losses.cross_entropy(flat_logits, flat_targets, reduction="mean")


def train_step(
    model: DecoderLM,
    optimizer: optim.Optimizer,
    input_ids: mx.array,
    target_ids: mx.array,
) -> mx.array:
    """Perform one forward/backward/optimizer update step and return loss."""
    loss_and_grad_fn = nn.value_and_grad(model, causal_lm_loss)
    loss, grads = loss_and_grad_fn(model, input_ids, target_ids)
    optimizer.update(model, grads)
    mx.eval(loss, model.parameters(), optimizer.state)
    return loss
