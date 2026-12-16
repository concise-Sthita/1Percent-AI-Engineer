"""Unit tests for DecoderLM KV-cache parity, generation, and training step."""

import mlx.core as mx
import mlx.optimizers as optim
import pytest
from model import DecoderLM, causal_lm_loss, generate_with_cache, train_step


def test_decoder_lm_logits_and_cache_shape() -> None:
    model = DecoderLM(
        vocab_size=512,
        d_model=256,
        n_heads=8,
        n_layers=2,
        max_seq_len=128,
    )
    tokens = mx.array([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]], dtype=mx.int32)
    logits, caches = model(tokens)
    mx.eval(logits, *[t for pair in caches for t in pair])

    assert logits.shape == (2, 5, 512)
    assert len(caches) == 2
    k0, v0 = caches[0]
    assert k0.shape == (2, 8, 5, 32)
    assert v0.shape == (2, 8, 5, 32)


def test_kv_cache_matches_uncached_greedy_generation() -> None:
    model = DecoderLM(
        vocab_size=256,
        d_model=256,
        n_heads=8,
        n_layers=2,
        max_seq_len=128,
    )
    prompt = mx.array([[10, 20, 30]], dtype=mx.int32)

    cached_out = generate_with_cache(model, prompt, max_new_tokens=5, temperature=0.0)
    mx.eval(cached_out)

    # Compare each generated token against full uncached prefix evaluation.
    uncached_tokens = prompt
    for _ in range(5):
        full_logits, _ = model(uncached_tokens, offset=0, caches=None)
        next_tok = mx.argmax(full_logits[:, -1, :], axis=-1, keepdims=True)
        mx.eval(next_tok)
        uncached_tokens = mx.concatenate([uncached_tokens, next_tok], axis=1)

    assert cached_out.shape == (1, 8)
    assert mx.array_equal(cached_out, uncached_tokens).item()


def test_train_step_decreases_loss_and_rejects_overflow() -> None:
    model = DecoderLM(
        vocab_size=64,
        d_model=256,
        n_heads=8,
        n_layers=2,
        max_seq_len=64,
    )
    optimizer = optim.AdamW(learning_rate=1e-3)
    inputs = mx.array([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=mx.int32)
    targets = mx.array([[2, 3, 4, 5, 6, 7, 8, 9]], dtype=mx.int32)

    initial_loss = causal_lm_loss(model, inputs, targets)
    mx.eval(initial_loss)

    last_loss = initial_loss
    for _ in range(25):
        last_loss = train_step(model, optimizer, inputs, targets)

    assert float(last_loss.item()) < float(initial_loss.item())

    too_long = mx.arange(65, dtype=mx.int32)[None, :]
    with pytest.raises(ValueError, match="max_seq_len"):
        model(too_long)
