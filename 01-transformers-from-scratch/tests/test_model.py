"""Unit tests for full MLX DecoderLM forward pass and generation loop."""

import mlx.core as mx
import pytest
from model import DecoderLM, generate


def test_decoder_lm_logits_shape() -> None:
    model = DecoderLM(
        vocab_size=512,
        d_model=256,
        n_heads=8,
        n_layers=2,
        max_seq_len=128,
    )
    tokens = mx.array([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]], dtype=mx.int32)
    logits = model(tokens)
    mx.eval(logits)
    assert logits.shape == (2, 5, 512)


def test_generate_greedy_and_sampled_lengths() -> None:
    model = DecoderLM(
        vocab_size=256,
        d_model=256,
        n_heads=8,
        n_layers=2,
        max_seq_len=128,
    )
    prompt = mx.array([[10, 20, 30]], dtype=mx.int32)

    greedy_out = generate(model, prompt, max_new_tokens=6, temperature=0.0)
    sampled_out = generate(model, prompt, max_new_tokens=6, temperature=0.8)
    mx.eval(greedy_out, sampled_out)

    assert greedy_out.shape == (1, 9)
    assert sampled_out.shape == (1, 9)
    assert mx.array_equal(greedy_out[:, :3], prompt).item()


def test_decoder_lm_rejects_exceeding_max_seq_len() -> None:
    model = DecoderLM(
        vocab_size=128,
        d_model=256,
        n_heads=8,
        n_layers=1,
        max_seq_len=8,
    )
    too_long = mx.arange(9, dtype=mx.int32)[None, :]
    with pytest.raises(ValueError, match="max_seq_len"):
        model(too_long)
