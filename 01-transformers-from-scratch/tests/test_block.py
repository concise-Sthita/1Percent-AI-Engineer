"""Unit tests for RMSNorm, SwiGLU, and TransformerBlock invariants."""

import mlx.core as mx
from block import RMSNorm, SwiGLU, TransformerBlock
from embeddings import precompute_rope_freqs


def test_rmsnorm_unit_rms_output() -> None:
    norm = RMSNorm(d_model=256)
    x = mx.random.normal((2, 16, 256)) * 5.0 + 3.0
    out = norm(x)
    mx.eval(out)

    rms = mx.sqrt(mx.mean(out * out, axis=-1))
    mx.eval(rms)
    assert out.shape == x.shape
    assert mx.allclose(rms, mx.ones_like(rms), atol=1e-4).item()


def test_swiglu_output_shape() -> None:
    ffn = SwiGLU(d_model=256)
    x = mx.random.normal((2, 16, 256))
    out = ffn(x)
    mx.eval(out)
    assert out.shape == (2, 16, 256)


def test_transformer_block_shape_and_causality() -> None:
    block = TransformerBlock(d_model=256, n_heads=8)
    cos, sin = precompute_rope_freqs(head_dim=32, max_seq_len=128)

    x_base = mx.random.normal((1, 8, 256))
    x_mutated = mx.concatenate(
        [
            x_base[:, :4, :],
            mx.random.normal((1, 1, 256)) - 7.5,
            x_base[:, 5:, :],
        ],
        axis=1,
    )

    out_base, _ = block(x_base, cos, sin)
    out_mutated, _ = block(x_mutated, cos, sin)
    mx.eval(out_base, out_mutated)

    assert out_base.shape == (1, 8, 256)
    assert mx.allclose(out_base[:, :4, :], out_mutated[:, :4, :], atol=1e-5).item()
