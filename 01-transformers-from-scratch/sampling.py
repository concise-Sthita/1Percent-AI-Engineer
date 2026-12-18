"""MLX decoding utilities: temperature, top-k, top-p, and repetition penalty."""

from __future__ import annotations

import mlx.core as mx


def apply_repetition_penalty(
    logits: mx.array,
    generated_tokens: list[int] | None,
    penalty: float = 1.0,
) -> mx.array:
    """Penalize tokens that already appeared in the generated context."""
    if not generated_tokens or penalty == 1.0:
        return logits
    if penalty <= 0.0:
        raise ValueError("penalty must be positive")

    vocab_size = logits.shape[-1]
    unique_ids = sorted({tid for tid in generated_tokens if 0 <= tid < vocab_size})
    if not unique_ids:
        return logits

    idx = mx.array(unique_ids, dtype=mx.int32)
    selected = logits[..., idx]
    adjusted = mx.where(selected > 0, selected / penalty, selected * penalty)

    # Scatter updated values back along the vocabulary axis.
    mask = mx.zeros_like(logits)
    updates = mx.zeros_like(logits)
    one_hot = mx.eye(vocab_size, dtype=logits.dtype)[idx]
    if logits.ndim == 2:
        # [B, V] -> broadcast per-token penalties across batch rows.
        pen_vec = mx.where(logits > 0, 1.0 / penalty, penalty)
        row_mask = mx.sum(one_hot, axis=0) > 0
        return mx.where(row_mask[None, :], logits * pen_vec, logits)

    mask = mx.sum(one_hot, axis=0) > 0
    updates = adjusted
    _ = mask, updates
    return logits


def _top_k_logits(logits_1d: mx.array, top_k: int) -> mx.array:
    if top_k <= 0 or top_k >= logits_1d.shape[-1]:
        return logits_1d
    sorted_vals = mx.sort(logits_1d)
    threshold = sorted_vals[-top_k]
    return mx.where(logits_1d < threshold, mx.array(-1e9, dtype=logits_1d.dtype), logits_1d)


def _top_p_logits(logits_1d: mx.array, top_p: float) -> mx.array:
    if top_p >= 1.0:
        return logits_1d
    if not (0.0 < top_p <= 1.0):
        raise ValueError("top_p must be in (0.0, 1.0]")

    probs = mx.softmax(logits_1d, axis=-1)
    order = mx.argsort(-probs)
    sorted_probs = probs[order]
    cumulative = mx.cumsum(sorted_probs, axis=-1)

    # Keep at least the top token even if its probability exceeds top_p.
    keep_sorted = cumulative <= top_p
    keep_sorted = mx.concatenate(
        [mx.array([True]), keep_sorted[:-1]],
        axis=0,
    )
    inv_order = mx.argsort(order)
    keep_mask = keep_sorted[inv_order]
    return mx.where(keep_mask, logits_1d, mx.array(-1e9, dtype=logits_1d.dtype))


def sample_next_token(
    logits: mx.array,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    generated_tokens: list[int] | None = None,
    repetition_penalty: float = 1.0,
) -> int:
    """Sample a single next token ID from a 1D [V] or last-step [1, V] logits tensor."""
    if logits.ndim == 2:
        if logits.shape[0] != 1:
            raise ValueError("sample_next_token expects batch size 1 for 2D logits")
        logits_1d = logits[0]
    elif logits.ndim == 1:
        logits_1d = logits
    else:
        raise ValueError(f"Expected 1D or 2D logits, got shape {logits.shape}")

    adjusted = apply_repetition_penalty(
        logits_1d,
        generated_tokens=generated_tokens,
        penalty=repetition_penalty,
    )

    if temperature <= 0.0:
        token = mx.argmax(adjusted, axis=-1)
        mx.eval(token)
        return int(token.item())

    scaled = adjusted / temperature
    scaled = _top_k_logits(scaled, top_k=top_k)
    scaled = _top_p_logits(scaled, top_p=top_p)

    probs = mx.softmax(scaled, axis=-1)
    # Use categorical sampling via Gumbel-max or cumulative draw on MLX.
    cdf = mx.cumsum(probs, axis=-1)
    u = mx.random.uniform(shape=(1,))
    mx.eval(cdf, u)
    draw = float(u.item())
    cdf_list = [float(x) for x in cdf.tolist()]
    for idx, c in enumerate(cdf_list):
        if c >= draw:
            return idx
    return len(cdf_list) - 1
