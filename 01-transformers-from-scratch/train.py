"""Minimal training and KV-cache generation benchmark for Module 01 DecoderLM."""

from __future__ import annotations

import time

import mlx.core as mx
import mlx.optimizers as optim
from model import DecoderLM, causal_lm_loss, generate_with_cache, train_step

SAMPLE_CORPUS = (
    "2026-12-17T10:00:01Z INFO api-gateway request_id=req-101 status=200 latency_ms=14\n"
    "2026-12-17T10:00:04Z WARN payment-svc pool_active=28 pool_max=30 wait_ms=120\n"
    "2026-12-17T10:00:09Z ERROR postgres-primary ERR_DB_POOL_EXHAUSTED retry_after_s=5\n"
    "2026-12-17T10:00:12Z INFO runbook-agent action=propose_scale_up target=postgres-primary\n"
)


def build_byte_dataset(text: str, seq_len: int) -> tuple[list[int], list[int]]:
    """Build byte-level next-token input and target sequences."""
    raw = list(text.encode("utf-8"))
    if len(raw) <= seq_len:
        repeats = (seq_len // len(raw)) + 2
        raw = (raw * repeats)[: seq_len + 1]
    inputs = raw[:seq_len]
    targets = raw[1 : seq_len + 1]
    return inputs, targets


def memory_gib(fn_name: str) -> float:
    """Read an MLX memory counter in GiB if available."""
    fn = getattr(mx, fn_name, None)
    if callable(fn):
        return float(fn()) / (1024**3)
    return 0.0


def main() -> None:
    seq_len = 64
    steps = 120
    log_every = 20

    inp_ids, tgt_ids = build_byte_dataset(SAMPLE_CORPUS, seq_len=seq_len)
    x_batch = mx.array([inp_ids], dtype=mx.int32)
    y_batch = mx.array([tgt_ids], dtype=mx.int32)

    model = DecoderLM(
        vocab_size=256,
        d_model=256,
        n_heads=8,
        n_layers=4,
        max_seq_len=512,
    )
    optimizer = optim.AdamW(learning_rate=1e-3)

    initial_loss = causal_lm_loss(model, x_batch, y_batch)
    mx.eval(initial_loss)
    print(f"step=0 loss={float(initial_loss.item()):.4f}")

    for step in range(1, steps + 1):
        loss = train_step(model, optimizer, x_batch, y_batch)
        if step % log_every == 0 or step == steps:
            active_gib = memory_gib("get_active_memory")
            peak_gib = memory_gib("get_peak_memory")
            print(
                f"step={step} loss={float(loss.item()):.4f} "
                f"active_gib={active_gib:.4f} peak_gib={peak_gib:.4f}"
            )

    prompt = mx.array([inp_ids[:24]], dtype=mx.int32)
    gen_tokens = 64

    # Warm up once before timing KV-cached decoding.
    warmup = generate_with_cache(model, prompt, max_new_tokens=8, temperature=0.0)
    mx.eval(warmup)

    t0 = time.perf_counter()
    generated = generate_with_cache(model, prompt, max_new_tokens=gen_tokens, temperature=0.0)
    mx.eval(generated)
    elapsed_s = max(time.perf_counter() - t0, 1e-9)
    tok_per_sec = gen_tokens / elapsed_s

    print(
        f"kv_cache_gen tokens={gen_tokens} elapsed_s={elapsed_s:.4f} "
        f"tok_per_sec={tok_per_sec:.2f} active_gib={memory_gib('get_active_memory'):.4f}"
    )


if __name__ == "__main__":
    main()
