"""Sequence-length latency and MLX memory profiler for Module 01 DecoderLM."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import mlx.core as mx
from model import DecoderLM


def _gib(num_bytes: int) -> float:
    return float(num_bytes) / (1024**3)


def _reset_peak() -> None:
    reset_fn = getattr(mx, "reset_peak_memory", None)
    if callable(reset_fn):
        reset_fn()


def _active_bytes() -> int:
    fn = getattr(mx, "get_active_memory", None)
    return int(fn()) if callable(fn) else 0


def _peak_bytes() -> int:
    fn = getattr(mx, "get_peak_memory", None)
    return int(fn()) if callable(fn) else 0


def profile_lengths(
    lengths: list[int],
    batch_size: int = 1,
    vocab_size: int = 256,
    d_model: int = 256,
    n_heads: int = 8,
    n_layers: int = 4,
    warmup_runs: int = 1,
    timed_runs: int = 3,
) -> list[dict[str, float | int]]:
    """Benchmark forward-pass latency and active/peak MLX memory per sequence length."""
    max_len = max(lengths)
    model = DecoderLM(
        vocab_size=vocab_size,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        max_seq_len=max_len,
    )
    mx.eval(model.parameters())

    rows: list[dict[str, float | int]] = []
    for seq_len in lengths:
        tokens = mx.arange(batch_size * seq_len, dtype=mx.int32) % vocab_size
        tokens = tokens.reshape(batch_size, seq_len)

        for _ in range(warmup_runs):
            logits, caches = model(tokens, offset=0, caches=None)
            mx.eval(logits, *[t for pair in caches for t in pair])

        _reset_peak()
        latencies_ms: list[float] = []
        last_active_gib = 0.0
        last_peak_gib = 0.0

        for _ in range(timed_runs):
            t0 = time.perf_counter()
            logits, caches = model(tokens, offset=0, caches=None)
            mx.eval(logits, *[t for pair in caches for t in pair])
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(elapsed_ms)
            last_active_gib = _gib(_active_bytes())
            last_peak_gib = _gib(_peak_bytes())

        mean_ms = sum(latencies_ms) / len(latencies_ms)
        rows.append(
            {
                "seq_len": seq_len,
                "latency_ms": mean_ms,
                "active_gib": last_active_gib,
                "peak_gib": last_peak_gib,
            }
        )

    return rows


def save_plot(rows: list[dict[str, float | int]], out_path: Path) -> None:
    """Save latency and peak memory scaling chart if matplotlib is installed."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping chart generation.")
        return

    out_path.parent.mkdir(parents=True, exist_ok=True)
    seq_lens = [int(r["seq_len"]) for r in rows]
    peak_gibs = [float(r["peak_gib"]) for r in rows]
    latencies = [float(r["latency_ms"]) for r in rows]

    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    ax1.plot(seq_lens, peak_gibs, marker="o", label="Peak Memory (GiB)")
    ax1.set_xlabel("Sequence Length (T)")
    ax1.set_ylabel("Peak MLX Memory (GiB)")
    ax1.grid(True, linestyle="--", alpha=0.4)

    ax2 = ax1.twinx()
    ax2.plot(
        seq_lens,
        latencies,
        marker="s",
        linestyle="--",
        color="tab:orange",
        label="Forward Latency (ms)",
    )
    ax2.set_ylabel("Latency (ms)")

    plt.title("DecoderLM Scaling Across Sequence Length (Apple MLX)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved scaling chart to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile MLX DecoderLM memory/latency.")
    parser.add_argument(
        "--lengths",
        type=int,
        nargs="+",
        default=[128, 512, 1024, 2048, 4096],
        help="Context lengths to profile",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument(
        "--plot-out",
        type=Path,
        default=Path("post-mortems/assets/week1_attention_scaling.png"),
    )
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    rows = profile_lengths(lengths=args.lengths, batch_size=args.batch_size)
    print("seq_len | latency_ms | active_gib | peak_gib")
    print("--------+------------+------------+---------")
    for row in rows:
        print(
            f"{int(row['seq_len']):7d} | "
            f"{float(row['latency_ms']):10.2f} | "
            f"{float(row['active_gib']):10.4f} | "
            f"{float(row['peak_gib']):8.4f}"
        )

    if not args.no_plot:
        save_plot(rows, args.plot_out)


if __name__ == "__main__":
    main()
