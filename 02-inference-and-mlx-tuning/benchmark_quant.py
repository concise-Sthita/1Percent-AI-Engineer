"""Benchmark 4-bit vs 8-bit MLX models on standardized SRE incident triage prompts."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import statistics
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
from mlx_lm import load, stream_generate

DEFAULT_PROMPTS: list[dict[str, str]] = [
    {
        "id": "db_pool_exhaustion",
        "prompt": (
            "Analyze this SRE incident log and return strict JSON with keys "
            "severity, suspected_component, root_cause_category, immediate_check:\n"
            "2026-12-23T04:10:02Z ERROR payment-svc ERR_DB_POOL_EXHAUSTED "
            "active=50/50 waiting=184 p99_ms=4820 upstream=api-gateway 504"
        ),
    },
    {
        "id": "redis_oom_eviction",
        "prompt": (
            "Analyze this SRE incident log and return strict JSON with keys "
            "severity, suspected_component, root_cause_category, immediate_check:\n"
            "2026-12-23T04:11:19Z WARN auth-svc ERR_REDIS_OOM used_memory=3.98Gi "
            "maxmemory=4.00Gi evicted_keys=14290 session_miss_rate=0.61"
        ),
    },
    {
        "id": "dns_timeout_cascade",
        "prompt": (
            "Analyze this SRE incident log and return strict JSON with keys "
            "severity, suspected_component, root_cause_category, immediate_check:\n"
            "2026-12-23T04:12:05Z ERROR checkout-svc dial udp 10.96.0.10:53: "
            "i/o timeout retries=5 circuit_breaker=OPEN"
        ),
    },
]


def _gib(num_bytes: int) -> float:
    return float(num_bytes) / (1024**3)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round((pct / 100.0) * (len(ordered) - 1))))
    return ordered[idx]


def _reset_memory_stats() -> None:
    reset_fn = getattr(mx, "reset_peak_memory", None)
    if callable(reset_fn):
        reset_fn()


def _active_gib() -> float:
    fn = getattr(mx, "get_active_memory", None)
    return _gib(int(fn())) if callable(fn) else 0.0


def _peak_gib() -> float:
    fn = getattr(mx, "get_peak_memory", None)
    return _gib(int(fn())) if callable(fn) else 0.0


def _format_prompt(tokenizer: Any, raw_prompt: str) -> str:
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": raw_prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            return raw_prompt
    return raw_prompt


def benchmark_model(
    model_id: str,
    label: str,
    prompts: list[dict[str, str]],
    max_tokens: int = 160,
    warmup: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load one MLX model, stream each prompt, and collect timing/memory metrics."""
    print(f"\n=== Loading [{label}] {model_id} ===")
    t_load0 = time.perf_counter()
    model, tokenizer = load(model_id)
    load_s = time.perf_counter() - t_load0
    print(f"Loaded in {load_s:.2f}s | active={_active_gib():.2f} GiB")

    if warmup and prompts:
        warm_text = _format_prompt(tokenizer, prompts[0]["prompt"])
        for _ in stream_generate(model, tokenizer, prompt=warm_text, max_tokens=16):
            pass
        mx.eval()

    rows: list[dict[str, Any]] = []
    for item in prompts:
        formatted = _format_prompt(tokenizer, item["prompt"])
        _reset_memory_stats()

        t0 = time.perf_counter()
        ttft_ms: float | None = None
        chunks: list[str] = []
        last_resp: Any = None

        for resp in stream_generate(
            model,
            tokenizer,
            prompt=formatted,
            max_tokens=max_tokens,
        ):
            if ttft_ms is None:
                ttft_ms = (time.perf_counter() - t0) * 1000.0
            chunks.append(resp.text)
            last_resp = resp

        total_ms = (time.perf_counter() - t0) * 1000.0
        output_text = "".join(chunks)

        prompt_tokens = int(getattr(last_resp, "prompt_tokens", 0))
        gen_tokens = int(getattr(last_resp, "generation_tokens", 0))
        prompt_tps = float(getattr(last_resp, "prompt_tps", 0.0))
        gen_tps = float(getattr(last_resp, "generation_tps", 0.0))

        row = {
            "label": label,
            "model_id": model_id,
            "prompt_id": item["id"],
            "prompt_tokens": prompt_tokens,
            "gen_tokens": gen_tokens,
            "ttft_ms": round(ttft_ms or 0.0, 2),
            "total_ms": round(total_ms, 2),
            "prefill_tps": round(prompt_tps, 2),
            "decode_tps": round(gen_tps, 2),
            "active_gib": round(_active_gib(), 4),
            "peak_gib": round(_peak_gib(), 4),
            "output_preview": output_text.strip().replace("\n", " ")[:140],
        }
        rows.append(row)
        print(
            f"  [{item['id']}] TTFT={row['ttft_ms']:7.1f}ms | "
            f"prefill={row['prefill_tps']:6.1f} t/s | "
            f"decode={row['decode_tps']:5.1f} t/s | "
            f"peak={row['peak_gib']:.2f} GiB"
        )

    ttfts = [float(r["ttft_ms"]) for r in rows]
    decodes = [float(r["decode_tps"]) for r in rows]
    peaks = [float(r["peak_gib"]) for r in rows]

    summary = {
        "label": label,
        "model_id": model_id,
        "load_s": round(load_s, 2),
        "ttft_p50_ms": round(statistics.median(ttfts), 2),
        "ttft_p95_ms": round(_percentile(ttfts, 95), 2),
        "decode_p50_tps": round(statistics.median(decodes), 2),
        "peak_max_gib": round(max(peaks), 4),
    }

    del model, tokenizer
    gc.collect()
    clear_cache = getattr(mx, "clear_cache", None)
    if callable(clear_cache):
        clear_cache()

    return rows, summary


def save_results(
    rows: list[dict[str, Any]],
    summaries: list[dict[str, Any]],
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "quant_benchmark_rows.csv"
    json_path = out_dir / "quant_benchmark_summary.json"

    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    json_path.write_text(
        json.dumps({"summaries": summaries, "rows": rows}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved rows to {csv_path}")
    print(f"Saved summary to {json_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare 4-bit vs 8-bit MLX inference latency and memory."
    )
    parser.add_argument(
        "--model-4bit",
        type=str,
        default="mlx-community/Qwen3-8B-4bit",
        help="4-bit MLX model ID on Hugging Face",
    )
    parser.add_argument(
        "--model-8bit",
        type=str,
        default="mlx-community/Qwen3-8B-8bit",
        help="8-bit MLX model ID on Hugging Face (optional if --skip-8bit)",
    )
    parser.add_argument("--max-tokens", type=int, default=160)
    parser.add_argument("--skip-8bit", action="store_true")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("02-inference-and-mlx-tuning/results"),
    )
    args = parser.parse_args()

    all_rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []

    rows_4, sum_4 = benchmark_model(
        model_id=args.model_4bit,
        label="4bit",
        prompts=DEFAULT_PROMPTS,
        max_tokens=args.max_tokens,
    )
    all_rows.extend(rows_4)
    summaries.append(sum_4)

    if not args.skip_8bit:
        rows_8, sum_8 = benchmark_model(
            model_id=args.model_8bit,
            label="8bit",
            prompts=DEFAULT_PROMPTS,
            max_tokens=args.max_tokens,
        )
        all_rows.extend(rows_8)
        summaries.append(sum_8)

    save_results(all_rows, summaries, args.out_dir)

    print("\n=== Summary ===")
    print("label | load_s | ttft_p50_ms | ttft_p95_ms | decode_p50_tps | peak_max_gib")
    print("------+--------+-------------+-------------+----------------+-------------")
    for s in summaries:
        print(
            f"{s['label']:5s} | {s['load_s']:6.2f} | "
            f"{s['ttft_p50_ms']:11.2f} | {s['ttft_p95_ms']:11.2f} | "
            f"{s['decode_p50_tps']:14.2f} | {s['peak_max_gib']:12.4f}"
        )


if __name__ == "__main__":
    main()
