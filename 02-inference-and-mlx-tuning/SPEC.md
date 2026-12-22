# Phase 2 SPEC: MLX Inference Benchmarks, Prompt Caching & LoRA Triage

- **Target Hardware:** Apple Silicon MacBook Air M5 (24GB unified memory, 153 GB/s bandwidth)
- **Active Memory Ceiling:** Keep active MLX model weights + KV cache under ~17 GB to avoid swap
- **Models (pinned MLX builds):** `mlx-community` Qwen3.5-9B (4-bit and 8-bit)
- **Core Metrics:**
  - Time to First Token (TTFT, ms)
  - Prefill throughput (tokens/sec)
  - Decode throughput (tokens/sec; p50 / p95 latency)
  - Active & peak MLX memory (`mx.get_active_memory()`, `mx.get_peak_memory()`)
- **Artifacts:**
  - `benchmark_quant.py` + `results/*.csv|json`
  - `.safetensors` prompt-cache TTFT comparison (`--prompt-cache-file`)
  - `load_test.py` against `mlx_lm.server` (concurrency 1, 2, 4)
  - SRE triage JSONL dataset (`train.jsonl`, `valid.jsonl`, `test.jsonl`) + `audit_dataset.py`
  - LoRA adapter ablation (`r=8` vs `r=16`) + `post-mortems/02-mlx-inference-and-lora.md`
