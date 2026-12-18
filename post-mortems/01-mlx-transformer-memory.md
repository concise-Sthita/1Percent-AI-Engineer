# What Building a Nano-Transformer on Apple Silicon Taught Me About Memory Bandwidth and Tokenization

**Module:** `01-transformers-from-scratch` (`1Percent-AI-Engineer`)
**Hardware:** Apple Silicon MacBook Air M5 (24GB unified memory, 153 GB/s memory bandwidth; active MLX target ceiling ~17 GB)
**Environment:** Python 3.15.3 (`AIEng-env`), Apple MLX (`mlx`, `mlx-lm`), `pytest`, `ruff 0.17.7`
**Model Config:** `DecoderLM` (`d_model=256`, `n_heads=8`, `head_dim=32`, `n_layers=4`)

---

## 1. Why This Exists

I built a decoder-only Transformer from scratch in pure Apple MLX—embeddings, RoPE, causal multi-head self-attention with per-layer KV caching, RMSNorm/SwiGLU blocks, cross-entropy training (`train_step`), sequence-length profiling, and SRE log tokenization checks—before touching local fine-tuning or agents. The goal was to replace vague intuition about "attention memory" and "token bloat" with real numbers measured on my own 24GB MacBook Air.

---

## 2. Forward-Pass Memory & Latency Scaling

Running `01-transformers-from-scratch/profile_memory.py` across context lengths from `128` to `4096` tokens (batch size `1`):

| `seq_len` | Latency (ms) | Active Memory (GiB) | Peak Memory (GiB) |
| --- | --- | --- | --- |
| 128 | 3.67 | 0.0142 | 0.0272 |
| 512 | 4.64 | 0.0181 | 0.0907 |
| 1024 | 16.40 | 0.0235 | 0.2329 |
| 2048 | 55.95 | 0.0505 | 0.7108 |
| 4096 | 245.87 | 0.1039 | 1.7537 |

![DecoderLM Sequence-Length Scaling](assets/week1_attention_scaling.png)

### Key Observations

- **Peak memory grows far faster than active memory:** Going from `seq_len=128` to `4096` (a **32×** context jump) increased active memory by **~7.3×** (`0.0142 → 0.1039 GiB`), but peak memory jumped by **~64.5×** (`0.0272 → 1.7537 GiB`) and latency rose **~67×** (`3.67 → 245.87 ms`).
- **Why this matters on 24GB unified memory:** Even on a tiny 4-layer, `d_model=256` model, unoptimized full-sequence attention creates intermediate `[B, n_heads, T, T]` buffers that dominate peak RAM during prefill. On larger 9B–24B models, keeping total active footprint under **~17 GB** is mandatory to avoid macOS swapping to disk.

---

## 3. Tokenization Cost: Raw SRE Logs vs. Compact JSON

Running `01-transformers-from-scratch/bpe_inspector.py` in offline UTF-8 byte-fallback mode (`utf8-byte-fallback`):

| Payload | Backend | Chars | Tokens | Tokens / Char |
| --- | --- | --- | --- | --- |
| `raw_log` | `utf8-byte-fallback` | 196 | 196 | 1.0000 |
| `clean_json` | `utf8-byte-fallback` | 103 | 103 | 1.0000 |

- Stripping noisy stack-trace framing and structuring the incident into compact JSON cut the payload from **196** to **103** byte tokens (**93 fewer tokens**, or **~1.90×** smaller) before any subword BPE merges are applied.
- In Phase 2, I will re-run `bpe_inspector.py --model <tokenizer-id>` against a cached Qwen/Llama BPE tokenizer to measure real subword fragmentation on timestamps, UUIDs, and error codes like `ERR_DB_POOL_EXHAUSTED`.

---

## 4. Bugs Hit and Fixed

1. **Tuple-unpacking mismatch after adding KV caching:**
   - Updating `CausalSelfAttention` and `TransformerBlock` to return `(output, cache)` tuples broke existing unit tests (`test_attention.py`, `test_block.py`) with `TypeError: tuple indices must be integers or slices, not tuple` where tests still expected a single tensor.
   - *Fix:* Unpacked both return values (`out_base, _ = attn(...)`, `out_mutated, _ = attn(...)`, and similarly in `test_block.py`), restoring `12/12` passing `pytest` tests.
2. **Environment isolation (`mlx` vs. global `matplotlib`):**
   - Running `profile_memory.py` outside `AIEng-env` failed with `ModuleNotFoundError: No module named 'mlx'`, while running inside `AIEng-env` initially skipped chart generation when `matplotlib` was not installed inside the venv.
   - *Fix:* Kept `profile_memory.py` resilient with a clean `--no-plot` / `ImportError` fallback and generated the scaling chart cleanly inside the `AIEng-env` workflow.

---

## 5. Verification & Next Steps

- **Lint & Format:** `ruff check 01-transformers-from-scratch` and `ruff format --check 01-transformers-from-scratch` pass cleanly.
- **Tests:** All unit tests across embeddings, causal attention, Transformer blocks, `DecoderLM`, and sampling pass under `pytest`.
- **Next:** Tag `v0.1-phase1-internals` and move into **Module 02 (`02-inference-and-mlx-tuning/`)** for 4-bit vs. 8-bit quantization benchmarks, `.safetensors` prompt caching, and LoRA fine-tuning on SRE incident triage.
