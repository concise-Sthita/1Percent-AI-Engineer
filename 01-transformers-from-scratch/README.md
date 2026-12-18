# Module 01: Transformers from Scratch (Pure Apple MLX)

Pure MLX implementation of a decoder-only Transformer (`DecoderLM`) with RoPE, per-layer KV caching, cross-entropy training, sequence-length memory profiling, sampling utilities, and log tokenization inspection.

## Hardware & Environment

- **Target Hardware:** Apple Silicon MacBook Air M5 (24GB unified memory, 153 GB/s memory bandwidth; active MLX target ceiling ~17 GB)
- **Runtime:** Python 3.15.3 (`AIEng-env`), `mlx`, `mlx-lm`, `pytest`, `ruff 0.17.7`, `pre-commit` with `gitleaks`
- **Reference Config:** `d_model=256`, `n_heads=8`, `head_dim=32`, `n_layers=4`

## Module Layout

- `SPEC.md` — Architecture shapes, KV-cache invariants, and profiling targets
- `embeddings.py` & `tests/test_embeddings.py` — Token embeddings and RoPE frequency/rotation helpers
- `attention.py` & `tests/test_attention.py` — Causal multi-head self-attention with RoPE and KV cache `(out, cache)`
- `block.py` & `tests/test_block.py` — RMSNorm, SwiGLU FFN, and pre-norm `TransformerBlock` with cache threading
- `model.py` & `tests/test_model.py` — `DecoderLM`, KV-cached `generate_with_cache`, `causal_lm_loss`, and `train_step`
- `train.py` — End-to-end training convergence loop and KV-cache generation throughput check
- `profile_memory.py` — Sequence-length latency and MLX active/peak memory profiler
- `bpe_inspector.py` — Tokenizer / UTF-8 byte fragmentation inspector for SRE logs vs. JSON
- `sampling.py` & `tests/test_sampling.py` — Temperature, top-k, top-p, and repetition penalty helpers

## Sequence-Length Memory & Latency Profile

Measured forward-pass scaling across context lengths (`profile_memory.py`):

| `seq_len` | Latency (ms) | Active Memory (GiB) | Peak Memory (GiB) |
| --- | --- | --- | --- |
| 128 | 3.67 | 0.0142 | 0.0272 |
| 512 | 4.64 | 0.0181 | 0.0907 |
| 1024 | 16.40 | 0.0235 | 0.2329 |
| 2048 | 55.95 | 0.0505 | 0.7108 |
| 4096 | 245.87 | 0.1039 | 1.7537 |

Scaling chart (when generated): `../post-mortems/assets/week1_attention_scaling.png`.

## Tokenization Fragmentation Snapshot

Offline `utf8-byte-fallback` run (`bpe_inspector.py`):

| Payload | Backend | Chars | Tokens | Tokens / Char |
| --- | --- | --- | --- | --- |
| `raw_log` | `utf8-byte-fallback` | 196 | 196 | 1.0000 |
| `clean_json` | `utf8-byte-fallback` | 103 | 103 | 1.0000 |

## Verification

```bash
ruff check 01-transformers-from-scratch
ruff format --check 01-transformers-from-scratch
pytest
