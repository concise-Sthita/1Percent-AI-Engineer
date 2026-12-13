# Module 01: Nano-Transformer in Pure Apple MLX — SPEC

## Objective
Implement a causal GPT-style decoder from scratch using `mlx.core` and `mlx.nn` (no high-level transformer wrappers) to build first-principles intuition for attention math, causal masking, and Apple Silicon unified memory scaling[span_27](start_span)[span_27](end_span).

## Tensor Contracts
- **Input token IDs:** `int32` array of shape `[B, T]` (batch size `B`, sequence length `T`)[span_28](start_span)[span_28](end_span)
- **Hidden states:** `float16` or `float32` array of shape `[B, T, C]` (`C` = embedding/model dimension)[span_29](start_span)[span_29](end_span)
- **Multi-head projections:** `[B, n_heads, T, head_dim]` where `C = n_heads * head_dim`[span_30](start_span)[span_30](end_span)
- **Output logits:** `[B, T, vocab_size]`[span_31](start_span)[span_31](end_span)

## Target Model Config (Baseline)
- `vocab_size`: 4096 (or tokenizer-matched for Week 2)[span_32](start_span)[span_32](end_span)
- `d_model (C)`: 256[span_33](start_span)[span_33](end_span)
- `n_heads`: 8 (`head_dim = 32`)[span_34](start_span)[span_34](end_span)
- `n_layers`: 4[span_35](start_span)[span_35](end_span)
- `dtype`: `mx.float32` (unit tests) and `mx.float16` (memory profiling)[span_36](start_span)[span_36](end_span)

## Profiling & Verification Targets
- **Target sequence lengths (`T`):** `128`, `512`, `1024`, `2048`, `4096`[span_37](start_span)[span_37](end_span)
- **Hardware metrics:** Forward-pass latency (ms), `mx.get_active_memory()`, and `mx.get_peak_memory()` on 24GB unified memory[span_38](start_span)[span_38](end_span).
- **Invariants (must pass `pytest`):**
  1. Exact output shapes across all layers and batch sizes[span_39](start_span)[span_39](end_span).
  2. Strict causal masking: future attention weights equal `0.0`, and perturbing token `t+1` produces zero change in logits at position `t`[span_40](start_span)[span_40](end_span).
  3. Zero `NaN` or `Inf` values during forward pass and sampling[span_41](start_span)[span_41](end_span).

## Out of Scope (Module 01)
- FlashAttention custom Metal kernels (profile naive `O(T^2)` first to observe the bottleneck directly)[span_42](start_span)[span_42](end_span).
- Multi-GPU / distributed training[span_43](start_span)[span_43](end_span).
