# 1Percent-AI-Engineer — Agent & Engineering Rules

## Static Project Context
- **Hardware:** Apple Silicon MacBook Air M5 (24GB Unified Memory, 153 GB/s bandwidth)[span_2](start_span)[span_2](end_span). Keep active local model footprints under 17GB to prevent macOS swap[span_3](start_span)[span_3](end_span).
- **Runtime:** Python 3.15 (`AIEng-env`) managed with `uv`[span_4](start_span)[span_4](end_span).
- **Domain Anchor:** Site Reliability Engineering (SRE) incident triage, log root-cause analysis, and automated runbook remediation[span_5](start_span)[span_5](end_span). Zero toy clones or generic CRUD apps[span_6](start_span)[span_6](end_span).

## Dynamic Workflow Rules
1. **SPEC.md First:** Never generate or modify module code until `<module>/SPEC.md` defines inputs, tensor/data schemas, edge cases, failure modes, and performance budgets[span_7](start_span)[span_7](end_span).
2. **Audit-First Discipline:** Explain *why* an approach was chosen and name one alternative[span_8](start_span)[span_8](end_span). Never introduce unverified boilerplate, silent exception swallowing, or hardcoded secrets[span_9](start_span)[span_9](end_span).
3. **Apple MLX Hygiene:** Always account for MLX lazy evaluation (`mx.eval()`) when profiling latency or memory[span_10](start_span)[span_10](end_span).

## 7-Point Pre-Merge Audit Checklist
Before any commit to `main`, verify[span_11](start_span)[span_11](end_span):
1. **Spec Alignment:** All constraints and edge cases in `SPEC.md` are met[span_12](start_span)[span_12](end_span).
2. **Line-by-Line Ownership:** Every function and transformation is readable and traceable[span_13](start_span)[span_13](end_span).
3. **Complexity & Memory:** No accidental O(n^2) loops where hash maps belong; no unbounded memory growth[span_14](start_span)[span_14](end_span).
4. **Database & Tool Safety:** All SQL queries are parameterized; all tool inputs are validated via Pydantic v2[span_15](start_span)[span_15](end_span).
5. **HTTP & Resilience:** `401`, `422`, `429`, and `500` responses handled cleanly with timeouts and backoff[span_16](start_span)[span_16](end_span).
6. **Secret Hygiene:** Zero keys, tokens, or `.env` files tracked in Git (`gitleaks` passes)[span_17](start_span)[span_17](end_span).
7. **Automated Proof:** `pytest` passes 100% with zero regression on Arize Phoenix / Ragas eval gates[span_18](start_span)[span_18](end_span).
