# 1Percent-AI-Engineer

12-week Apple Silicon AI engineering curriculum anchored in SRE incident triage, log root-cause analysis, and runbook remediation.

## Modules

- `01-transformers-from-scratch/` — Pure MLX decoder (`DecoderLM`), KV cache, memory profiler, BPE inspector, and sampling helpers
- `02-inference-and-mlx-tuning/` — Quantization benchmarks, prompt caching, and LoRA triage adapter (planned)
- `03-context-and-hybrid-rag/` — Runbook ingestion, Qdrant hybrid retrieval, and eval gates (planned)
- `04-stateful-sre-agent/` — MCP servers, PydanticAI nodes, and LangGraph HITL workflows (planned)
- `05-production-hardening/` — FastAPI gateway, security controls, Docker, and Azure deployment (planned)
- `post-mortems/` — Engineering write-ups and *CURIOUS DIGEST* drafts

## Quick Verification

```bash
ruff check 01-transformers-from-scratch
ruff format --check 01-transformers-from-scratch
pytest
