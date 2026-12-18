"""Inspect tokenizer fragmentation and token-to-character ratios on SRE payloads."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from typing import Any

RAW_LOG_SAMPLE = (
    "2026-12-18T10:15:02.441Z ERROR payment-svc trace_id=9f8c2a1b-4d3e-4f10-9a2b "
    "ERR_DB_POOL_EXHAUSTED host=10.24.8.19:5432 retry_after_s=5\n"
    "  at com.digit.payments.PoolGuard.acquire(PoolGuard.java:142)"
)

CLEAN_JSON_SAMPLE = json.dumps(
    {
        "ts": "2026-12-18T10:15:02Z",
        "service": "payment-svc",
        "error": "ERR_DB_POOL_EXHAUSTED",
        "retry_after_s": 5,
    },
    separators=(",", ":"),
)


@dataclass(frozen=True)
class InspectionReport:
    """Summary metrics for a single text payload."""

    label: str
    tokenizer_backend: str
    char_count: int
    token_count: int
    tokens_per_char: float
    preview_pieces: list[str]


def _load_external_tokenizer(model_id: str) -> Any | None:
    """Load an optional Hugging Face tokenizer if transformers is installed."""
    try:
        from transformers import AutoTokenizer  # type: ignore[import-not-found]
    except ImportError:
        return None

    try:
        return AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    except Exception:
        return None


def inspect_payload(
    label: str,
    text: str,
    model_id: str | None = None,
    max_preview: int = 12,
) -> InspectionReport:
    """Tokenize text and compute fragmentation ratios."""
    tokenizer = _load_external_tokenizer(model_id) if model_id else None

    if tokenizer is not None:
        token_ids = tokenizer.encode(text, add_special_tokens=False)
        pieces = [
            tokenizer.convert_ids_to_tokens(tid)
            if hasattr(tokenizer, "convert_ids_to_tokens")
            else str(tid)
            for tid in token_ids[:max_preview]
        ]
        backend = model_id or "external"
    else:
        raw_bytes = text.encode("utf-8")
        token_ids = list(raw_bytes)
        pieces = [f"0x{b:02x}" for b in raw_bytes[:max_preview]]
        backend = "utf8-byte-fallback"

    char_count = len(text)
    token_count = len(token_ids)
    ratio = (token_count / char_count) if char_count > 0 else 0.0

    return InspectionReport(
        label=label,
        tokenizer_backend=backend,
        char_count=char_count,
        token_count=token_count,
        tokens_per_char=ratio,
        preview_pieces=pieces,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect BPE/byte log fragmentation.")
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional Hugging Face tokenizer ID (falls back to UTF-8 bytes)",
    )
    args = parser.parse_args()

    reports = [
        inspect_payload("raw_log", RAW_LOG_SAMPLE, model_id=args.model),
        inspect_payload("clean_json", CLEAN_JSON_SAMPLE, model_id=args.model),
    ]

    print("label      | backend            | chars | tokens | tok_per_char")
    print("-----------+--------------------+-------+--------+-------------")
    for rep in reports:
        print(
            f"{rep.label:10s} | {rep.tokenizer_backend[:18]:18s} | "
            f"{rep.char_count:5d} | {rep.token_count:6d} | {rep.tokens_per_char:12.4f}"
        )
        print(f"  preview: {rep.preview_pieces}")


if __name__ == "__main__":
    main()
