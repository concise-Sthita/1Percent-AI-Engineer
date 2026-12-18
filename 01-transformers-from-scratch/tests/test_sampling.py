"""Unit tests for MLX sampling strategies."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import mlx.core as mx
import pytest

MODULE_PATH = Path(__file__).resolve().parent.parent / "sampling.py"
SPEC = importlib.util.spec_from_file_location("m01_sampling", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
sampling = importlib.util.module_from_spec(SPEC)
sys.modules["m01_sampling"] = sampling
SPEC.loader.exec_module(sampling)


def test_greedy_temperature_zero_is_deterministic() -> None:
    logits = mx.array([0.1, 2.5, -0.3, 1.2, 0.0], dtype=mx.float32)
    first = sampling.sample_next_token(logits, temperature=0.0)
    second = sampling.sample_next_token(logits, temperature=0.0)
    assert first == 1
    assert second == 1


def test_top_k_restricts_candidate_set() -> None:
    mx.random.seed(42)
    logits = mx.array([-10.0, -10.0, 5.0, 4.9, -10.0], dtype=mx.float32)
    seen = {sampling.sample_next_token(logits, temperature=1.0, top_k=2) for _ in range(40)}
    assert seen.issubset({2, 3})


def test_invalid_top_p_raises() -> None:
    logits = mx.array([1.0, 2.0, 3.0], dtype=mx.float32)
    with pytest.raises(ValueError, match="top_p"):
        sampling.sample_next_token(logits, temperature=1.0, top_p=0.0)
