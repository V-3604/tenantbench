"""Prompt construction: length control, determinism, tokenizer roundtrips."""

from __future__ import annotations

import numpy as np

from tenantbench.arrivals import tenant_rng
from tenantbench.config import LengthDist
from tenantbench.workload import (
    Corpus,
    WhitespaceTokenizer,
    build_prompt,
    sample_length,
    synthetic_text,
)


def test_whitespace_tokenizer_roundtrip() -> None:
    tok = WhitespaceTokenizer()
    text = "the quick brown fox the quick"
    ids = tok.encode(text)
    assert len(ids) == 6
    assert tok.decode(ids) == text


def test_synthetic_text_deterministic() -> None:
    a = synthetic_text(np.random.Generator(np.random.PCG64(1)), 500)
    b = synthetic_text(np.random.Generator(np.random.PCG64(1)), 500)
    assert a == b


def test_corpus_window_exact_length_with_whitespace_tokenizer() -> None:
    tok = WhitespaceTokenizer()
    corpus = Corpus(tok, tenant_rng(0, 0, "corpus"), min_tokens=2000)
    window = corpus.window(137, tenant_rng(0, 0, "corpus"))
    assert len(tok.encode(window)) == 137


def test_sample_length_constant() -> None:
    dist = LengthDist(dist="constant", mean=256)
    rng = tenant_rng(0, 0, "prompt_len")
    assert all(sample_length(dist, rng) == 256 for _ in range(10))


def test_sample_length_lognormal_mean_and_clipping() -> None:
    dist = LengthDist(dist="lognormal", mean=512, cv=0.8, min_tokens=16, max_tokens=2048)
    rng = tenant_rng(0, 0, "prompt_len")
    samples = [sample_length(dist, rng) for _ in range(20000)]
    assert all(16 <= s <= 2048 for s in samples)
    assert abs(np.mean(samples) - 512) < 25


def test_build_prompt_close_to_target_and_unique() -> None:
    tok = WhitespaceTokenizer()
    corpus = Corpus(tok, tenant_rng(0, 0, "corpus"), min_tokens=2000)
    rng = tenant_rng(0, 1, "corpus")
    p1 = build_prompt(corpus, tok, 200, rng, bust_prefix=True, tenant_name="t")
    p2 = build_prompt(corpus, tok, 200, rng, bust_prefix=True, tenant_name="t")
    assert p1 != p2
    assert abs(len(tok.encode(p1)) - 200) <= 2
