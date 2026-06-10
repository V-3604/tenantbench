"""Prompt construction with controlled token lengths.

Prompts are windows into a seeded synthetic corpus, sized in tokens of the target
model's tokenizer. Content is semantically meaningless on purpose: scheduler cost
depends on token counts, not meaning, and synthetic ASCII text keeps tokenization
stable under decode/re-encode and carries no license restrictions.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from tenantbench.config import LengthDist

_WORDS = (
    "the of and to in is that it for on with as are this be at by from or an have not "
    "but had they you which one all were her she there been their when who will more no "
    "if out so said what up its about into than them can only other new some could time "
    "these two may then do first any my now such like our over man me even most made "
    "after also did many before must through back years where much your way well down "
    "should because each just those people how too little state good very make world "
    "still own see men work long get here between both life being under never day same "
    "another know while last might us great old year off come since against go came "
    "right used take three states himself few house use during without again place "
    "around however home small found mrs thought went say part once general high upon "
    "school every"
).split()


class TokenizerLike(Protocol):
    def encode(self, text: str) -> list[int]: ...

    def decode(self, ids: list[int]) -> str: ...


@dataclass
class HFTokenizer:
    """Wraps a tokenizers.Tokenizer loaded from a HF model repo's tokenizer.json."""

    _inner: object

    @classmethod
    def from_hub(cls, model_id: str) -> HFTokenizer:
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        path = hf_hub_download(repo_id=model_id, filename="tokenizer.json")
        return cls(_inner=Tokenizer.from_file(path))

    def encode(self, text: str) -> list[int]:
        return self._inner.encode(text, add_special_tokens=False).ids  # type: ignore[attr-defined]

    def decode(self, ids: list[int]) -> str:
        return self._inner.decode(ids, skip_special_tokens=True)  # type: ignore[attr-defined]


class WhitespaceTokenizer:
    """Offline tokenizer for mock runs and tests: one whitespace-separated word per token.

    Token counts will not match any real model tokenizer; use only where the engine
    does not tokenize (mockserve) or where exact counts do not matter.
    """

    def __init__(self) -> None:
        self._word_to_id: dict[str, int] = {}
        self._id_to_word: list[str] = []

    def encode(self, text: str) -> list[int]:
        ids = []
        for word in text.split():
            if word not in self._word_to_id:
                self._word_to_id[word] = len(self._id_to_word)
                self._id_to_word.append(word)
            ids.append(self._word_to_id[word])
        return ids

    def decode(self, ids: list[int]) -> str:
        return " ".join(self._id_to_word[i] for i in ids)


def synthetic_text(rng: np.random.Generator, n_words: int) -> str:
    """Seeded word-salad prose: sentences of 6-14 words, paragraph breaks every 8 sentences."""
    words = rng.choice(np.array(_WORDS), size=n_words)
    out: list[str] = []
    i = 0
    sentence_idx = 0
    while i < n_words:
        length = int(rng.integers(6, 15))
        sentence = " ".join(words[i : i + length])
        out.append(sentence.capitalize() + ".")
        i += length
        sentence_idx += 1
        if sentence_idx % 8 == 0:
            out.append("\n\n")
    return " ".join(out)


class Corpus:
    """A tokenized synthetic corpus supporting fixed-token-length window extraction."""

    def __init__(self, tokenizer: TokenizerLike, rng: np.random.Generator, min_tokens: int) -> None:
        self.tokenizer = tokenizer
        n_words = int(min_tokens * 1.2) + 64
        ids = tokenizer.encode(synthetic_text(rng, n_words))
        while len(ids) < min_tokens:
            n_words = int(n_words * 1.5)
            ids = tokenizer.encode(synthetic_text(rng, n_words))
        self.ids = ids

    def window(self, n_tokens: int, rng: np.random.Generator) -> str:
        if n_tokens > len(self.ids):
            raise ValueError(
                f"requested window of {n_tokens} tokens exceeds corpus size {len(self.ids)}; "
                f"increase corpus min_tokens"
            )
        offset = int(rng.integers(0, len(self.ids) - n_tokens + 1))
        return self.tokenizer.decode(self.ids[offset : offset + n_tokens])


def sample_length(dist: LengthDist, rng: np.random.Generator) -> int:
    if dist.dist == "constant":
        value = dist.mean
    else:
        sigma_sq = float(np.log(1.0 + dist.cv**2))
        mu = float(np.log(dist.mean)) - sigma_sq / 2.0
        value = float(rng.lognormal(mean=mu, sigma=sigma_sq**0.5))
    return int(np.clip(round(value), dist.min_tokens, dist.max_tokens))


def build_prompt(
    corpus: Corpus,
    tokenizer: TokenizerLike,
    target_tokens: int,
    rng: np.random.Generator,
    bust_prefix: bool,
    tenant_name: str,
) -> str:
    """A prompt of approximately target_tokens tokens.

    bust_prefix prepends a unique header so no two requests share a token prefix,
    isolating scheduler behavior from prefix-cache hits. The realized token count
    can drift by a few tokens after decode/re-encode; the loadgen records the
    engine-reported prompt_tokens as ground truth.
    """
    if not bust_prefix:
        return corpus.window(target_tokens, rng)
    header = f"req {uuid.uuid4().hex[:12]} tenant {tenant_name}\n"
    header_tokens = len(tokenizer.encode(header))
    body_tokens = max(target_tokens - header_tokens, 1)
    return header + corpus.window(body_tokens, rng)
