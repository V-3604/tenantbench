"""Backend selection from engine config and the unimplemented-backend guard."""

from __future__ import annotations

import pytest

from tenantbench.backends import make_backend, resolve_backend_name
from tenantbench.backends.openai_completions import OpenAICompletionsBackend
from tenantbench.config import EngineSpec


def _engine(**overrides: object) -> EngineSpec:
    params: dict[str, object] = {"name": "e", "kind": "vllm", "base_url": "http://127.0.0.1:8000"}
    params.update(overrides)
    return EngineSpec(**params)  # type: ignore[arg-type]


def test_local_kinds_default_to_openai_completions() -> None:
    for kind in ("vllm", "sglang", "mock", "openai"):
        assert resolve_backend_name(_engine(kind=kind)) == "openai_completions"


def test_explicit_backend_overrides_kind_default() -> None:
    assert resolve_backend_name(_engine(kind="openai", backend="openai_chat")) == "openai_chat"


def test_make_backend_builds_openai_completions() -> None:
    backend = make_backend(
        engine=_engine(),
        model_id="m",
        request_timeout_s=30.0,
        max_connections=0,
        worker_id=0,
    )
    assert isinstance(backend, OpenAICompletionsBackend)


def test_make_backend_unimplemented_raises() -> None:
    with pytest.raises(NotImplementedError):
        make_backend(
            engine=_engine(kind="bedrock", backend="bedrock"),
            model_id="m",
            request_timeout_s=30.0,
            max_connections=0,
            worker_id=0,
        )


def test_invalid_backend_rejected() -> None:
    with pytest.raises(ValueError, match="backend"):
        _engine(backend="nonsense")
