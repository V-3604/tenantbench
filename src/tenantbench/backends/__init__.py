"""Backend factory: resolve a Backend implementation from an engine config.

A backend is selected by EngineSpec.backend; when that is unset it defaults from the engine
kind so existing local-engine configs keep working with no change.
"""

from __future__ import annotations

from tenantbench.backends.base import Backend, RequestRecord
from tenantbench.backends.openai_completions import OpenAICompletionsBackend
from tenantbench.config import EngineSpec

_DEFAULT_BACKEND_BY_KIND = {
    "vllm": "openai_completions",
    "sglang": "openai_completions",
    "mock": "openai_completions",
    "openai": "openai_completions",
}


def resolve_backend_name(engine: EngineSpec) -> str:
    if engine.backend:
        return engine.backend
    return _DEFAULT_BACKEND_BY_KIND.get(engine.kind, "openai_completions")


def make_backend(
    engine: EngineSpec,
    model_id: str,
    request_timeout_s: float,
    max_connections: int,
    worker_id: int,
) -> Backend:
    name = resolve_backend_name(engine)
    if name == "openai_completions":
        return OpenAICompletionsBackend(
            engine, model_id, request_timeout_s, max_connections, worker_id
        )
    raise NotImplementedError(f"backend {name!r} (engine {engine.name!r}) is not implemented yet")


__all__ = ["Backend", "RequestRecord", "make_backend", "resolve_backend_name"]
