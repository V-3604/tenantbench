"""OpenAI-style /v1/completions streaming backend.

Serves the local vLLM and SGLang engines, the mock engine, and OpenAI's legacy completions
surface. This is the harness's original request path, moved here unchanged so the local engine
reproduces to the same records.
"""

from __future__ import annotations

import json
import time
from typing import Any

import aiohttp

from tenantbench.backends.base import Backend, RequestRecord
from tenantbench.config import EngineSpec
from tenantbench.schedule import ScheduledRequest

_NETWORK_ERRORS = (aiohttp.ClientError, ConnectionError, OSError)


class OpenAICompletionsBackend(Backend):
    def __init__(
        self,
        engine: EngineSpec,
        model_id: str,
        request_timeout_s: float,
        max_connections: int,
        worker_id: int,
    ) -> None:
        self._engine = engine
        self._model_id = model_id
        self._request_timeout_s = request_timeout_s
        self._max_connections = max_connections
        self._worker_id = worker_id
        self._session: aiohttp.ClientSession | None = None

    async def open(self) -> None:
        connector = aiohttp.TCPConnector(limit=self._max_connections)
        timeout = aiohttp.ClientTimeout(total=self._request_timeout_s, sock_connect=30)
        self._session = aiohttp.ClientSession(connector=connector, timeout=timeout)

    async def close(self) -> None:
        if self._session is not None:
            await self._session.close()
            self._session = None

    def _build_body(self, req: ScheduledRequest) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self._model_id,
            "prompt": req.prompt,
            "max_tokens": req.target_output_tokens,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        body.update(self._engine.extra_body)
        if req.priority is not None and self._engine.priority_field is not None:
            body[self._engine.priority_field] = self._engine.priority_value(req.priority)
        return body

    async def send(self, req: ScheduledRequest, start_at: float) -> RequestRecord:
        assert self._session is not None, "backend.send called outside its async context"
        url = self._engine.base_url + self._engine.completions_path
        body = self._build_body(req)
        sent_at = time.perf_counter() - start_at
        first_chunk_at: float | None = None
        done_at: float | None = None
        num_chunks = 0
        usage_prompt: int | None = None
        usage_output: int | None = None
        finish_reason: str | None = None
        status = "ok"
        http_status: int | None = None
        error_detail: str | None = None

        try:
            async with self._session.post(url, json=body) as resp:
                http_status = resp.status
                if resp.status != 200:
                    detail = (await resp.text())[:300]
                    return RequestRecord(
                        index=req.index,
                        tenant=req.tenant,
                        worker_id=self._worker_id,
                        scheduled_at_s=req.issue_at_s,
                        sent_at_s=sent_at,
                        first_chunk_at_s=None,
                        done_at_s=time.perf_counter() - start_at,
                        target_prompt_tokens=req.target_prompt_tokens,
                        target_output_tokens=req.target_output_tokens,
                        usage_prompt_tokens=None,
                        usage_output_tokens=None,
                        num_chunks=0,
                        status="http_error",
                        http_status=resp.status,
                        finish_reason=None,
                        error_detail=detail,
                    )
                async for raw_line in resp.content:
                    line = raw_line.strip()
                    if not line.startswith(b"data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == b"[DONE]":
                        break
                    chunk = json.loads(payload)
                    choices = chunk.get("choices") or []
                    if choices:
                        if choices[0].get("text"):
                            num_chunks += 1
                            if first_chunk_at is None:
                                first_chunk_at = time.perf_counter() - start_at
                        if choices[0].get("finish_reason"):
                            finish_reason = choices[0]["finish_reason"]
                    usage = chunk.get("usage")
                    if usage:
                        usage_prompt = usage.get("prompt_tokens")
                        usage_output = usage.get("completion_tokens")
            done_at = time.perf_counter() - start_at
        except TimeoutError:
            status = "timeout"
            done_at = time.perf_counter() - start_at
        except _NETWORK_ERRORS as exc:
            status = f"error:{type(exc).__name__}"
            error_detail = str(exc)[:300]
            done_at = time.perf_counter() - start_at

        return RequestRecord(
            index=req.index,
            tenant=req.tenant,
            worker_id=self._worker_id,
            scheduled_at_s=req.issue_at_s,
            sent_at_s=sent_at,
            first_chunk_at_s=first_chunk_at,
            done_at_s=done_at,
            target_prompt_tokens=req.target_prompt_tokens,
            target_output_tokens=req.target_output_tokens,
            usage_prompt_tokens=usage_prompt,
            usage_output_tokens=usage_output,
            num_chunks=num_chunks,
            status=status,
            http_status=http_status,
            finish_reason=finish_reason,
            error_detail=error_detail,
        )
