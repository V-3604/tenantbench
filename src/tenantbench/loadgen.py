"""Open-loop, multi-process load generator.

Design constraints this module exists to satisfy:
- Open loop: request issuance follows the precomputed schedule and never waits on
  responses, so server queueing delay cannot suppress offered load (the
  coordinated-omission failure mode of closed-loop generators).
- Multi-process: a single asyncio event loop saturates and inflates client-side
  latency at high concurrency (arXiv:2605.24217). Work is sharded round-robin
  across worker processes; per-request schedule lag is recorded so any residual
  client-side bias is measurable instead of silent.
"""

from __future__ import annotations

import asyncio
import json
import multiprocessing as mp
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import aiohttp

from tenantbench.config import EngineSpec
from tenantbench.schedule import ScheduledRequest

_NETWORK_ERRORS = (aiohttp.ClientError, ConnectionError, OSError)


@dataclass
class RequestRecord:
    index: int
    tenant: str
    worker_id: int
    scheduled_at_s: float
    sent_at_s: float | None
    first_chunk_at_s: float | None
    done_at_s: float | None
    target_prompt_tokens: int
    target_output_tokens: int
    usage_prompt_tokens: int | None
    usage_output_tokens: int | None
    num_chunks: int
    status: str
    http_status: int | None
    finish_reason: str | None
    error_detail: str | None


@dataclass
class WorkerConfig:
    worker_id: int
    requests: list[ScheduledRequest]
    engine: EngineSpec
    model_id: str
    request_timeout_s: float
    max_connections: int
    records_path: str


def _build_body(req: ScheduledRequest, cfg: WorkerConfig) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": cfg.model_id,
        "prompt": req.prompt,
        "max_tokens": req.target_output_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    body.update(cfg.engine.extra_body)
    if req.priority is not None and cfg.engine.priority_field is not None:
        body[cfg.engine.priority_field] = cfg.engine.priority_value(req.priority)
    return body


async def _do_request(
    session: aiohttp.ClientSession,
    req: ScheduledRequest,
    cfg: WorkerConfig,
    start_at: float,
) -> RequestRecord:
    url = cfg.engine.base_url + cfg.engine.completions_path
    body = _build_body(req, cfg)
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
        async with session.post(url, json=body) as resp:
            http_status = resp.status
            if resp.status != 200:
                detail = (await resp.text())[:300]
                return RequestRecord(
                    index=req.index,
                    tenant=req.tenant,
                    worker_id=cfg.worker_id,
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
        worker_id=cfg.worker_id,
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


async def _worker_async(cfg: WorkerConfig, barrier, shared_start) -> None:
    connector = aiohttp.TCPConnector(limit=cfg.max_connections)
    timeout = aiohttp.ClientTimeout(total=cfg.request_timeout_s, sock_connect=30)
    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        barrier.wait()
        barrier.wait()
        start_at: float = shared_start.value
        tasks: list[asyncio.Task[RequestRecord]] = []
        for req in cfg.requests:
            delay = (start_at + req.issue_at_s) - time.perf_counter()
            if delay > 0:
                await asyncio.sleep(delay)
            tasks.append(asyncio.create_task(_do_request(session, req, cfg, start_at)))
        records = await asyncio.gather(*tasks)

    with open(cfg.records_path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(asdict(record)) + "\n")


def _worker_main(cfg: WorkerConfig, barrier, shared_start) -> None:
    asyncio.run(_worker_async(cfg, barrier, shared_start))


def run_loadgen(
    requests: list[ScheduledRequest],
    engine: EngineSpec,
    model_id: str,
    workers: int,
    request_timeout_s: float,
    max_connections: int,
    out_dir: Path,
    duration_s: float,
) -> Path:
    """Execute the schedule and return the path to the merged records.jsonl."""
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    out_dir.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(workers + 1)
    shared_start = ctx.Value("d", 0.0)

    procs: list[mp.process.BaseProcess] = []
    worker_files: list[Path] = []
    for worker_id in range(workers):
        records_path = out_dir / f"records_worker{worker_id}.jsonl"
        worker_files.append(records_path)
        cfg = WorkerConfig(
            worker_id=worker_id,
            requests=requests[worker_id::workers],
            engine=engine,
            model_id=model_id,
            request_timeout_s=request_timeout_s,
            max_connections=max_connections,
            records_path=str(records_path),
        )
        proc = ctx.Process(target=_worker_main, args=(cfg, barrier, shared_start), daemon=False)
        proc.start()
        procs.append(proc)

    barrier.wait()
    shared_start.value = time.perf_counter() + 1.5
    barrier.wait()
    (out_dir / "loadgen_meta.json").write_text(
        json.dumps({"start_at_perf_counter_s": shared_start.value}), encoding="utf-8"
    )

    deadline_s = duration_s + request_timeout_s + 120.0
    for proc in procs:
        proc.join(timeout=deadline_s)
        if proc.is_alive():
            proc.terminate()
            raise RuntimeError(
                f"loadgen worker pid={proc.pid} exceeded deadline of {deadline_s:.0f}s; run aborted"
            )
        if proc.exitcode != 0:
            raise RuntimeError(f"loadgen worker pid={proc.pid} exited with code {proc.exitcode}")

    merged = out_dir / "records.jsonl"
    rows: list[dict[str, Any]] = []
    for path in worker_files:
        with open(path, encoding="utf-8") as f:
            rows.extend(json.loads(line) for line in f)
    rows.sort(key=lambda r: r["index"])
    with open(merged, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    return merged
