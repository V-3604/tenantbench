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

from tenantbench.backends import make_backend
from tenantbench.backends.base import RequestRecord
from tenantbench.config import EngineSpec
from tenantbench.schedule import ScheduledRequest


@dataclass
class WorkerConfig:
    worker_id: int
    requests: list[ScheduledRequest]
    engine: EngineSpec
    model_id: str
    request_timeout_s: float
    max_connections: int
    records_path: str


async def _worker_async(cfg: WorkerConfig, barrier, shared_start) -> None:
    backend = make_backend(
        engine=cfg.engine,
        model_id=cfg.model_id,
        request_timeout_s=cfg.request_timeout_s,
        max_connections=cfg.max_connections,
        worker_id=cfg.worker_id,
    )
    async with backend:
        barrier.wait()
        barrier.wait()
        start_at: float = shared_start.value
        tasks: list[asyncio.Task[RequestRecord]] = []
        for req in cfg.requests:
            delay = (start_at + req.issue_at_s) - time.perf_counter()
            if delay > 0:
                await asyncio.sleep(delay)
            tasks.append(asyncio.create_task(backend.send(req, start_at)))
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
