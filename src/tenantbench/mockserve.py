"""Mock OpenAI-compatible completions server with a slot-based queueing model.

Purpose: GPU-free integration tests and a runnable demo of the harness. A fixed
number of batch slots gates admission (FIFO), so queueing delay, head-of-line
blocking, and noisy-neighbor effects emerge naturally. It is a test double with
plausible dynamics, not a simulator of any real engine; numbers from it must
never be reported as engine results.

Run: tenantbench mockserve --port 8100 --batch-slots 8 --tpot-ms 20
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import time
from dataclasses import dataclass

from aiohttp import web


@dataclass(frozen=True)
class MockParams:
    batch_slots: int
    prefill_ms: float
    prefill_ms_per_token: float
    tpot_ms: float
    jitter_ms: float
    seed: int


def _estimate_tokens(prompt: str) -> int:
    return max(len(prompt) // 4, 1)


async def _completions(request: web.Request) -> web.StreamResponse:
    params: MockParams = request.app["params"]
    rng: random.Random = request.app["rng"]
    semaphore: asyncio.Semaphore = request.app["slots"]
    body = await request.json()
    if not body.get("stream"):
        return web.json_response(
            {"error": "tenantbench mockserve only supports stream=true"}, status=400
        )
    prompt_tokens = _estimate_tokens(body.get("prompt", ""))
    max_tokens = int(body.get("max_tokens", 16))

    response = web.StreamResponse(
        status=200,
        headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"},
    )
    await response.prepare(request)

    async with semaphore:
        # Pace by absolute deadlines, not per-iteration sleeps: on Windows the event
        # loop clock has ~15.6ms resolution and sub-tick relative sleeps collapse to
        # near zero, which would emit the whole stream in one burst.
        start = time.perf_counter()
        prefill_s = (params.prefill_ms + params.prefill_ms_per_token * prompt_tokens) / 1000.0
        deadline = start + prefill_s
        for i in range(max_tokens):
            jitter = rng.uniform(0, params.jitter_ms) / 1000.0
            deadline += params.tpot_ms / 1000.0 + jitter
            remaining = deadline - time.perf_counter()
            if remaining > 0:
                await asyncio.sleep(remaining)
            finish = "length" if i == max_tokens - 1 else None
            chunk = {
                "id": "mock",
                "object": "text_completion",
                "created": int(time.time()),
                "model": body.get("model", "mock"),
                "choices": [{"index": 0, "text": "tok ", "finish_reason": finish}],
            }
            await response.write(f"data: {json.dumps(chunk)}\n\n".encode())

    usage_chunk = {
        "id": "mock",
        "object": "text_completion",
        "choices": [],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": max_tokens,
            "total_tokens": prompt_tokens + max_tokens,
        },
    }
    await response.write(f"data: {json.dumps(usage_chunk)}\n\n".encode())
    await response.write(b"data: [DONE]\n\n")
    await response.write_eof()
    return response


async def _health(_request: web.Request) -> web.Response:
    return web.Response(text="ok")


def build_app(params: MockParams) -> web.Application:
    app = web.Application()
    app["params"] = params
    app["rng"] = random.Random(params.seed)
    app["slots"] = asyncio.Semaphore(params.batch_slots)
    app.router.add_post("/v1/completions", _completions)
    app.router.add_get("/health", _health)
    return app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mock OpenAI-compatible completions server.")
    parser.add_argument("--port", type=int, default=8100)
    parser.add_argument("--batch-slots", type=int, default=8)
    parser.add_argument("--prefill-ms", type=float, default=30.0)
    parser.add_argument("--prefill-ms-per-token", type=float, default=0.15)
    parser.add_argument("--tpot-ms", type=float, default=20.0)
    parser.add_argument("--jitter-ms", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    params = MockParams(
        batch_slots=args.batch_slots,
        prefill_ms=args.prefill_ms,
        prefill_ms_per_token=args.prefill_ms_per_token,
        tpot_ms=args.tpot_ms,
        jitter_ms=args.jitter_ms,
        seed=args.seed,
    )
    web.run_app(build_app(params), port=args.port, print=None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
