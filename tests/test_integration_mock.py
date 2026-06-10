"""End-to-end: multi-process loadgen against the mock engine, no GPU required."""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from tenantbench.config import (
    ArrivalSpec,
    EngineSpec,
    LengthDist,
    ScenarioSpec,
    SLOSpec,
    TenantSpec,
)
from tenantbench.loadgen import run_loadgen
from tenantbench.metrics import MetricsConfig, compute_summary
from tenantbench.schedule import build_schedule
from tenantbench.workload import WhitespaceTokenizer


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_health(port: int, timeout_s: float = 30.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, ConnectionError, OSError):
            time.sleep(0.3)
    raise TimeoutError(f"mockserve did not become healthy on port {port}")


def _scenario() -> ScenarioSpec:
    def tenant(name: str) -> TenantSpec:
        return TenantSpec(
            name=name,
            rate_fraction=0.5,
            arrival=ArrivalSpec(kind="poisson"),
            prompt_tokens=LengthDist(dist="constant", mean=64),
            output_tokens=LengthDist(dist="constant", mean=8),
            slo=SLOSpec(ttft_ms=5000, tpot_ms=500),
        )

    return ScenarioSpec(
        name="mock_e2e",
        description="integration test",
        duration_s=6.0,
        warmup_s=1.0,
        cooldown_s=1.0,
        rho=1.0,
        tenants=(tenant("alpha"), tenant("beta")),
    )


@pytest.mark.integration
def test_loadgen_against_mockserve(tmp_path: Path) -> None:
    port = _free_port()
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "tenantbench.mockserve",
            "--port",
            str(port),
            "--batch-slots",
            "4",
            "--prefill-ms",
            "20",
            "--prefill-ms-per-token",
            "0",
            "--tpot-ms",
            "5",
            "--jitter-ms",
            "0",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        _wait_health(port)
        scenario = _scenario()
        engine = EngineSpec(name="mock", kind="mock", base_url=f"http://127.0.0.1:{port}")
        requests = build_schedule(scenario, total_rps=6.0, seed=0, tokenizer=WhitespaceTokenizer())
        assert len(requests) > 10

        merged = run_loadgen(
            requests=requests,
            engine=engine,
            model_id="mock-model",
            workers=2,
            request_timeout_s=30.0,
            max_connections=0,
            out_dir=tmp_path,
            duration_s=scenario.duration_s,
        )
        with open(merged, encoding="utf-8") as f:
            records = [json.loads(line) for line in f]

        assert len(records) == len(requests)
        statuses = {r["status"] for r in records}
        assert statuses == {"ok"}, f"unexpected statuses: {statuses}"
        assert all(r["usage_output_tokens"] == r["target_output_tokens"] for r in records)
        assert all(r["first_chunk_at_s"] > r["sent_at_s"] for r in records)

        summary = compute_summary(records, scenario, MetricsConfig(bootstrap_iters=10))
        assert summary["loadgen"]["valid"], summary["loadgen"]
        assert summary["totals"]["errors"] == 0
        assert summary["validation"]["output_token_mismatch_frac"] == 0.0
        for name in ("alpha", "beta"):
            assert summary["tenants"][name]["issued"] > 0
            assert summary["tenants"][name]["ttft_ms"]["p50"] >= 20.0
            # Regression guard for the Windows clock-resolution pacing bug: with the
            # mock at 5 ms/token, a collapsed stream reads ~0 and a healthy one ~5.
            tpot_p50 = summary["tenants"][name]["tpot_ms"]["p50"]
            assert 2.0 <= tpot_p50 <= 60.0, f"{name} tpot_p50={tpot_p50}"
    finally:
        proc.terminate()
        proc.wait(timeout=10)
