"""Metric math against hand-computed values."""

from __future__ import annotations

from typing import Any

import pytest

from tenantbench.config import ArrivalSpec, LengthDist, ScenarioSpec, SLOSpec, TenantSpec
from tenantbench.metrics import MetricsConfig, compute_summary, jain_index


def _scenario() -> ScenarioSpec:
    def tenant(name: str) -> TenantSpec:
        return TenantSpec(
            name=name,
            rate_fraction=0.5,
            arrival=ArrivalSpec(kind="poisson"),
            prompt_tokens=LengthDist(dist="constant", mean=100),
            output_tokens=LengthDist(dist="constant", mean=11),
            slo=SLOSpec(ttft_ms=1000, tpot_ms=100),
        )

    return ScenarioSpec(
        name="unit",
        description="",
        duration_s=100.0,
        warmup_s=10.0,
        cooldown_s=10.0,
        rho=1.0,
        tenants=(tenant("a"), tenant("b")),
    )


def _record(
    tenant: str,
    scheduled: float,
    ttft_ms: float | None,
    status: str = "ok",
    output_tokens: int = 11,
    lag_ms: float = 1.0,
    tpot_ms: float = 50.0,
) -> dict[str, Any]:
    sent = scheduled + lag_ms / 1000.0
    first = sent + ttft_ms / 1000.0 if ttft_ms is not None else None
    done = first + tpot_ms / 1000.0 * (output_tokens - 1) if first is not None else sent + 0.5
    return {
        "index": 0,
        "tenant": tenant,
        "worker_id": 0,
        "scheduled_at_s": scheduled,
        "sent_at_s": sent,
        "first_chunk_at_s": first if status == "ok" else None,
        "done_at_s": done,
        "target_prompt_tokens": 100,
        "target_output_tokens": output_tokens,
        "usage_prompt_tokens": 100 if status == "ok" else None,
        "usage_output_tokens": output_tokens if status == "ok" else None,
        "num_chunks": output_tokens if status == "ok" else 0,
        "status": status,
        "http_status": 200 if status == "ok" else 500,
        "finish_reason": "length" if status == "ok" else None,
        "error_detail": None,
    }


def _records() -> list[dict[str, Any]]:
    rows = []
    for i in range(8):
        rows.append(_record("a", 12.0 + i * 9.0, ttft_ms=500.0))
    rows.append(_record("a", 85.0, ttft_ms=2000.0))
    rows.append(_record("a", 88.0, ttft_ms=15000.0))
    rows.append(_record("a", 95.0, ttft_ms=500.0))
    for i in range(5):
        rows.append(_record("b", 15.0 + i * 12.0, ttft_ms=None, status="http_error"))
    return rows


def test_goodput_and_slo_attainment() -> None:
    summary = compute_summary(_records(), _scenario(), MetricsConfig(bootstrap_iters=10))
    a = summary["tenants"]["a"]
    assert a["issued"] == 10
    assert a["good"] == 8
    assert a["goodput_rps"] == pytest.approx(8 / 80.0)
    assert a["slo_attainment"] == pytest.approx(0.8)


def test_starvation_counts_only_extreme_ttft() -> None:
    summary = compute_summary(_records(), _scenario(), MetricsConfig(bootstrap_iters=10))
    assert summary["tenants"]["a"]["starved"] == 1


def test_errors_zero_out_service_and_jain_reflects_it() -> None:
    summary = compute_summary(_records(), _scenario(), MetricsConfig(bootstrap_iters=10))
    b = summary["tenants"]["b"]
    assert b["errors"] == {"http_error": 5}
    assert b["goodput_rps"] == 0.0
    assert summary["fairness"]["jain_service"] == pytest.approx(0.5)


def test_loadgen_lag_flags_run_invalid() -> None:
    rows = [_record("a", 12.0 + i * 9.0, ttft_ms=500.0, lag_ms=200.0) for i in range(8)]
    rows += [_record("b", 15.0 + i * 12.0, ttft_ms=500.0, lag_ms=200.0) for i in range(5)]
    summary = compute_summary(rows, _scenario(), MetricsConfig(bootstrap_iters=10))
    assert summary["loadgen"]["valid"] is False

    rows_ok = [_record("a", 12.0 + i * 9.0, ttft_ms=500.0) for i in range(8)]
    rows_ok += [_record("b", 15.0 + i * 12.0, ttft_ms=500.0) for i in range(5)]
    summary_ok = compute_summary(rows_ok, _scenario(), MetricsConfig(bootstrap_iters=10))
    assert summary_ok["loadgen"]["valid"] is True


def test_out_of_window_requests_excluded() -> None:
    summary = compute_summary(_records(), _scenario(), MetricsConfig(bootstrap_iters=10))
    assert summary["tenants"]["a"]["issued"] == 10
    assert summary["totals"]["issued"] == 15


def test_output_token_mismatch_detection() -> None:
    rows = _records()
    rows[0]["usage_output_tokens"] = 7
    summary = compute_summary(rows, _scenario(), MetricsConfig(bootstrap_iters=10))
    assert summary["validation"]["output_token_mismatch_frac"] == pytest.approx(1 / 16)


def test_jain_index_bounds() -> None:
    assert jain_index([1.0, 1.0, 1.0, 1.0]) == pytest.approx(1.0)
    assert jain_index([1.0, 0.0]) == pytest.approx(0.5)
    assert jain_index([]) is None
    assert jain_index([0.0, 0.0]) is None


def test_ttft_percentiles_match_numpy() -> None:
    summary = compute_summary(_records(), _scenario(), MetricsConfig(bootstrap_iters=10))
    ttft = summary["tenants"]["a"]["ttft_ms"]
    assert ttft["p50"] == pytest.approx(500.0)
    assert ttft["p99"] > 2000.0
