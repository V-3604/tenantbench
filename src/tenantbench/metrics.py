"""Per-tenant and run-level metric computation from raw request records.

Definitions:
- TTFT: first streamed token timestamp minus client send timestamp.
- TPOT: (completion - first token) / (output_tokens - 1).
- Good request: completed with HTTP 200 and met the tenant's TTFT and TPOT SLOs.
- Goodput: good requests per second over the measurement window.
- Service: w_in * prompt_tokens + w_out * output_tokens (VTC-style token-weighted
  service; default weights 1 and 2 follow the fairness-in-serving convention that
  decode tokens cost more than prefill tokens).
- Jain index over per-tenant weighted service rates: (sum x)^2 / (n * sum x^2);
  1.0 is perfectly fair, 1/n is maximally unfair.
- Schedule lag: client send timestamp minus scheduled timestamp. This is the
  loadgen-health invariant: if lag is high the client, not the server, is the
  bottleneck and the run is flagged invalid.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from tenantbench.config import ScenarioSpec, TenantSpec


@dataclass(frozen=True)
class MetricsConfig:
    service_weight_input: float = 1.0
    service_weight_output: float = 2.0
    starvation_ttft_multiplier: float = 10.0
    lag_p99_max_ms: float = 50.0
    fairness_window_s: float = 10.0
    bootstrap_iters: int = 1000
    bootstrap_seed: int = 0


@dataclass
class DerivedRequest:
    tenant: str
    scheduled_at_s: float
    done_at_s: float | None
    ttft_ms: float | None
    tpot_ms: float | None
    e2e_ms: float | None
    lag_ms: float | None
    prompt_tokens: int
    output_tokens: int
    status: str
    good: bool
    starved: bool


def derive(
    records: list[dict[str, Any]], tenants: dict[str, TenantSpec], cfg: MetricsConfig
) -> list[DerivedRequest]:
    derived: list[DerivedRequest] = []
    for r in records:
        tenant = tenants[r["tenant"]]
        sent = r["sent_at_s"]
        first = r["first_chunk_at_s"]
        done = r["done_at_s"]
        output_tokens = r["usage_output_tokens"] or r["num_chunks"]
        prompt_tokens = r["usage_prompt_tokens"] or r["target_prompt_tokens"]
        ttft_ms = (first - sent) * 1000.0 if (first is not None and sent is not None) else None
        tpot_ms = (
            (done - first) / (output_tokens - 1) * 1000.0
            if (done is not None and first is not None and output_tokens > 1)
            else None
        )
        e2e_ms = (done - sent) * 1000.0 if (done is not None and sent is not None) else None
        lag_ms = (sent - r["scheduled_at_s"]) * 1000.0 if sent is not None else None
        ok = r["status"] == "ok" and ttft_ms is not None
        good = (
            ok
            and ttft_ms <= tenant.slo.ttft_ms
            and (tpot_ms is None or tpot_ms <= tenant.slo.tpot_ms)
        )
        starved = (
            ttft_ms is not None and ttft_ms > cfg.starvation_ttft_multiplier * tenant.slo.ttft_ms
        )
        derived.append(
            DerivedRequest(
                tenant=tenant.name,
                scheduled_at_s=r["scheduled_at_s"],
                done_at_s=done,
                ttft_ms=ttft_ms,
                tpot_ms=tpot_ms,
                e2e_ms=e2e_ms,
                lag_ms=lag_ms,
                prompt_tokens=prompt_tokens,
                output_tokens=output_tokens,
                status=r["status"],
                good=good,
                starved=starved,
            )
        )
    return derived


def _percentiles(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    arr = np.asarray(values, dtype=np.float64)
    p50, p90, p99 = np.percentile(arr, [50, 90, 99])
    return {"mean": float(arr.mean()), "p50": float(p50), "p90": float(p90), "p99": float(p99)}


def _service(rows: list[DerivedRequest], cfg: MetricsConfig) -> float:
    return float(
        sum(
            cfg.service_weight_input * r.prompt_tokens + cfg.service_weight_output * r.output_tokens
            for r in rows
            if r.status == "ok"
        )
    )


def jain_index(values: list[float]) -> float | None:
    if not values or all(v == 0 for v in values):
        return None
    arr = np.asarray(values, dtype=np.float64)
    return float(arr.sum() ** 2 / (len(arr) * (arr**2).sum()))


def _bootstrap_ci(
    values: list[float], stat: str, iters: int, rng: np.random.Generator
) -> list[float] | None:
    """Percentile-bootstrap 95% CI. IID resampling; see DESIGN_NOTES for the autocorrelation caveat."""
    if len(values) < 10:
        return None
    arr = np.asarray(values, dtype=np.float64)
    samples = rng.choice(arr, size=(iters, len(arr)), replace=True)
    if stat == "p99":
        stats = np.percentile(samples, 99, axis=1)
    elif stat == "mean":
        stats = samples.mean(axis=1)
    else:
        raise ValueError(f"unknown bootstrap stat {stat!r}")
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return [float(lo), float(hi)]


def fairness_windows(
    rows: list[DerivedRequest],
    tenant_names: list[str],
    window: tuple[float, float],
    cfg: MetricsConfig,
) -> list[float]:
    """Jain index per fixed time window, service attributed at request completion time."""
    start, end = window
    edges = np.arange(start, end + cfg.fairness_window_s, cfg.fairness_window_s)
    indices: list[float] = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        per_tenant = []
        for name in tenant_names:
            bucket = [
                r
                for r in rows
                if r.tenant == name and r.done_at_s is not None and lo <= r.done_at_s < hi
            ]
            per_tenant.append(_service(bucket, cfg))
        j = jain_index(per_tenant)
        if j is not None:
            indices.append(j)
    return indices


def compute_summary(
    records: list[dict[str, Any]], scenario: ScenarioSpec, cfg: MetricsConfig
) -> dict[str, Any]:
    tenants = {t.name: t for t in scenario.tenants}
    rows = derive(records, tenants, cfg)
    win_start, win_end = scenario.measure_window
    window_len = win_end - win_start
    in_window = [r for r in rows if win_start <= r.scheduled_at_s < win_end]

    rng = np.random.Generator(np.random.PCG64(cfg.bootstrap_seed))
    tenant_summaries: dict[str, Any] = {}
    service_rates: list[float] = []
    weights: list[float] = []
    for tenant in scenario.tenants:
        t_rows = [r for r in in_window if r.tenant == tenant.name]
        ok_rows = [r for r in t_rows if r.status == "ok"]
        good = sum(1 for r in t_rows if r.good)
        ttfts = [r.ttft_ms for r in ok_rows if r.ttft_ms is not None]
        tpots = [r.tpot_ms for r in ok_rows if r.tpot_ms is not None]
        e2es = [r.e2e_ms for r in ok_rows if r.e2e_ms is not None]
        errors: dict[str, int] = {}
        for r in t_rows:
            if r.status != "ok":
                errors[r.status] = errors.get(r.status, 0) + 1
        service_rate = _service(t_rows, cfg) / window_len
        service_rates.append(service_rate)
        weights.append(tenant.weight)
        tenant_summaries[tenant.name] = {
            "issued": len(t_rows),
            "completed": len(ok_rows),
            "errors": errors,
            "good": good,
            "goodput_rps": good / window_len,
            "slo_attainment": good / len(t_rows) if t_rows else None,
            "ttft_ms": _percentiles(ttfts),
            "ttft_p99_ci95": _bootstrap_ci(ttfts, "p99", cfg.bootstrap_iters, rng),
            "tpot_ms": _percentiles(tpots),
            "e2e_ms": _percentiles(e2es),
            "max_ttft_ms": max(ttfts) if ttfts else None,
            "starved": sum(1 for r in t_rows if r.starved),
            "starvation_frac": (
                (sum(1 for r in t_rows if r.starved) / len(t_rows)) if t_rows else None
            ),
            "service_token_rate": service_rate,
        }

    lag = [r.lag_ms for r in rows if r.lag_ms is not None]
    lag_pcts = _percentiles(lag)
    lag_ok = lag_pcts is not None and lag_pcts["p99"] <= cfg.lag_p99_max_ms

    normalized = [s / w for s, w in zip(service_rates, weights, strict=True)]
    windows = fairness_windows(
        in_window, [t.name for t in scenario.tenants], scenario.measure_window, cfg
    )

    mismatched = [
        r
        for r in records
        if r["status"] == "ok"
        and r["usage_output_tokens"] is not None
        and r["usage_output_tokens"] != r["target_output_tokens"]
    ]

    return {
        "scenario": scenario.name,
        "window_s": [win_start, win_end],
        "tenants": tenant_summaries,
        "fairness": {
            "jain_service": jain_index(normalized),
            "jain_windowed_min": min(windows) if windows else None,
            "jain_windowed_p50": float(np.median(windows)) if windows else None,
            "jain_windowed_series": windows,
            "max_min_service_ratio": (
                (max(normalized) / min(normalized)) if normalized and min(normalized) > 0 else None
            ),
        },
        "loadgen": {
            "schedule_lag_ms": lag_pcts,
            "valid": lag_ok,
            "lag_threshold_ms": cfg.lag_p99_max_ms,
        },
        "validation": {
            "output_token_mismatch_frac": len(mismatched) / len(records) if records else None,
        },
        "totals": {
            "issued": len(in_window),
            "good": sum(1 for r in in_window if r.good),
            "goodput_rps": sum(1 for r in in_window if r.good) / window_len,
            "errors": sum(1 for r in in_window if r.status != "ok"),
        },
    }
