"""Single-tenant capacity probe.

Scenarios express load as rho (utilization relative to sustainable capacity), so
results are comparable across engines and configs. This probe finds the highest
offered rate the engine sustains in steady state for a reference workload, by a
geometric rate sweep with an explicit stability check per step.

Stability at a given offered rate means, over the probe window:
- completed/issued >= 0.95 and no errors,
- p99 TTFT in the second half <= 1.5x the first half (no queue blow-up),
- loadgen schedule lag within bounds (the client kept up).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tenantbench.config import (
    ArrivalSpec,
    EngineSpec,
    LengthDist,
    ScenarioSpec,
    SLOSpec,
    TenantSpec,
)
from tenantbench.loadgen import run_loadgen
from tenantbench.metrics import MetricsConfig, derive
from tenantbench.schedule import build_schedule
from tenantbench.workload import TokenizerLike


@dataclass(frozen=True)
class ProbeResult:
    offered_rps: float
    completed_frac: float
    error_count: int
    ttft_p99_first_half_ms: float | None
    ttft_p99_second_half_ms: float | None
    lag_p99_ms: float | None
    stable: bool


def _probe_scenario(
    duration_s: float, warmup_s: float, prompt_tokens: int, output_tokens: int
) -> ScenarioSpec:
    tenant = TenantSpec(
        name="probe",
        rate_fraction=1.0,
        arrival=ArrivalSpec(kind="poisson"),
        prompt_tokens=LengthDist(dist="constant", mean=prompt_tokens),
        output_tokens=LengthDist(dist="constant", mean=output_tokens),
        slo=SLOSpec(ttft_ms=1e9, tpot_ms=1e9),
    )
    return ScenarioSpec(
        name="capacity_probe",
        description="single-tenant capacity probe",
        duration_s=duration_s,
        warmup_s=warmup_s,
        cooldown_s=5.0,
        rho=1.0,
        tenants=(tenant,),
    )


def _evaluate(records: list[dict], scenario: ScenarioSpec, offered_rps: float) -> ProbeResult:
    cfg = MetricsConfig()
    rows = derive(records, {t.name: t for t in scenario.tenants}, cfg)
    win_start, win_end = scenario.measure_window
    in_window = [r for r in rows if win_start <= r.scheduled_at_s < win_end]
    ok = [r for r in in_window if r.status == "ok"]
    mid = (win_start + win_end) / 2.0
    first = [r.ttft_ms for r in ok if r.scheduled_at_s < mid and r.ttft_ms is not None]
    second = [r.ttft_ms for r in ok if r.scheduled_at_s >= mid and r.ttft_ms is not None]
    lags = [r.lag_ms for r in in_window if r.lag_ms is not None]

    p99_first = float(np.percentile(first, 99)) if first else None
    p99_second = float(np.percentile(second, 99)) if second else None
    lag_p99 = float(np.percentile(lags, 99)) if lags else None
    completed_frac = len(ok) / len(in_window) if in_window else 0.0
    errors = sum(1 for r in in_window if r.status != "ok")

    stable = (
        completed_frac >= 0.95
        and errors == 0
        and p99_first is not None
        and p99_second is not None
        and p99_second <= 1.5 * p99_first
        and lag_p99 is not None
        and lag_p99 <= cfg.lag_p99_max_ms
    )
    return ProbeResult(
        offered_rps=offered_rps,
        completed_frac=completed_frac,
        error_count=errors,
        ttft_p99_first_half_ms=p99_first,
        ttft_p99_second_half_ms=p99_second,
        lag_p99_ms=lag_p99,
        stable=stable,
    )


def probe_capacity(
    engine: EngineSpec,
    model_id: str,
    tokenizer: TokenizerLike,
    out_dir: Path,
    start_rps: float = 0.5,
    growth: float = 1.4,
    max_steps: int = 12,
    duration_s: float = 75.0,
    warmup_s: float = 15.0,
    prompt_tokens: int = 512,
    output_tokens: int = 128,
    seed: int = 0,
    workers: int = 4,
    safety_factor: float = 0.95,
) -> dict:
    """Sweep offered rate geometrically; capacity = last stable rate * safety_factor."""
    results: list[ProbeResult] = []
    rate = start_rps
    last_stable: float | None = None
    for step in range(max_steps):
        scenario = _probe_scenario(duration_s, warmup_s, prompt_tokens, output_tokens)
        requests = build_schedule(scenario, rate, seed + step, tokenizer)
        step_dir = out_dir / f"probe_step{step}_rps{rate:.2f}"
        merged = run_loadgen(
            requests=requests,
            engine=engine,
            model_id=model_id,
            workers=workers,
            request_timeout_s=300.0,
            max_connections=0,
            out_dir=step_dir,
            duration_s=duration_s,
        )
        with open(merged, encoding="utf-8") as f:
            records = [json.loads(line) for line in f]
        result = _evaluate(records, scenario, rate)
        results.append(result)
        print(
            f"probe step {step}: offered={rate:.2f} rps stable={result.stable} "
            f"completed={result.completed_frac:.2%} ttft_p99 {result.ttft_p99_first_half_ms} -> "
            f"{result.ttft_p99_second_half_ms} ms"
        )
        if result.stable:
            last_stable = rate
            rate *= growth
        else:
            break

    if last_stable is None:
        raise RuntimeError(
            f"engine unstable even at {start_rps} rps; lower --start-rps or check the server"
        )
    capacity = last_stable * safety_factor
    report = {
        "capacity_rps": capacity,
        "last_stable_rps": last_stable,
        "safety_factor": safety_factor,
        "probe_workload": {"prompt_tokens": prompt_tokens, "output_tokens": output_tokens},
        "steps": [vars(r) for r in results],
    }
    out_path = out_dir / "capacity.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"capacity: {capacity:.2f} rps (written to {out_path})")
    return report
