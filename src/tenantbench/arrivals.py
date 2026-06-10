"""Seeded arrival-time generation for tenant request streams.

All schedules are generated in the parent process before workers start, so the
realized arrival process is identical regardless of worker count.
"""

from __future__ import annotations

import numpy as np

from tenantbench.config import ArrivalSpec


def _poisson_segment(
    rng: np.random.Generator, start_s: float, end_s: float, rate_rps: float
) -> list[float]:
    """Homogeneous Poisson arrivals in [start_s, end_s) via exponential inter-arrival times."""
    if rate_rps <= 0 or end_s <= start_s:
        return []
    times: list[float] = []
    t = start_s
    while True:
        t += rng.exponential(1.0 / rate_rps)
        if t >= end_s:
            return times
        times.append(t)


def generate_arrivals(
    spec: ArrivalSpec, base_rate_rps: float, duration_s: float, rng: np.random.Generator
) -> list[float]:
    """Arrival timestamps (seconds, ascending) in [0, duration_s).

    For 'onoff', base_rate_rps applies outside the burst window and
    base_rate_rps * burst_multiplier inside it (piecewise-homogeneous Poisson).
    """
    if spec.kind == "poisson":
        return _poisson_segment(rng, 0.0, duration_s, base_rate_rps)

    burst_start = min(spec.burst_start_s, duration_s)
    burst_end = min(spec.burst_end_s, duration_s)
    times = _poisson_segment(rng, 0.0, burst_start, base_rate_rps)
    times += _poisson_segment(rng, burst_start, burst_end, base_rate_rps * spec.burst_multiplier)
    times += _poisson_segment(rng, burst_end, duration_s, base_rate_rps)
    return times


def tenant_rng(run_seed: int, tenant_index: int, stream: str) -> np.random.Generator:
    """Independent, reproducible RNG stream per (run, tenant, purpose)."""
    stream_key = {"arrivals": 0, "prompt_len": 1, "output_len": 2, "corpus": 3}[stream]
    seq = np.random.SeedSequence(entropy=run_seed, spawn_key=(tenant_index, stream_key))
    return np.random.Generator(np.random.PCG64(seq))
