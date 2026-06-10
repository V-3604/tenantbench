"""Arrival process determinism and statistical sanity."""

from __future__ import annotations

import numpy as np

from tenantbench.arrivals import generate_arrivals, tenant_rng
from tenantbench.config import ArrivalSpec


def test_same_seed_gives_identical_arrivals() -> None:
    spec = ArrivalSpec(kind="poisson")
    a = generate_arrivals(spec, 5.0, 100.0, tenant_rng(42, 0, "arrivals"))
    b = generate_arrivals(spec, 5.0, 100.0, tenant_rng(42, 0, "arrivals"))
    assert a == b


def test_different_tenants_get_independent_streams() -> None:
    spec = ArrivalSpec(kind="poisson")
    a = generate_arrivals(spec, 5.0, 100.0, tenant_rng(42, 0, "arrivals"))
    b = generate_arrivals(spec, 5.0, 100.0, tenant_rng(42, 1, "arrivals"))
    assert a != b


def test_poisson_rate_within_tolerance() -> None:
    rate, duration = 8.0, 500.0
    arrivals = generate_arrivals(
        ArrivalSpec(kind="poisson"), rate, duration, tenant_rng(0, 0, "arrivals")
    )
    expected = rate * duration
    assert abs(len(arrivals) - expected) < 4 * np.sqrt(expected)


def test_arrivals_sorted_and_in_range() -> None:
    arrivals = generate_arrivals(
        ArrivalSpec(kind="poisson"), 10.0, 50.0, tenant_rng(7, 0, "arrivals")
    )
    assert arrivals == sorted(arrivals)
    assert all(0.0 <= t < 50.0 for t in arrivals)


def test_onoff_burst_multiplies_rate_inside_window() -> None:
    spec = ArrivalSpec(kind="onoff", burst_start_s=100.0, burst_end_s=200.0, burst_multiplier=5.0)
    arrivals = generate_arrivals(spec, 4.0, 300.0, tenant_rng(3, 0, "arrivals"))
    inside = sum(1 for t in arrivals if 100.0 <= t < 200.0)
    outside = sum(1 for t in arrivals if t < 100.0 or t >= 200.0)
    assert abs(inside - 2000) < 4 * np.sqrt(2000)
    assert abs(outside - 800) < 4 * np.sqrt(800)


def test_zero_rate_yields_no_arrivals() -> None:
    assert (
        generate_arrivals(ArrivalSpec(kind="poisson"), 0.0, 100.0, tenant_rng(0, 0, "arrivals"))
        == []
    )
