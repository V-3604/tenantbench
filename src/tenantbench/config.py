"""Configuration dataclasses and TOML loaders for scenarios and engines."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SLOSpec:
    """Per-request SLO. A request is 'good' iff it completes without error and meets both bounds."""

    ttft_ms: float
    tpot_ms: float


@dataclass(frozen=True)
class LengthDist:
    """Token-length distribution. 'lognormal' is parameterized by mean and cv of the raw lengths."""

    dist: str
    mean: float
    cv: float = 0.0
    min_tokens: int = 4
    max_tokens: int = 32768

    def __post_init__(self) -> None:
        if self.dist not in ("constant", "lognormal"):
            raise ValueError(
                f"LengthDist.dist must be 'constant' or 'lognormal', got {self.dist!r}"
            )
        if self.dist == "lognormal" and self.cv <= 0:
            raise ValueError(f"lognormal LengthDist requires cv > 0, got {self.cv}")
        if self.min_tokens > self.max_tokens:
            raise ValueError(f"min_tokens {self.min_tokens} > max_tokens {self.max_tokens}")


@dataclass(frozen=True)
class ArrivalSpec:
    """Arrival process for one tenant.

    'poisson': stationary Poisson at the tenant's rate.
    'onoff': Poisson at base rate, multiplied by burst_multiplier inside [burst_start_s, burst_end_s).
    """

    kind: str
    burst_start_s: float = 0.0
    burst_end_s: float = 0.0
    burst_multiplier: float = 1.0

    def __post_init__(self) -> None:
        if self.kind not in ("poisson", "onoff"):
            raise ValueError(f"ArrivalSpec.kind must be 'poisson' or 'onoff', got {self.kind!r}")
        if self.kind == "onoff":
            if self.burst_end_s <= self.burst_start_s:
                raise ValueError("onoff arrival requires burst_end_s > burst_start_s")
            if self.burst_multiplier <= 0:
                raise ValueError("onoff arrival requires burst_multiplier > 0")


@dataclass(frozen=True)
class TenantSpec:
    name: str
    rate_fraction: float
    arrival: ArrivalSpec
    prompt_tokens: LengthDist
    output_tokens: LengthDist
    slo: SLOSpec
    priority: str | None = None
    bust_prefix: bool = True
    weight: float = 1.0

    def __post_init__(self) -> None:
        if self.rate_fraction <= 0:
            raise ValueError(f"tenant {self.name!r}: rate_fraction must be > 0")
        if self.priority is not None and self.priority not in ("high", "low"):
            raise ValueError(f"tenant {self.name!r}: priority must be 'high', 'low', or absent")


@dataclass(frozen=True)
class ScenarioSpec:
    name: str
    description: str
    duration_s: float
    warmup_s: float
    cooldown_s: float
    rho: float
    tenants: tuple[TenantSpec, ...]

    def __post_init__(self) -> None:
        if not self.tenants:
            raise ValueError(f"scenario {self.name!r} defines no tenants")
        if self.warmup_s + self.cooldown_s >= self.duration_s:
            raise ValueError(f"scenario {self.name!r}: warmup + cooldown >= duration")
        total = sum(t.rate_fraction for t in self.tenants)
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"scenario {self.name!r}: tenant rate_fractions sum to {total:.4f}, expected 1.0"
            )
        names = [t.name for t in self.tenants]
        if len(names) != len(set(names)):
            raise ValueError(f"scenario {self.name!r}: duplicate tenant names")

    @property
    def measure_window(self) -> tuple[float, float]:
        return (self.warmup_s, self.duration_s - self.cooldown_s)


_BACKENDS = ("openai_completions", "openai_chat", "gemini", "bedrock")


@dataclass(frozen=True)
class EngineSpec:
    name: str
    kind: str
    base_url: str
    backend: str = ""
    completions_path: str = "/v1/completions"
    health_path: str = "/health"
    metrics_path: str | None = None
    priority_field: str | None = None
    priority_values: dict[str, int] = field(default_factory=dict)
    launch_cmd: str | None = None
    extra_body: dict[str, Any] = field(default_factory=dict)
    scrape_metrics: tuple[str, ...] = ()
    region: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in ("vllm", "sglang", "mock", "openai", "bedrock", "gemini"):
            raise ValueError(
                f"EngineSpec.kind must be vllm|sglang|mock|openai|bedrock|gemini, got {self.kind!r}"
            )
        if self.backend and self.backend not in _BACKENDS:
            raise ValueError(
                f"EngineSpec.backend must be one of {_BACKENDS} or empty, got {self.backend!r}"
            )
        if self.priority_field is not None:
            missing = {"high", "low"} - set(self.priority_values)
            if missing:
                raise ValueError(f"engine {self.name!r}: priority_values missing {sorted(missing)}")

    def priority_value(self, priority: str | None) -> int | None:
        if priority is None or self.priority_field is None:
            return None
        return self.priority_values[priority]


def _length_dist(raw: dict[str, Any], where: str) -> LengthDist:
    try:
        return LengthDist(
            dist=raw.get("dist", "lognormal"),
            mean=float(raw["mean"]),
            cv=float(raw.get("cv", 0.0)),
            min_tokens=int(raw.get("min_tokens", 4)),
            max_tokens=int(raw.get("max_tokens", 32768)),
        )
    except KeyError as exc:
        raise ValueError(f"{where}: missing length field {exc}") from exc


def _arrival(raw: dict[str, Any], where: str) -> ArrivalSpec:
    return ArrivalSpec(
        kind=raw.get("kind", "poisson"),
        burst_start_s=float(raw.get("burst_start_s", 0.0)),
        burst_end_s=float(raw.get("burst_end_s", 0.0)),
        burst_multiplier=float(raw.get("burst_multiplier", 1.0)),
    )


def load_scenario(path: Path) -> ScenarioSpec:
    """Parse a scenario TOML file. Raises ValueError with the offending field on bad input."""
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    try:
        meta = raw["scenario"]
        tenants_raw = raw["tenant"]
    except KeyError as exc:
        raise ValueError(f"{path}: missing required table {exc}") from exc

    tenants = []
    for t in tenants_raw:
        where = f"{path}:tenant.{t.get('name', '?')}"
        tenants.append(
            TenantSpec(
                name=t["name"],
                rate_fraction=float(t["rate_fraction"]),
                arrival=_arrival(t.get("arrival", {}), where),
                prompt_tokens=_length_dist(t["prompt_tokens"], where),
                output_tokens=_length_dist(t["output_tokens"], where),
                slo=SLOSpec(ttft_ms=float(t["slo"]["ttft_ms"]), tpot_ms=float(t["slo"]["tpot_ms"])),
                priority=t.get("priority"),
                bust_prefix=bool(t.get("bust_prefix", True)),
                weight=float(t.get("weight", 1.0)),
            )
        )

    return ScenarioSpec(
        name=meta["name"],
        description=meta.get("description", ""),
        duration_s=float(meta["duration_s"]),
        warmup_s=float(meta.get("warmup_s", 60.0)),
        cooldown_s=float(meta.get("cooldown_s", 30.0)),
        rho=float(meta.get("rho", 0.8)),
        tenants=tuple(tenants),
    )


def load_engine(path: Path) -> EngineSpec:
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    try:
        e = raw["engine"]
    except KeyError as exc:
        raise ValueError(f"{path}: missing required table {exc}") from exc
    return EngineSpec(
        name=e["name"],
        kind=e["kind"],
        base_url=e["base_url"].rstrip("/"),
        backend=e.get("backend", ""),
        completions_path=e.get("completions_path", "/v1/completions"),
        health_path=e.get("health_path", "/health"),
        metrics_path=e.get("metrics_path"),
        priority_field=e.get("priority_field"),
        priority_values={k: int(v) for k, v in e.get("priority_values", {}).items()},
        launch_cmd=e.get("launch_cmd"),
        extra_body=e.get("extra_body", {}),
        scrape_metrics=tuple(e.get("scrape_metrics", ())),
        region=e.get("region"),
    )
