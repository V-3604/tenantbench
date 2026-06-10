"""Turn run directories into a markdown report, degradation ratios, and plots."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Run:
    path: Path
    summary: dict
    config: dict

    @property
    def label(self) -> str:
        return (
            f"{self.summary['scenario']}/{self.config['engine']['name']}/seed{self.summary['seed']}"
        )


def load_run(run_dir: Path) -> Run:
    summary_path = run_dir / "summary.json"
    config_path = run_dir / "config.json"
    if not summary_path.exists():
        raise FileNotFoundError(
            f"{summary_path} not found. Pass a run directory produced by `tenantbench run`."
        )
    return Run(
        path=run_dir,
        summary=json.loads(summary_path.read_text(encoding="utf-8")),
        config=json.loads(config_path.read_text(encoding="utf-8")),
    )


def _fmt(value: float | None, pattern: str = "{:.0f}") -> str:
    return pattern.format(value) if value is not None else "-"


def _tenant_table(summary: dict) -> str:
    lines = [
        "| tenant | issued | goodput (rps) | SLO attainment | TTFT p50 (ms) | TTFT p99 (ms) | TPOT p50 (ms) | starved | errors |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, t in summary["tenants"].items():
        ttft = t["ttft_ms"] or {}
        tpot = t["tpot_ms"] or {}
        ci = t.get("ttft_p99_ci95")
        p99 = _fmt(ttft.get("p99"))
        if ci:
            p99 = f"{p99} [{ci[0]:.0f}, {ci[1]:.0f}]"
        lines.append(
            f"| {name} | {t['issued']} | {t['goodput_rps']:.3f} | "
            f"{_fmt(t['slo_attainment'], '{:.1%}')} | {_fmt(ttft.get('p50'))} | {p99} | "
            f"{_fmt(tpot.get('p50'), '{:.1f}')} | {t['starved']} | {sum(t['errors'].values())} |"
        )
    return "\n".join(lines)


def _degradation_table(run: Run, baseline: Run) -> str:
    lines = [
        "| tenant | TTFT p99 ratio | goodput ratio | SLO attainment delta |",
        "|---|---|---|---|",
    ]
    for name, t in run.summary["tenants"].items():
        base = baseline.summary["tenants"].get(name)
        if base is None:
            continue
        ttft_ratio = (
            t["ttft_ms"]["p99"] / base["ttft_ms"]["p99"]
            if t["ttft_ms"] and base["ttft_ms"] and base["ttft_ms"]["p99"] > 0
            else None
        )
        goodput_ratio = t["goodput_rps"] / base["goodput_rps"] if base["goodput_rps"] > 0 else None
        slo_delta = (
            t["slo_attainment"] - base["slo_attainment"]
            if t["slo_attainment"] is not None and base["slo_attainment"] is not None
            else None
        )
        lines.append(
            f"| {name} | {_fmt(ttft_ratio, '{:.2f}x')} | {_fmt(goodput_ratio, '{:.2f}x')} | "
            f"{_fmt(slo_delta, '{:+.1%}')} |"
        )
    return "\n".join(lines)


def _plot_run(run: Run, out_dir: Path) -> list[Path]:
    try:
        import matplotlib
    except ImportError as exc:
        raise SystemExit(
            "matplotlib is required for --plots. Install with: pip install tenantbench[plots]"
        ) from exc
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    records_path = run.path / "records.jsonl"
    if not records_path.exists():
        raise FileNotFoundError(f"{records_path} missing; cannot plot TTFT timeline")
    with open(records_path, encoding="utf-8") as f:
        records = [json.loads(line) for line in f]

    written: list[Path] = []
    fig, ax = plt.subplots(figsize=(10, 4.5))
    tenants = sorted({r["tenant"] for r in records})
    for tenant in tenants:
        xs = [
            r["scheduled_at_s"]
            for r in records
            if r["tenant"] == tenant and r["first_chunk_at_s"] is not None
        ]
        ys = [
            (r["first_chunk_at_s"] - r["sent_at_s"]) * 1000.0
            for r in records
            if r["tenant"] == tenant and r["first_chunk_at_s"] is not None
        ]
        ax.scatter(xs, ys, s=4, alpha=0.5, label=tenant)
    ax.set_xlabel("scheduled time (s)")
    ax.set_ylabel("TTFT (ms)")
    ax.set_yscale("log")
    ax.set_title(f"TTFT timeline: {run.label}")
    ax.legend(markerscale=3)
    ttft_path = out_dir / f"{run.path.name}_ttft_timeline.png"
    fig.savefig(ttft_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    written.append(ttft_path)

    series = run.summary["fairness"].get("jain_windowed_series") or []
    if series:
        fig, ax = plt.subplots(figsize=(10, 3))
        window_s = run.config["metrics_config"]["fairness_window_s"]
        start = run.summary["window_s"][0]
        xs = [start + (i + 0.5) * window_s for i in range(len(series))]
        ax.plot(xs, series)
        ax.set_xlabel("time (s)")
        ax.set_ylabel("Jain index")
        ax.set_ylim(0, 1.05)
        ax.set_title(f"Windowed fairness: {run.label}")
        jain_path = out_dir / f"{run.path.name}_jain.png"
        fig.savefig(jain_path, dpi=130, bbox_inches="tight")
        plt.close(fig)
        written.append(jain_path)
    return written


def write_report(run_dirs: list[Path], baseline: Path | None, out_path: Path, plots: bool) -> None:
    runs = [load_run(d) for d in run_dirs]
    baseline_run = load_run(baseline) if baseline is not None else None
    out_path.parent.mkdir(parents=True, exist_ok=True)

    parts: list[str] = ["# tenantbench report\n"]
    for run in runs:
        fairness = run.summary["fairness"]
        loadgen = run.summary["loadgen"]
        parts.append(f"## {run.label}\n")
        parts.append(
            f"engine `{run.config['engine']['name']}`, model `{run.config['model']}`, "
            f"total offered {run.summary['total_rps_configured']:.2f} rps, "
            f"window {run.summary['window_s'][0]:.0f}-{run.summary['window_s'][1]:.0f}s\n"
        )
        if not loadgen["valid"]:
            parts.append(
                f"**INVALID RUN: loadgen schedule lag p99 = "
                f"{loadgen['schedule_lag_ms']['p99']:.0f}ms exceeded "
                f"{loadgen['lag_threshold_ms']}ms.** Client-side bias; rerun with more workers.\n"
            )
        parts.append(_tenant_table(run.summary) + "\n")
        parts.append(
            f"Fairness: Jain={_fmt(fairness['jain_service'], '{:.3f}')} "
            f"(windowed min {_fmt(fairness['jain_windowed_min'], '{:.3f}')}, "
            f"p50 {_fmt(fairness['jain_windowed_p50'], '{:.3f}')}), "
            f"max/min service ratio {_fmt(fairness['max_min_service_ratio'], '{:.2f}')}\n"
        )
        if baseline_run is not None and baseline_run.path != run.path:
            parts.append(f"### Degradation vs baseline {baseline_run.label}\n")
            parts.append(_degradation_table(run, baseline_run) + "\n")
        if plots:
            for img in _plot_run(run, out_path.parent):
                parts.append(f"![{img.stem}]({img.name})\n")

    out_path.write_text("\n".join(parts), encoding="utf-8")
    print(f"report written to {out_path}")
