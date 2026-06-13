"""tenantbench command line interface.

Subcommands:
  run        Execute a scenario against an engine and write a results directory.
  probe      Find sustainable single-tenant capacity (rps) for an engine config.
  analyze    Turn one or more results directories into a markdown report and plots.
  mockserve  Start the GPU-free mock engine for demos and tests.

Examples:
  tenantbench mockserve --port 8100 &
  tenantbench run --scenario configs/scenarios/noisy_neighbor.toml \
      --engine configs/engines/mock.toml --tokenizer whitespace --total-rps 6 --limit 200
  tenantbench analyze --run results/noisy_neighbor/mock/* --out report.md
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

from tenantbench import __version__
from tenantbench.config import ScenarioSpec, load_engine, load_scenario
from tenantbench.engines import MetricsScraper, wait_healthy
from tenantbench.envinfo import collect
from tenantbench.loadgen import run_loadgen
from tenantbench.metrics import MetricsConfig, compute_summary
from tenantbench.schedule import build_schedule, schedule_summary
from tenantbench.workload import HFTokenizer, TokenizerLike, WhitespaceTokenizer


def _load_tokenizer(name: str) -> TokenizerLike:
    if name == "whitespace":
        return WhitespaceTokenizer()
    return HFTokenizer.from_hub(name)


def _resolve_total_rps(args: argparse.Namespace, scenario: ScenarioSpec) -> float:
    if args.total_rps is not None:
        return args.total_rps
    if args.capacity_rps is not None:
        return args.capacity_rps * scenario.rho
    if args.capacity_file is not None:
        capacity = json.loads(Path(args.capacity_file).read_text(encoding="utf-8"))
        return capacity["capacity_rps"] * scenario.rho
    raise SystemExit(
        "No load level given. Pass --total-rps, or --capacity-rps / --capacity-file "
        "(run `tenantbench probe` first to measure capacity)."
    )


def _print_run_estimate(scenario: ScenarioSpec, summary: dict, total_rps: float) -> None:
    tokens_out = sum(t["output_tokens"] for t in summary["per_tenant"].values())
    tokens_in = sum(t["prompt_tokens"] for t in summary["per_tenant"].values())
    print(
        f"plan: {summary['total_requests']} requests over {scenario.duration_s:.0f}s "
        f"at {total_rps:.2f} rps total ({tokens_in} prompt + {tokens_out} output tokens). "
        f"Open-loop: wall time ~= duration + drain. No spend beyond local compute."
    )


def _cmd_run(args: argparse.Namespace) -> int:
    scenario = load_scenario(Path(args.scenario))
    engine = load_engine(Path(args.engine))
    tokenizer = _load_tokenizer(args.tokenizer)
    total_rps = _resolve_total_rps(args, scenario)

    for trial in range(args.trials):
        seed = args.seed + trial
        requests = build_schedule(scenario, total_rps, seed, tokenizer, limit=args.limit)
        plan = schedule_summary(scenario, requests)
        _print_run_estimate(scenario, plan, total_rps)
        if args.dry_run:
            print(json.dumps(plan, indent=2))
            continue

        wait_healthy(engine, timeout_s=args.health_timeout_s)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        run_dir = Path(args.out) / scenario.name / engine.name / f"seed{seed}_{stamp}"
        run_dir.mkdir(parents=True, exist_ok=True)

        scraper: MetricsScraper | None = None
        if engine.metrics_path is not None and engine.scrape_metrics:
            scraper = MetricsScraper(
                engine, run_dir / "server_metrics.jsonl", args.scrape_interval_s
            )
            scraper.start()

        print(f"run: scenario={scenario.name} engine={engine.name} seed={seed} -> {run_dir}")
        started = time.monotonic()
        merged = run_loadgen(
            requests=requests,
            engine=engine,
            model_id=args.model,
            workers=args.workers,
            request_timeout_s=args.request_timeout_s,
            max_connections=args.max_connections,
            out_dir=run_dir,
            duration_s=scenario.duration_s,
        )
        wall_s = time.monotonic() - started
        if scraper is not None:
            scraper.stop()

        with open(merged, encoding="utf-8") as f:
            records = [json.loads(line) for line in f]
        metrics_cfg = MetricsConfig(bootstrap_seed=seed)
        summary = compute_summary(records, scenario, metrics_cfg)
        summary["wall_s"] = wall_s
        summary["total_rps_configured"] = total_rps
        summary["seed"] = seed

        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (run_dir / "config.json").write_text(
            json.dumps(
                {
                    "tenantbench_version": __version__,
                    "scenario": asdict(scenario),
                    "engine": asdict(engine),
                    "model": args.model,
                    "tokenizer": args.tokenizer,
                    "seed": seed,
                    "total_rps": total_rps,
                    "workers": args.workers,
                    "limit": args.limit,
                    "metrics_config": asdict(metrics_cfg),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        (run_dir / "env.json").write_text(json.dumps(collect(engine), indent=2), encoding="utf-8")

        if not summary["loadgen"]["valid"]:
            print(
                f"WARNING: schedule lag p99 exceeded {metrics_cfg.lag_p99_max_ms}ms; the loadgen, "
                f"not the engine, was a bottleneck. Increase --workers and rerun. "
                f"This run is marked invalid in summary.json."
            )
        for name, t in summary["tenants"].items():
            ttft = t["ttft_ms"]["p99"] if t["ttft_ms"] else float("nan")
            slo = f"{t['slo_attainment']:.1%}" if t["slo_attainment"] is not None else "-"
            print(
                f"  {name}: goodput={t['goodput_rps']:.3f} rps slo={slo} "
                f"ttft_p99={ttft:.0f}ms starved={t['starved']}"
            )
        print(f"  fairness: jain={summary['fairness']['jain_service']}")
    return 0


def _cmd_probe(args: argparse.Namespace) -> int:
    from tenantbench.capacity import probe_capacity

    engine = load_engine(Path(args.engine))
    tokenizer = _load_tokenizer(args.tokenizer)
    wait_healthy(engine, timeout_s=args.health_timeout_s)
    probe_capacity(
        engine=engine,
        model_id=args.model,
        tokenizer=tokenizer,
        out_dir=Path(args.out),
        start_rps=args.start_rps,
        duration_s=args.duration_s,
        prompt_tokens=args.prompt_tokens,
        output_tokens=args.output_tokens,
        seed=args.seed,
        workers=args.workers,
    )
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    from tenantbench.analyze import write_report

    run_dirs = [Path(p) for p in args.run]
    write_report(
        run_dirs=run_dirs,
        baseline=Path(args.baseline) if args.baseline else None,
        out_path=Path(args.out),
        plots=args.plots,
    )
    return 0


def _cmd_mockserve(args: argparse.Namespace, extra: list[str]) -> int:
    from tenantbench.mockserve import main as mock_main

    return mock_main(extra)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tenantbench", description=__doc__)
    parser.add_argument("--version", action="version", version=f"tenantbench {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="execute a scenario against an engine")
    run.add_argument("--scenario", required=True)
    run.add_argument("--engine", required=True)
    run.add_argument("--model", default="Qwen/Qwen3-8B-FP8")
    run.add_argument("--tokenizer", default="Qwen/Qwen3-8B-FP8", help="HF repo id or 'whitespace'")
    run.add_argument("--total-rps", type=float, default=None)
    run.add_argument("--capacity-rps", type=float, default=None)
    run.add_argument("--capacity-file", default=None)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--trials", type=int, default=1)
    run.add_argument("--workers", type=int, default=4)
    run.add_argument(
        "--limit", type=int, default=None, help="truncate schedule to first N requests"
    )
    run.add_argument("--dry-run", action="store_true", help="print the plan and exit, no requests")
    run.add_argument("--out", default="results")
    run.add_argument("--request-timeout-s", type=float, default=600.0)
    run.add_argument("--max-connections", type=int, default=0, help="0 = unlimited")
    run.add_argument("--health-timeout-s", type=float, default=120.0)
    run.add_argument("--scrape-interval-s", type=float, default=1.0)
    run.set_defaults(func=_cmd_run)

    probe = sub.add_parser("probe", help="measure sustainable capacity (rps)")
    probe.add_argument("--engine", required=True)
    probe.add_argument("--model", default="Qwen/Qwen3-8B-FP8")
    probe.add_argument("--tokenizer", default="Qwen/Qwen3-8B-FP8")
    probe.add_argument("--start-rps", type=float, default=0.5)
    probe.add_argument("--prompt-tokens", type=int, default=512)
    probe.add_argument("--output-tokens", type=int, default=128)
    probe.add_argument("--duration-s", type=float, default=75.0)
    probe.add_argument("--seed", type=int, default=0)
    probe.add_argument("--workers", type=int, default=4)
    probe.add_argument("--out", default="results/capacity")
    probe.add_argument("--health-timeout-s", type=float, default=120.0)
    probe.set_defaults(func=_cmd_probe)

    analyze = sub.add_parser("analyze", help="summarize results directories into a report")
    analyze.add_argument("--run", action="append", required=True, help="results dir (repeatable)")
    analyze.add_argument("--baseline", default=None, help="baseline run dir for degradation ratios")
    analyze.add_argument("--out", default="report.md")
    analyze.add_argument("--plots", action="store_true")
    analyze.set_defaults(func=_cmd_analyze)

    sub.add_parser("mockserve", help="start the mock engine (GPU-free)")

    args, extra = parser.parse_known_args(argv)
    if args.command == "mockserve":
        return _cmd_mockserve(args, extra)
    if extra:
        parser.error(f"unrecognized arguments: {' '.join(extra)}")
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
