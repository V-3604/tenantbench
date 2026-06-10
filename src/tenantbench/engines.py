"""Engine process helpers: health polling, optional launch, and Prometheus metrics scraping."""

from __future__ import annotations

import json
import re
import shlex
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from tenantbench.config import EngineSpec

_METRIC_LINE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([0-9eE+.\-]+)$")


def wait_healthy(engine: EngineSpec, timeout_s: float = 600.0) -> None:
    url = engine.base_url + engine.health_path
    deadline = time.monotonic() + timeout_s
    last_error = "no attempt made"
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                if resp.status == 200:
                    return
                last_error = f"HTTP {resp.status}"
        except (urllib.error.URLError, ConnectionError, OSError) as exc:
            last_error = str(exc)
        time.sleep(2.0)
    raise TimeoutError(
        f"engine {engine.name!r} not healthy at {url} after {timeout_s:.0f}s (last error: {last_error}). "
        f"Is the server running? See RUNBOOK.md."
    )


def launch_engine(engine: EngineSpec, model_id: str, log_path: Path) -> subprocess.Popen:
    if engine.launch_cmd is None:
        raise ValueError(
            f"engine {engine.name!r} has no launch_cmd; start the server manually and rerun"
        )
    cmd = shlex.split(engine.launch_cmd.format(model=model_id))
    log_file = open(log_path, "w", encoding="utf-8")
    return subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT)


def fetch_engine_version(engine: EngineSpec) -> dict | None:
    """Best-effort engine build info for env.json. None when the engine exposes nothing."""
    paths = {"vllm": "/version", "sglang": "/get_server_info"}
    path = paths.get(engine.kind)
    if path is None:
        return None
    try:
        with urllib.request.urlopen(engine.base_url + path, timeout=5) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, ConnectionError, OSError, json.JSONDecodeError):
        return None


def parse_prometheus(text: str, families: tuple[str, ...]) -> dict[str, float]:
    """Sum each configured metric family across its label sets."""
    out: dict[str, float] = {}
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        match = _METRIC_LINE.match(line.strip())
        if match is None:
            continue
        name, _labels, value = match.groups()
        if any(name.startswith(f) for f in families):
            out[name] = out.get(name, 0.0) + float(value)
    return out


class MetricsScraper:
    """Samples the engine's /metrics endpoint on a fixed interval into a JSONL file.

    Runs in a daemon thread so a hung endpoint cannot block run completion; scrape
    failures are recorded as rows with an 'error' field, never dropped silently.
    """

    def __init__(self, engine: EngineSpec, out_path: Path, interval_s: float = 1.0) -> None:
        if engine.metrics_path is None:
            raise ValueError(f"engine {engine.name!r} has no metrics_path; cannot scrape")
        self._url = engine.base_url + engine.metrics_path
        self._families = engine.scrape_metrics
        self._out_path = out_path
        self._interval_s = interval_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        with open(self._out_path, "w", encoding="utf-8") as f:
            while not self._stop.is_set():
                t = time.perf_counter()
                row: dict = {"t_perf_counter_s": t}
                try:
                    with urllib.request.urlopen(self._url, timeout=5) as resp:
                        row["metrics"] = parse_prometheus(
                            resp.read().decode("utf-8"), self._families
                        )
                except (urllib.error.URLError, ConnectionError, OSError) as exc:
                    row["error"] = str(exc)
                f.write(json.dumps(row) + "\n")
                f.flush()
                self._stop.wait(self._interval_s)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=10.0)
