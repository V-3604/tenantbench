"""Environment capture for reproducibility: every run logs exactly what produced it."""

from __future__ import annotations

import platform
import subprocess
from importlib import metadata

from tenantbench.config import EngineSpec
from tenantbench.engines import fetch_engine_version

_PACKAGES = ("tenantbench", "aiohttp", "numpy", "tokenizers", "huggingface_hub")


def _gpu_info() -> list[str] | None:
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except FileNotFoundError:
        return None
    if out.returncode != 0:
        return None
    return [line.strip() for line in out.stdout.strip().splitlines()]


def collect(engine: EngineSpec) -> dict:
    versions: dict[str, str | None] = {}
    for package in _PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": versions,
        "gpu": _gpu_info(),
        "engine": {"name": engine.name, "kind": engine.kind, "info": fetch_engine_version(engine)},
    }
