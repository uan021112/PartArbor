"""Portable application paths. Relative paths are based on the config file."""
from __future__ import annotations

import json
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_PATHS = {
    "replica_root": "data/replica",
    "tnt_root": "data/tanks-and-temples",
    "scannetpp_root": "data/scannetpp",
    "buildingnet_benchmark_root": "data/buildingnet/benchmark",
    "upload_dir": "uploads",
    "benchmark_dir": "outputs/benchmarks",
}


def load_settings(config_path: Path | None = None) -> dict[str, Path]:
    explicit = config_path is not None or bool(os.environ.get("ANNOTATOR_CONFIG"))
    path = Path(config_path or os.environ.get("ANNOTATOR_CONFIG") or BASE_DIR / "config.local.json").expanduser().resolve()
    overrides = {}
    if path.is_file():
        overrides = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(overrides, dict):
            raise ValueError(f"Configuration must be a JSON object: {path}")
        unknown = set(overrides) - set(DEFAULT_PATHS)
        if unknown:
            raise ValueError(f"Unknown configuration keys: {', '.join(sorted(unknown))}")
    elif explicit:
        raise FileNotFoundError(f"Configuration file not found: {path}")
    settings = {}
    for key, default in DEFAULT_PATHS.items():
        value = overrides.get(key, default)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Configuration '{key}' must be a non-empty path string")
        candidate = Path(value).expanduser()
        base = path.parent if key in overrides else BASE_DIR
        settings[key] = (base / candidate).resolve()
    return settings
