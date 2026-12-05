"""Use temporary paths so tests never read or change a user's datasets."""
import json
import os
import tempfile
from pathlib import Path

_runtime = tempfile.TemporaryDirectory(prefix="annotator-tests-")
_root = Path(_runtime.name)
_config = _root / "config.json"
_config.write_text(json.dumps({
    "replica_root": "replica", "tnt_root": "tnt", "scannetpp_root": "scannetpp",
    "buildingnet_benchmark_root": "buildingnet", "upload_dir": "uploads",
    "benchmark_dir": "benchmarks",
}))
_previous_config = os.environ.get("ANNOTATOR_CONFIG")
os.environ["ANNOTATOR_CONFIG"] = str(_config)


def pytest_unconfigure(config):
    if _previous_config is None:
        os.environ.pop("ANNOTATOR_CONFIG", None)
    else:
        os.environ["ANNOTATOR_CONFIG"] = _previous_config
    _runtime.cleanup()
