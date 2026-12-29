"""Lightweight experiment tracking: one JSON file per run, with full lineage.

Each run records: parameters, metrics, the dataset fingerprint (hash of the processed
files' manifest/report), the git commit, and the time. That makes every reported number
reproducible and traceable. If MLflow is installed and `HUNGREZY_MLFLOW=1` is set, runs are
also logged to the active MLflow run store. The ranking study logs full runs (configs and
model artifacts included) through `mlflow_tracking.MlflowTracker`.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd


def file_fingerprint(paths: list[Path]) -> str:
    """sha256 over the given files' bytes (use small manifests/reports, not the data)."""
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def git_commit(cwd: Path | None = None) -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


class ExperimentTracker:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def log_run(
        self,
        name: str,
        *,
        params: dict[str, Any],
        metrics: dict[str, Any],
        dataset_fingerprint: str | None = None,
        tags: dict[str, str] | None = None,
    ) -> str:
        run_id = f"{datetime.now(UTC):%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:6]}"
        record = {
            "run_id": run_id,
            "name": name,
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "git_commit": git_commit(self.root),
            "dataset_fingerprint": dataset_fingerprint,
            "params": params,
            "metrics": metrics,
            "tags": tags or {},
        }
        (self.root / f"{run_id}.json").write_text(
            json.dumps(record, indent=2, default=str), encoding="utf-8"
        )
        if os.environ.get("HUNGREZY_MLFLOW") == "1":
            self._log_mlflow(record)
        return run_id

    @staticmethod
    def _log_mlflow(record: dict) -> None:
        import mlflow  # optional dependency

        with mlflow.start_run(run_name=record["name"]):
            mlflow.log_params({k: str(v) for k, v in record["params"].items()})
            mlflow.log_metrics(
                {k: float(v) for k, v in record["metrics"].items() if isinstance(v, int | float)}
            )
            mlflow.set_tags({"dataset": record["dataset_fingerprint"], **record["tags"]})

    def runs(self) -> pd.DataFrame:
        recs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(self.root.glob("*.json"))]
        if not recs:
            return pd.DataFrame()
        return pd.json_normalize(recs)
