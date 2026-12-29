"""MLflow experiment tracking.

Each run records:
    model name          run name + tag `model_name`
    dataset version     tag + param `dataset_version` (fingerprint of the processed data or
                        of the generated world's parameters)
    hyperparameters     params (flattened, stringified)
    training config     `config.json` artifact (the full nested config)
    evaluation metrics  metrics (validation and test, prefixed `val_` / `test_`)
    model artifacts     any files passed in (ranker model, feature importance, reports)
    timestamps          MLflow's start / end time, plus tag `started_at` (UTC ISO)
    code version        tag `git_commit`

Storage: MLflow 3 deprecated the plain file store, so the default backend is a SQLite file,
`<root>/mlflow.db`, with artifacts under `<root>/artifacts/`. Set MLFLOW_TRACKING_URI to
log to a tracking server instead. Browse with
    uv run mlflow ui --backend-store-uri sqlite:///reports/mlflow/mlflow.db
(`mlflow ui` needs the full `mlflow` package; the project installs `mlflow-skinny`).

mlflow is an optional dependency group (`tracking`); the serving image does not include it.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from hungrezy_ml.evaluation.tracking import git_commit


def _flatten(d: Mapping[str, Any], prefix: str = "") -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, Mapping):
            out |= _flatten(v, f"{key}.")
        else:
            out[key] = str(v)[:500]  # MLflow param values are capped
    return out


class MlflowTracker:
    def __init__(
        self,
        root: Path,
        experiment: str = "hungrezy",
        *,
        tracking_uri: str | None = None,
        mlflow_module: Any = None,
    ) -> None:
        if mlflow_module is None:
            os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
            try:
                import mlflow as mlflow_module
            except ImportError as e:  # pragma: no cover - depends on the environment
                raise RuntimeError("mlflow is not installed: `uv sync --group tracking`") from e
        self.mlflow = mlflow_module
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        uri = (
            tracking_uri
            or os.environ.get("MLFLOW_TRACKING_URI")
            or f"sqlite:///{(self.root / 'mlflow.db').resolve().as_posix()}"
        )
        self.mlflow.set_tracking_uri(uri)
        if self.mlflow.get_experiment_by_name(experiment) is None:
            self.mlflow.create_experiment(
                experiment, artifact_location=(self.root / "artifacts").resolve().as_uri()
            )
        self.mlflow.set_experiment(experiment)
        self.experiment = experiment

    def log_run(
        self,
        model_name: str,
        *,
        dataset_version: str,
        params: Mapping[str, Any],
        metrics: Mapping[str, Any],
        config: Mapping[str, Any] | None = None,
        artifacts: Iterable[Path] = (),
        tags: Mapping[str, str] | None = None,
    ) -> str:
        """Log one run; returns its run id. Non-finite or non-numeric metrics are skipped."""
        mlf = self.mlflow
        started = datetime.now(UTC).isoformat(timespec="seconds")
        with mlf.start_run(run_name=model_name) as run:
            mlf.set_tags(
                {
                    "model_name": model_name,
                    "dataset_version": dataset_version,
                    "started_at": started,
                    "git_commit": git_commit(self.root) or "unknown",
                    **(tags or {}),
                }
            )
            mlf.log_params({"dataset_version": dataset_version, **_flatten(params)})
            numeric = {
                k.replace("@", "_at_"): float(v)
                for k, v in metrics.items()
                if isinstance(v, int | float) and not isinstance(v, bool) and v == v
            }
            if numeric:
                mlf.log_metrics(numeric)
            if config is not None:
                with tempfile.TemporaryDirectory() as d:
                    p = Path(d) / "config.json"
                    p.write_text(json.dumps(config, indent=2, default=str), encoding="utf-8")
                    mlf.log_artifact(str(p))
            for a in artifacts:
                if Path(a).is_file():
                    mlf.log_artifact(str(a))
            return run.info.run_id

    def runs(self):
        return self.mlflow.search_runs(experiment_names=[self.experiment])
