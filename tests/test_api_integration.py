"""API integration: the real service process over real HTTP (uvicorn + httpx), and the
published OpenAPI specification."""

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

from hungrezy_ml.service.model_registry.bundle import build_bundle, save_bundle
from test_service import synthetic_data

ROOT = Path(__file__).resolve().parents[1]
TOKEN = "integration-token-0123456789"


def test_committed_openapi_matches_the_code():
    sys.path.insert(0, str(ROOT / "scripts"))
    from export_openapi import spec

    committed = (ROOT / "docs" / "openapi.json").read_text(encoding="utf-8")
    assert json.loads(committed) == json.loads(spec()), (
        "docs/openapi.json is stale: run `uv run python scripts/export_openapi.py`"
    )
    paths = json.loads(committed)["paths"]
    for p in (
        "/recommendations/personalized",
        "/recommendations/content",
        "/recommendations/collaborative",
        "/recommendations/hybrid",
        "/recommendations/similar",
        "/recommendations/explain",
        "/models/status",
        "/health",
    ):
        assert p in paths


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    models = tmp_path_factory.mktemp("models")
    inter, rest = synthetic_data()
    save_bundle(
        build_bundle(inter, rest, version="vhttp", als_factors=4, semantic_dim=None), models
    )
    port = _free_port()
    env = os.environ | {
        "HUNGREZY_ENV": "production",
        "HUNGREZY_MODEL_DIR": str(models),
        "HUNGREZY_SERVICE_TOKEN": TOKEN,
        "HUNGREZY_RATE_LIMIT_PER_MIN": "6000",
        "HUNGREZY_RATE_LIMIT_BURST": "1000",
        "OPENBLAS_NUM_THREADS": "1",
    }
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "hungrezy_ml.service.app:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "warning",
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    base = f"http://127.0.0.1:{port}"
    try:
        deadline = time.time() + 60
        while time.time() < deadline:
            try:
                if httpx.get(f"{base}/ready", timeout=1).json().get("ready"):
                    break
            except httpx.HTTPError:
                pass
            if proc.poll() is not None:
                raise RuntimeError(proc.stdout.read().decode(errors="replace"))
            time.sleep(0.3)
        else:
            raise RuntimeError("service did not become ready")
        yield base
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


def test_real_process_serves_verified_inference(server):
    auth = {"Authorization": f"Bearer {TOKEN}"}
    with httpx.Client(base_url=server, timeout=10) as c:
        assert c.get("/health").json() == {"status": "ok"}
        assert c.post("/recommendations/personalized", json={"user_id": "u2"}).status_code == 401
        r = c.post("/recommendations/personalized", json={"user_id": "u2", "k": 5}, headers=auth)
        assert r.status_code == 200 and r.headers["x-request-id"]
        j = r.json()
        assert j["model_version"] == "vhttp" and len(j["items"]) == 5
        assert sum(int(i["restaurant_id"][1:]) < 10 for i in j["items"]) >= 3
        status = c.get("/models/status", headers=auth).json()
        assert status["loaded"] and status["warmup_seconds"] is not None
        assert status["available_versions"][0]["version"] == "vhttp"
        v1 = c.post(
            "/v1/recommendations",
            headers=auth,
            json={
                "user_id": "app",
                "k": 3,
                "exclude_business_ids": [],
                "profile": {
                    "cuisines": ["Sushi Bars"],
                    "price_levels": [],
                    "dietary": [],
                    "interactions": [],
                },
            },
        )
        assert v1.status_code == 200 and len(v1.json()["items"]) == 3
        metrics = c.get("/metrics").text
        assert 'route="/recommendations/personalized"' in metrics
        assert "hungrezy_pipeline_stage_seconds" in metrics
