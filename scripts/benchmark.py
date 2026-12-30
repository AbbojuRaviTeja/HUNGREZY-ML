"""Local performance benchmark of the ML service with Locust.

    uv run --group load python scripts/benchmark.py [--users 20] [--duration 60]

1. Builds a synthetic bundle (3 cities; --n-users x --n-items) and saves it to a temp dir.
2. Starts the real service (uvicorn, 1 worker) on that bundle.
3. Runs Locust headless for each scenario: `uncached` (every request unique, cache off) and
   `mixed` (60% of requests repeat a small pool, cache on, TTL 60 s).
4. Samples the server's resident memory, reads the cache hit rate from /models/status, and
   writes reports/benchmark/report.md + report.json (+ Locust CSVs).

The numbers describe THIS machine and synthetic data; they are a baseline for regressions,
not a capacity promise. Real Yelp scale (~50k restaurants) needs its own run.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import os
import platform
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import httpx
import psutil

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "benchmark"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def build(models: Path, n_users: int, n_items: int) -> dict:
    from hungrezy_ml.evaluation.hybrid_study import synthetic_geo_world
    from hungrezy_ml.service.model_registry.bundle import build_bundle, save_bundle

    inter, rest, _ = synthetic_geo_world(n_users=n_users, n_items=n_items, seed=11)
    t = time.perf_counter()
    b = build_bundle(inter, rest, version="vbench", semantic_dim=None, seed=11)
    build_s = time.perf_counter() - t
    save_bundle(b, models)
    sample = rest.sample(min(200, len(rest)), random_state=0)
    return {
        "world": {
            "users": inter["user_id"].drop_duplicates().head(500).tolist(),
            "items": sample["business_id"].tolist(),
            "cuisines": sorted({c for cs in rest["cuisines"] for c in cs}),
            "points": sample[["latitude", "longitude"]].round(5).values.tolist(),
        },
        "n_users": b.n_users,
        "n_items": b.n_items,
        "n_interactions": int(b.train.nnz),
        "build_seconds": round(build_s, 1),
    }


def start_server(models: Path, port: int, cache_ttl: float) -> subprocess.Popen:
    env = os.environ | {
        "HUNGREZY_ENV": "development",
        "HUNGREZY_MODEL_DIR": str(models),
        "HUNGREZY_CACHE_TTL_S": str(cache_ttl),
        "HUNGREZY_LOG_LEVEL": "WARNING",
        "HUNGREZY_REQUEST_TIMEOUT_S": "5",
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
            "--no-access-log",
        ],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    deadline = time.time() + 120
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(proc.stderr.read().decode(errors="replace"))
        try:
            if httpx.get(f"http://127.0.0.1:{port}/ready", timeout=1).json().get("ready"):
                return proc
        except httpx.HTTPError:
            pass
        time.sleep(0.3)
    proc.kill()
    raise RuntimeError("service did not become ready")


def tree_rss_mb(pid: int) -> float:
    """Resident memory of the process and its children (on Windows a venv's python.exe is a
    launcher that runs the real interpreter as a child)."""
    root = psutil.Process(pid)
    total = 0
    for p in [root, *root.children(recursive=True)]:
        with contextlib.suppress(psutil.Error):
            total += p.memory_info().rss
    return total / 2**20


class MemorySampler(threading.Thread):
    def __init__(self, pid: int):
        super().__init__(daemon=True)
        self.pid, self.samples, self.stop = pid, [], threading.Event()

    def run(self):
        while not self.stop.is_set():
            try:
                self.samples.append(tree_rss_mb(self.pid))
            except psutil.Error:
                return
            time.sleep(0.5)


def read_stats(prefix: Path) -> list[dict]:
    with open(f"{prefix}_stats.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def run_scenario(name, models, world, users, duration, repeat, cache_ttl) -> dict:
    port = free_port()
    proc = start_server(models, port, cache_ttl)
    base = f"http://127.0.0.1:{port}"
    try:
        idle_mb = tree_rss_mb(proc.pid)
        sampler = MemorySampler(proc.pid)
        sampler.start()
        prefix = OUT / name
        env = os.environ | {
            "HUNGREZY_BENCH_WORLD": json.dumps(world),
            "HUNGREZY_BENCH_REPEAT": str(repeat),
        }
        subprocess.run(
            [
                sys.executable,
                "-m",
                "locust",
                "-f",
                str(ROOT / "scripts" / "locustfile.py"),
                "--headless",
                "-u",
                str(users),
                "-r",
                str(users),
                "-t",
                f"{duration}s",
                "--host",
                base,
                "--csv",
                str(prefix),
                "--only-summary",
                "--loglevel",
                "WARNING",
            ],
            env=env,
            check=False,
            cwd=ROOT,
            stdout=subprocess.DEVNULL,
        )
        sampler.stop.set()
        status = httpx.get(f"{base}/models/status", timeout=5).json()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
    rows = read_stats(prefix)
    per_endpoint = {}
    for r in rows:
        per_endpoint[r["Name"]] = {
            "requests": int(r["Request Count"]),
            "failures": int(r["Failure Count"]),
            "rps": round(float(r["Requests/s"]), 1),
            "p50_ms": float(r["50%"]),
            "p95_ms": float(r["95%"]),
            "p99_ms": float(r["99%"]),
            "max_ms": round(float(r["Max Response Time"]), 1),
        }
    return {
        "scenario": name,
        "users": users,
        "duration_s": duration,
        "repeat_share": repeat,
        "cache_ttl_s": cache_ttl,
        "endpoints": per_endpoint,
        "memory_mb": {
            "idle": round(idle_mb, 1),
            "peak": round(max(sampler.samples, default=idle_mb), 1),
        },
        "cache": status.get("cache"),
        "warmup_seconds": status.get("warmup_seconds"),
        "load_seconds": status.get("load_seconds"),
    }


def _pct(x) -> str:
    return "n/a (cache off)" if not x else f"{100 * x:.1f}%"


def report_md(meta: dict, results: list[dict]) -> str:
    lines = [
        "# ML service benchmark (local baseline)",
        "",
        f"Machine: {meta['machine']}. Python {meta['python']}. One uvicorn worker, "
        f"OPENBLAS_NUM_THREADS=1. Synthetic bundle: {meta['n_users']} users, "
        f"{meta['n_items']} restaurants, {meta['n_interactions']} interactions.",
        "",
    ]
    for r in results:
        c = r["cache"] or {}
        lines += [
            f"## {r['scenario']}",
            "",
            f"{r['users']} concurrent Locust users for {r['duration_s']} s; "
            f"{int(r['repeat_share'] * 100)}% repeated requests; cache TTL "
            f"{r['cache_ttl_s']} s. Memory (RSS) idle {r['memory_mb']['idle']} MB, "
            f"peak {r['memory_mb']['peak']} MB. Cache hit rate "
            f"{_pct(c.get('hit_rate'))} ({c.get('hits', 0):g} hits, "
            f"{c.get('misses', 0):g} misses).",
            "",
            "| Endpoint | Requests | Failures | Req/s | P50 ms | P95 ms | P99 ms | Max ms |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for n, e in r["endpoints"].items():
            lines.append(
                f"| {n} | {e['requests']} | {e['failures']} | {e['rps']} | "
                f"{e['p50_ms']:g} | {e['p95_ms']:g} | {e['p99_ms']:g} | {e['max_ms']:g} |"
            )
        lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--users", type=int, default=20)
    p.add_argument("--duration", type=int, default=60)
    p.add_argument("--n-users", type=int, default=5000)
    p.add_argument("--n-items", type=int, default=3000)
    a = p.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        models = Path(tmp)
        meta = build(models, a.n_users, a.n_items)
        meta |= {
            "machine": f"{platform.processor() or platform.machine()}, "
            f"{psutil.cpu_count(logical=False)} cores / "
            f"{psutil.cpu_count()} threads, "
            f"{round(psutil.virtual_memory().total / 2**30)} GB RAM, "
            f"{platform.system()} {platform.release()}",
            "python": platform.python_version(),
        }
        world = meta.pop("world")
        results = [
            run_scenario("uncached", models, world, a.users, a.duration, repeat=0.0, cache_ttl=0),
            run_scenario("mixed", models, world, a.users, a.duration, repeat=0.6, cache_ttl=60),
        ]
    (OUT / "report.json").write_text(
        json.dumps({"meta": meta, "results": results}, indent=2), encoding="utf-8"
    )
    (OUT / "report.md").write_text(report_md(meta, results), encoding="utf-8")
    print(report_md(meta, results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
