"""Async HTTP load test for the replicated FastAPI crop monitoring service.

Targets either an already-running NGINX + 3-replica Docker Compose deployment
(`--url http://localhost:8080`) OR spawns a local 3-replica `uvicorn` cluster
behind an async Python round-robin reverse-proxy balancer (`--spawn-local-cluster`)
so stress testing works end-to-end even when Docker Desktop is stopped.

Measures per concurrency tier:
  - Throughput (requests / sec)
  - Latency percentiles (mean, P50, P95, P99, max in ms)
  - Error rate (%)
  - Replica request distribution via `X-Replica-Instance` response header

Outputs:
  - `results/load_test_results.json`
  - `results/tables/load_test_summary.csv`
  - `results/tables/load_test_summary.md`
  - `results/plots/load_test_results.png` (300 DPI)

Usage:
    python src/benchmarks/load_test.py --spawn-local-cluster
    python src/benchmarks/load_test.py --url http://localhost:8080
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import itertools
import json
import logging
import subprocess
import sys
import time
from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import httpx
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import uvicorn
from fastapi import FastAPI, Request, Response

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import LOGS_DIR, PLOTS_DIR, TABLES_DIR

LOGGER = logging.getLogger("load_test")

# Realistic mixed extension-officer & dashboard traffic profile
ENDPOINTS_WEIGHTED: Tuple[str, ...] = (
    "/health",
    "/api/districts/stats",
    "/api/districts/stats?district=multan",
    "/api/alerts",
    "/api/alerts?level=critical_stress",
)


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), pct))


async def _wait_for_health(url: str, timeout_s: float = 20.0) -> None:
    deadline = time.monotonic() + timeout_s
    async with httpx.AsyncClient(timeout=2.0, trust_env=False) as client:
        while time.monotonic() < deadline:
            try:
                r = await client.get(f"{url}/health")
                if r.status_code == 200:
                    return
            except Exception:
                pass
            await asyncio.sleep(0.2)
    raise TimeoutError(f"Service at {url}/health did not become ready within {timeout_s}s")


def _build_local_rr_proxy(upstreams: Sequence[str]) -> FastAPI:
    """Minimal async HTTP round-robin reverse proxy forwarding to the 3 local replicas."""
    rr_cycle = itertools.cycle(upstreams)
    http_client: Dict[str, httpx.AsyncClient] = {}

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        http_client["c"] = httpx.AsyncClient(
            limits=httpx.Limits(max_connections=250, max_keepalive_connections=120),
            timeout=10.0,
            trust_env=False,
        )
        try:
            yield
        finally:
            await http_client["c"].aclose()

    proxy = FastAPI(title="Local Round-Robin LB Proxy", lifespan=lifespan)

    @proxy.api_route("/{full_path:path}", methods=["GET"])
    async def forward(full_path: str, request: Request) -> Response:
        upstream = next(rr_cycle)
        query = request.url.query
        target_url = f"{upstream}/{full_path}" + (f"?{query}" if query else "")
        resp = await http_client["c"].get(target_url)
        headers = {"X-Load-Balancer": "local-async-round-robin"}
        if "x-replica-instance" in resp.headers:
            headers["X-Replica-Instance"] = resp.headers["x-replica-instance"]
        return Response(
            content=resp.content,
            status_code=resp.status_code,
            media_type=resp.headers.get("content-type", "application/json"),
            headers=headers,
        )

    return proxy


class _LocalReplicaCluster:
    """Context manager running 3 real FastAPI/uvicorn replicas + 1 round-robin LB proxy."""

    def __init__(self, lb_port: int = 8000, replica_ports: Sequence[int] = (8001, 8002, 8003)) -> None:
        self.lb_port = lb_port
        self.replica_ports = list(replica_ports)
        self.replica_procs: List[subprocess.Popen[str]] = []
        self.lb_proc: Optional[subprocess.Popen[str]] = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.lb_port}"

    async def start(self) -> None:
        import os

        py = sys.executable
        for idx, port in enumerate(self.replica_ports, start=1):
            env = os.environ.copy()
            env["INSTANCE_ID"] = f"api-replica-{idx}"
            env["RESULTS_PATH"] = str(PROJECT_ROOT / "results" / "parallel_output.json")
            proc = subprocess.Popen(
                [
                    py, "-m", "uvicorn",
                    "src.service.app:app",
                    "--host", "127.0.0.1",
                    "--port", str(port),
                    "--workers", "1",
                    "--log-level", "warning",
                    "--no-access-log",
                ],
                cwd=str(PROJECT_ROOT),
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                text=True,
            )
            self.replica_procs.append(proc)

        for port in self.replica_ports:
            await _wait_for_health(f"http://127.0.0.1:{port}", timeout_s=20.0)
        LOGGER.info("Started 3 FastAPI replicas on ports %s", self.replica_ports)

        # Start async round-robin LB proxy in its own subprocess
        upstreams_csv = ",".join(f"http://127.0.0.1:{p}" for p in self.replica_ports)
        self.lb_proc = subprocess.Popen(
            [
                py, "-c",
                (
                    "import uvicorn; "
                    "from src.benchmarks.load_test import _build_local_rr_proxy; "
                    f"app = _build_local_rr_proxy({upstreams_csv.split(',')!r}); "
                    f"uvicorn.run(app, host='127.0.0.1', port={self.lb_port}, log_level='warning', access_log=False)"
                ),
            ],
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        await _wait_for_health(self.base_url, timeout_s=15.0)
        LOGGER.info("Started local async round-robin load balancer at %s", self.base_url)

    def stop(self) -> None:
        all_procs = ([self.lb_proc] if self.lb_proc else []) + self.replica_procs
        for proc in all_procs:
            try:
                proc.terminate()
            except Exception:
                pass
        for proc in all_procs:
            try:
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        LOGGER.info("Stopped local 3-replica cluster cleanly.")


async def run_tier(
    client: httpx.AsyncClient,
    base_url: str,
    concurrency: int,
    requests_per_tier: int,
) -> Dict[str, Any]:
    """Execute one load-test tier at fixed concurrency."""
    latencies_ms: List[float] = []
    errors = 0
    replica_counts: Counter[str] = Counter()
    endpoint_counts: Counter[str] = Counter()
    sem = asyncio.Semaphore(concurrency)

    async def worker(idx: int) -> None:
        nonlocal errors
        ep = ENDPOINTS_WEIGHTED[idx % len(ENDPOINTS_WEIGHTED)]
        endpoint_counts[ep.split("?")[0]] += 1
        async with sem:
            t0 = time.perf_counter()
            try:
                resp = await client.get(f"{base_url}{ep}")
                dt_ms = (time.perf_counter() - t0) * 1000.0
                latencies_ms.append(dt_ms)
                rep = resp.headers.get("x-replica-instance", "unknown")
                replica_counts[rep] += 1
                if resp.status_code != 200:
                    errors += 1
            except Exception:
                dt_ms = (time.perf_counter() - t0) * 1000.0
                latencies_ms.append(dt_ms)
                errors += 1

    t_start = time.perf_counter()
    await asyncio.gather(*(worker(i) for i in range(requests_per_tier)))
    duration_s = time.perf_counter() - t_start

    total_reqs = requests_per_tier
    rps = total_reqs / max(duration_s, 1e-9)
    error_rate_pct = (errors / total_reqs) * 100.0

    return {
        "concurrency": concurrency,
        "total_requests": total_reqs,
        "duration_s": round(duration_s, 3),
        "requests_per_sec": round(rps, 2),
        "mean_ms": round(float(np.mean(latencies_ms)) if latencies_ms else 0.0, 2),
        "p50_ms": round(_percentile(latencies_ms, 50), 2),
        "p95_ms": round(_percentile(latencies_ms, 95), 2),
        "p99_ms": round(_percentile(latencies_ms, 99), 2),
        "max_ms": round(float(max(latencies_ms)) if latencies_ms else 0.0, 2),
        "errors": errors,
        "error_rate_pct": round(error_rate_pct, 3),
        "replica_distribution": dict(sorted(replica_counts.items())),
    }


def plot_load_test(tiers: Sequence[Dict[str, Any]], topology: str, out_path: Path) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )

    conc = [t["concurrency"] for t in tiers]
    rps = [t["requests_per_sec"] for t in tiers]
    p50 = [t["p50_ms"] for t in tiers]
    p95 = [t["p95_ms"] for t in tiers]
    p99 = [t["p99_ms"] for t in tiers]
    err = [t["error_rate_pct"] for t in tiers]

    # Aggregate replica counts across all tiers
    total_rep: Counter[str] = Counter()
    for t in tiers:
        total_rep.update(t["replica_distribution"])
    rep_labels = sorted(total_rep.keys())
    rep_vals = [total_rep[k] for k in rep_labels]
    rep_total = max(1, sum(rep_vals))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.0, 4.4), dpi=300)

    # Panel 1: Throughput vs Concurrency
    ax1.plot(conc, rps, "-o", color="#0f766e", linewidth=2.3, markersize=7.5)
    for c, r in zip(conc, rps):
        ax1.annotate(f"{r:.0f}", (c, r), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.3, fontweight="bold", color="#0f766e")
    ax1.set_xticks(conc)
    ax1.set_xlabel("Concurrent Clients")
    ax1.set_ylabel("Throughput (requests / sec)")
    ax1.set_title("Throughput vs Concurrency")
    ax1.set_ylim(0, max(rps) * 1.22)

    # Panel 2: Latency percentiles vs Concurrency
    ax2.plot(conc, p50, "-o", color="#2563eb", linewidth=2.0, markersize=6.5, label="P50")
    ax2.plot(conc, p95, "-s", color="#d97706", linewidth=2.2, markersize=6.5, label="P95")
    ax2.plot(conc, p99, "-^", color="#dc2626", linewidth=2.0, markersize=6.5, label="P99")
    ax2.set_xticks(conc)
    ax2.set_xlabel("Concurrent Clients")
    ax2.set_ylabel("Latency (ms)")
    ax2.set_title("Latency Percentiles vs Concurrency")
    ax2.legend(loc="upper left", fontsize=8.5)
    ax2.set_ylim(0, max(p99) * 1.22)

    # Panel 3: Replica Round-Robin Distribution & Error Rate
    bars = ax3.bar(rep_labels, rep_vals, color=["#0f766e", "#2563eb", "#7c3aed"][: len(rep_labels)], width=0.58)
    for bar, val in zip(bars, rep_vals):
        pct = val / rep_total * 100.0
        ax3.annotate(f"{val}\n({pct:.1f}%)", (bar.get_x() + bar.get_width() / 2, val), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=8.5, fontweight="bold")
    ax3.set_ylim(0, max(rep_vals) * 1.26)
    ax3.set_ylabel("Requests Handled")
    ax3.set_title(f"Round-Robin Balance (Max Err: {max(err):.2f}%)")
    ax3.tick_params(axis="x", rotation=10)

    fig.suptitle(
        f"Replicated FastAPI Load Test — {topology} (MNSUAM Group 11)",
        fontsize=12.8,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_summary_tables(tiers: Sequence[Dict[str, Any]], topology: str, csv_path: Path, md_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        fields = [
            "concurrency", "total_requests", "duration_s", "requests_per_sec",
            "mean_ms", "p50_ms", "p95_ms", "p99_ms", "max_ms", "errors", "error_rate_pct",
        ]
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for t in tiers:
            writer.writerow({k: t[k] for k in fields})

    lines = [
        f"# Load Test Summary — {topology}",
        "",
        "| Concurrency | Requests | Duration (s) | RPS | Mean (ms) | P50 (ms) | P95 (ms) | P99 (ms) | Errors | Error % |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for t in tiers:
        lines.append(
            f"| {t['concurrency']} | {t['total_requests']} | {t['duration_s']:.3f} | {t['requests_per_sec']:.2f} | "
            f"{t['mean_ms']:.2f} | {t['p50_ms']:.2f} | {t['p95_ms']:.2f} | {t['p99_ms']:.2f} | {t['errors']} | {t['error_rate_pct']:.3f}% |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


async def run_load_test(
    base_url: str,
    spawn_local_cluster: bool,
    concurrency_levels: Sequence[int],
    requests_per_tier: int,
    lb_port: int,
) -> Dict[str, Any]:
    cluster: Optional[_LocalReplicaCluster] = None
    topology = f"External LB ({base_url})"
    if spawn_local_cluster:
        cluster = _LocalReplicaCluster(lb_port=lb_port)
        await cluster.start()
        base_url = cluster.base_url
        topology = "3 FastAPI Replicas + Local Async Round-Robin LB"

    try:
        limits = httpx.Limits(max_connections=300, max_keepalive_connections=150)
        is_loopback = ("127.0.0.1" in base_url) or ("localhost" in base_url)
        async with httpx.AsyncClient(limits=limits, timeout=15.0, trust_env=not is_loopback) as client:
            # Brief warmup so connection pool and endpoints stabilize
            for _ in range(15):
                await client.get(f"{base_url}/health")

            tiers: List[Dict[str, Any]] = []
            for conc in concurrency_levels:
                n_reqs = max(requests_per_tier, conc * 4)
                res = await run_tier(client, base_url, conc, n_reqs)
                tiers.append(res)
                LOGGER.info(
                    "Concurrency=%3d | reqs=%4d | RPS=%7.1f | P50=%6.2fms | P95=%6.2fms | P99=%6.2fms | err=%.2f%% | replicas=%s",
                    res["concurrency"],
                    res["total_requests"],
                    res["requests_per_sec"],
                    res["p50_ms"],
                    res["p95_ms"],
                    res["p99_ms"],
                    res["error_rate_pct"],
                    res["replica_distribution"],
                )
    finally:
        if cluster is not None:
            cluster.stop()

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    payload = {
        "topology": topology,
        "base_url": base_url,
        "endpoints": list(ENDPOINTS_WEIGHTED),
        "tiers": tiers,
    }
    (PROJECT_ROOT / "results" / "load_test_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_summary_tables(
        tiers,
        topology,
        TABLES_DIR / "load_test_summary.csv",
        TABLES_DIR / "load_test_summary.md",
    )
    plot_load_test(tiers, topology, PLOTS_DIR / "load_test_results.png")

    print("\n" + "=" * 96)
    print(f"LOAD TEST SUMMARY — {topology}")
    print("=" * 96)
    print(f"{'Conc':>5} {'Reqs':>6} {'Time(s)':>8} {'RPS':>9} {'Mean(ms)':>9} {'P50(ms)':>8} {'P95(ms)':>8} {'P99(ms)':>8} {'Err%':>7}")
    print("-" * 96)
    for t in tiers:
        print(
            f"{t['concurrency']:>5} {t['total_requests']:>6} {t['duration_s']:>8.3f} {t['requests_per_sec']:>9.1f} "
            f"{t['mean_ms']:>9.2f} {t['p50_ms']:>8.2f} {t['p95_ms']:>8.2f} {t['p99_ms']:>8.2f} {t['error_rate_pct']:>6.2f}%"
        )
    print("=" * 96)
    return payload


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Async httpx load test for replicated FastAPI service.")
    parser.add_argument("--url", type=str, default="http://127.0.0.1:8000")
    parser.add_argument("--spawn-local-cluster", action="store_true", help="Launch 3 uvicorn replicas + async RR LB locally.")
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 5, 10, 25, 50, 100])
    parser.add_argument("--requests-per-tier", type=int, default=300)
    parser.add_argument("--lb-port", type=int, default=8000)
    parser.add_argument("--log-file", type=Path, default=LOGS_DIR / "load_test.log")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    args.log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(args.log_file, mode="w", encoding="utf-8"),
        ],
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    asyncio.run(
        run_load_test(
            base_url=args.url,
            spawn_local_cluster=args.spawn_local_cluster,
            concurrency_levels=args.concurrency,
            requests_per_tier=args.requests_per_tier,
            lb_port=args.lb_port,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
