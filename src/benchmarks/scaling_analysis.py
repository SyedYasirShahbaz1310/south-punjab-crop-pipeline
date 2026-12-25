"""Analytical performance model, strong/weak scaling benchmarks, and 300 DPI plots.

Measures real Numba OpenMP (`prange`) thread scaling AND persistent dynamic
master-worker multiprocessing scaling across 1, 2, and 4 cores on the local
workstation using the real Sentinel-2 L2A South Punjab tiles from Phase 1.

Produces:
  Tables (`results/tables/`):
    - strong_scaling.csv
    - weak_scaling.csv
    - model_vs_actual.csv
    - south_punjab_11_districts_projection.csv
  Summary JSON:
    - results/scaling_analysis.json
  Publication-quality 300 DPI plots (`results/plots/`):
    - strong_scaling.png
    - weak_scaling.png
    - model_vs_actual.png
    - ndvi_sample_map.png

Usage:
    python src/benchmarks/scaling_analysis.py
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import logging
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numba
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Patch, Polygon as MplPolygon
from pyproj import Transformer
from rasterio.transform import Affine
from rasterio.windows import Window

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    DEFAULT_STRESS_NDVI_THRESHOLD,
    FIELDS_GEOJSON_PATH,
    LOGS_DIR,
    MANIFEST_PATH,
    PARALLEL_OUTPUT_PATH,
    PLOTS_DIR,
    SERIAL_OUTPUT_PATH,
    TABLES_DIR,
)
from src.parallel.checkpoint import CheckpointManager
from src.parallel.kernels import (
    cloud_mask_and_ndvi_numba,
    compute_label_bboxes_numba,
    configure_and_warmup_numba,
    district_stats_numba,
    fields_zonal_stats_numba,
)
from src.parallel.pipeline_hybrid import process_single_tile_numba
from src.pipeline_common import (
    NDVI_EPS,
    SCL_MASK_LUT,
    TileTask,
    build_tile_tasks,
    load_district_metadata,
    merge_stats,
    new_stats_dict,
    rasterize_tile_fields,
    read_tile_bands,
)

LOGGER = logging.getLogger("scaling_analysis")

# Approximate administrative land areas (km^2) for the 11 traditional districts
# across Multan, Bahawalpur, and Dera Ghazi Khan divisions (Punjab Bureau of Statistics).
SOUTH_PUNJAB_11_DISTRICTS: List[Tuple[str, str, int]] = [
    ("Multan", "Multan", 3720),
    ("Khanewal", "Multan", 4349),
    ("Vehari", "Multan", 4364),
    ("Lodhran", "Multan", 2778),
    ("Bahawalpur", "Bahawalpur", 24830),
    ("Bahawalnagar", "Bahawalpur", 8878),
    ("Rahim Yar Khan", "Bahawalpur", 11880),
    ("Dera Ghazi Khan", "Dera Ghazi Khan", 11922),
    ("Muzaffargarh", "Dera Ghazi Khan", 8249),
    ("Layyah", "Dera Ghazi Khan", 6291),
    ("Rajanpur", "Dera Ghazi Khan", 12319),
]

# Publication styling
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "figure.facecolor": "white",
        "axes.facecolor": "#fbfcfd",
    }
)

# Colorblind-friendly palette
C_IDEAL = "#334155"
C_AMDAHL = "#64748b"
C_OMP = "#0f766e"
C_MP = "#2563eb"
C_ACCENT = "#dc2626"
C_AMBER = "#d97706"
C_GREEN = "#15803d"


# ---------------------------------------------------------------------------
# Preloaded real tiles & benchmarking helpers
# ---------------------------------------------------------------------------


def _preload_district_tiles() -> Tuple[List[Dict[str, Any]], List[Tuple[TileTask, List[Dict[str, Any]]]]]:
    """Load the 5 real 1024x1024 Sentinel-2 tiles + rasterized labels into memory."""
    districts, _ = load_district_metadata(MANIFEST_PATH, FIELDS_GEOJSON_PATH)
    tasks, tile_fields_map = build_tile_tasks(districts, tile_px=1024)
    in_mem: List[Dict[str, Any]] = []
    disk_pairs: List[Tuple[TileTask, List[Dict[str, Any]]]] = []
    for task in tasks:
        b04, b08, scl, tile_transform = read_tile_bands(task)
        t_fields = tile_fields_map[task.tile_id]
        label_grid, field_ids = rasterize_tile_fields(t_fields, task.height, task.width, tile_transform)
        bboxes = compute_label_bboxes_numba(label_grid, len(field_ids)) if field_ids else np.empty((0, 4), dtype=np.int32)
        in_mem.append(
            {
                "task": task,
                "b04": np.ascontiguousarray(b04),
                "b08": np.ascontiguousarray(b08),
                "scl": np.ascontiguousarray(scl),
                "label_grid": np.ascontiguousarray(label_grid),
                "bboxes": np.ascontiguousarray(bboxes),
                "n_fields": len(field_ids),
            }
        )
        disk_pairs.append((task, t_fields))
    return in_mem, disk_pairs


def _run_omp_batch(in_mem_tiles: Sequence[Dict[str, Any]], n_tiles: int) -> float:
    """Run Stages 2-4 over n_tiles (cycling real district tiles) using active Numba threads."""
    k = len(in_mem_tiles)
    t0 = time.perf_counter()
    district_sink = 0.0
    for i in range(n_tiles):
        item = in_mem_tiles[i % k]
        task: TileTask = item["task"]
        mask_code, ndvi, _, _, _ = cloud_mask_and_ndvi_numba(
            item["b04"],
            item["b08"],
            item["scl"],
            SCL_MASK_LUT,
            task.reflectance_scale,
            task.reflectance_offset,
            NDVI_EPS,
        )
        d_cnt, d_mean, _, _, _ = district_stats_numba(ndvi, mask_code)
        district_sink += d_mean if d_cnt > 0 else 0.0
        if item["n_fields"] > 0:
            _, means, _, _, _, _, _, _ = fields_zonal_stats_numba(
                ndvi, mask_code, item["label_grid"], item["bboxes"]
            )
            district_sink += float(np.sum(means))
    elapsed = time.perf_counter() - t0
    if not math.isfinite(district_sink):
        raise RuntimeError("Non-finite accumulator detected during benchmark!")
    return elapsed


def _bench_mp_worker_init() -> None:
    os.environ.setdefault("NUMBA_THREADING_LAYER", "omp")
    configure_and_warmup_numba(1)


def _bench_mp_tile(payload: Tuple[TileTask, List[Dict[str, Any]]]) -> Dict[str, Any]:
    task, t_fields = payload
    return process_single_tile_numba(task, t_fields, worker_id=f"bench_{os.getpid()}")


def _measure_mp_pool_batch(
    pool: concurrent.futures.ProcessPoolExecutor,
    disk_pairs: Sequence[Tuple[TileTask, List[Dict[str, Any]]]],
    n_tiles: int,
    workers: int,
) -> float:
    """Measure steady-state dynamic master-worker runtime on an already-warmed pool."""
    k = len(disk_pairs)
    batch = [disk_pairs[i % k] for i in range(n_tiles)]
    t0 = time.perf_counter()
    task_iter = iter(batch)
    in_flight: set[concurrent.futures.Future[Any]] = set()
    for _ in range(min(workers, len(batch))):
        pair = next(task_iter, None)
        if pair is not None:
            in_flight.add(pool.submit(_bench_mp_tile, pair))
    merged = new_stats_dict()
    while in_flight:
        done, in_flight = concurrent.futures.wait(in_flight, return_when=concurrent.futures.FIRST_COMPLETED)
        for fut in done:
            res = fut.result()
            merge_stats(merged, res["district_stats"])
            nxt = next(task_iter, None)
            if nxt is not None:
                in_flight.add(pool.submit(_bench_mp_tile, nxt))
    return time.perf_counter() - t0


def _measure_serial_overhead(
    in_mem_tiles: Sequence[Dict[str, Any]],
    disk_pairs: Sequence[Tuple[TileTask, List[Dict[str, Any]]]],
) -> Dict[str, float]:
    """Measure per-tile raster I/O, rasterize, serial merge, and atomic checkpoint fsync cost."""
    # Raster I/O + polygon rasterize (1024x1024 tile, warm OS cache, 2 passes)
    io_times: List[float] = []
    for task, t_fields in disk_pairs:
        t0 = time.perf_counter()
        _, _, _, tile_transform = read_tile_bands(task)
        rasterize_tile_fields(t_fields, task.height, task.width, tile_transform)
        io_times.append(time.perf_counter() - t0)

    # Atomic checkpoint fsync cost per tile in a temp dir
    ckpt_times: List[float] = []
    dummy_payload = {
        "tile_id": "BENCH",
        "district_slug": "multan",
        "district_stats": new_stats_dict(),
        "field_stats": {f"MLT-{i:03d}": new_stats_dict() for i in range(1, 21)},
    }
    with tempfile.TemporaryDirectory() as tmp:
        mgr = CheckpointManager(Path(tmp), run_fingerprint="bench00000000000")
        for i in range(10):
            t0 = time.perf_counter()
            mgr.save_tile(f"BENCH_{i:02d}", dummy_payload)
            ckpt_times.append(time.perf_counter() - t0)

    # Serial metadata + Chan merge overhead per tile
    acc = new_stats_dict()
    sample = new_stats_dict()
    sample.update({"count": 50000, "mean": 0.34, "m2": 1200.0, "min": -0.1, "max": 0.85, "total_count": 65536})
    t_m0 = time.perf_counter()
    for _ in range(1000):
        merge_stats(acc, sample)
    merge_per_tile_s = (time.perf_counter() - t_m0) / 1000.0 * 15.0  # ~15 fields/tile

    return {
        "t_io_rasterize_per_1m_px_s": float(np.median(io_times)),
        "t_ckpt_fsync_per_tile_s": float(np.median(ckpt_times)),
        "t_merge_per_tile_s": float(merge_per_tile_s),
        "tile_pixels": float(in_mem_tiles[0]["b04"].size),
    }


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _r2_rmse_mape(y_true: Sequence[float], y_pred: Sequence[float]) -> Dict[str, float]:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 1.0
    rmse = math.sqrt(float(np.mean((yt - yp) ** 2)))
    mape = float(np.mean(np.abs((yt - yp) / np.maximum(yt, 1e-9))) * 100.0)
    return {"r2": r2, "rmse_s": rmse, "mape_pct": mape}


# ---------------------------------------------------------------------------
# Analytical Performance Model & 11-District Cluster Projection
# ---------------------------------------------------------------------------


def predict_runtime(
    n_pixels: float,
    n_tiles: int,
    p_cores: int,
    mode: str,
    t_comp_per_px: float,
    t_io_per_px: float,
    t_merge_per_tile: float,
    t_ipc_per_tile: float,
    mem_bw_alpha: float = 0.0,
    net_latency_s: float = 0.0,
    net_bw_bytes_s: float = 1e12,
    tile_payload_bytes: float = 24_000.0,
) -> Dict[str, float]:
    """Analytical runtime model: T = T_serial + T_compute(P) + T_io(P) + T_comm(P)."""
    t_serial = t_merge_per_tile * n_tiles
    # Compute with optional linear memory-bandwidth contention factor across local cores
    bw_penalty = 1.0 + mem_bw_alpha * (p_cores - 1)
    t_compute = (t_comp_per_px * n_pixels * bw_penalty) / p_cores

    if mode == "omp_in_mem":
        t_io = 0.0
        t_comm = 0.0
    elif mode == "mp_local":
        # Shared disk contention mildly scales effective I/O concurrency
        eff_io_p = min(p_cores, 1.0 + 0.65 * (p_cores - 1))
        t_io = (t_io_per_px * n_pixels) / eff_io_p
        t_comm = (t_ipc_per_tile * n_tiles) + 1e-4 * math.log2(max(p_cores, 1))
    else:
        # Distributed cluster MPI model (assumes parallel object-store/NFS scaling with cap)
        eff_io_p = min(p_cores, 8.0)
        t_io = (t_io_per_px * n_pixels) / eff_io_p
        # Master-worker: 1 task msg + 1 result msg per tile + log2(P) final reduction barrier
        t_comm = 2.0 * n_tiles * (net_latency_s + tile_payload_bytes / net_bw_bytes_s) + (
            net_latency_s * 10.0 * math.log2(max(p_cores, 1))
        )

    total = t_serial + t_compute + t_io + t_comm
    return {
        "t_serial_s": t_serial,
        "t_compute_s": t_compute,
        "t_io_s": t_io,
        "t_comm_s": t_comm,
        "t_pred_s": total,
    }


def build_11_district_projection(
    t_comp_per_px: float,
    t_io_per_px: float,
    t_merge_per_tile: float,
    t_ckpt_fsync_per_tile: float,
    tables_dir: Path,
) -> Dict[str, Any]:
    """Extrapolate compute, I/O, MPI communication, and illustrative cloud cost for all 11 districts."""
    # 1 km^2 = 10,000 Sentinel-2 10m pixels (100 x 100)
    district_rows: List[Dict[str, Any]] = []
    total_km2 = 0
    total_pixels = 0
    total_tiles_1024 = 0
    for name, division, area_km2 in SOUTH_PUNJAB_11_DISTRICTS:
        px = area_km2 * 10_000
        tiles = math.ceil(px / (1024 * 1024))
        est_size_mb = tiles * 3.05  # calibrated from Phase 1 real deflated GeoTIFF avg (~3.05 MB per 1024x1024 tile)
        total_km2 += area_km2
        total_pixels += px
        total_tiles_1024 += tiles
        district_rows.append(
            {
                "district": name,
                "division": division,
                "approx_area_km2": area_km2,
                "pixels_10m": px,
                "tiles_1024px": tiles,
                "est_compressed_s2_mb": round(est_size_mb, 1),
            }
        )

    # Cluster configurations: illustrative AWS EC2 c6i.xlarge (4 vCPU, 8 GiB, $0.17/hr on-demand list price)
    ec2_price_per_node_hr = 0.17
    node_configs = [1, 2, 4, 8, 16]
    cluster_rows: List[Dict[str, Any]] = []

    # Network presets: GigE (alpha=50us, 125 MB/s) vs InfiniBand HDR (alpha=2us, 12.5 GB/s)
    for n_nodes in node_configs:
        vcpus = n_nodes * 4
        m_gige = predict_runtime(
            n_pixels=total_pixels,
            n_tiles=total_tiles_1024,
            p_cores=vcpus,
            mode="mpi_cluster",
            t_comp_per_px=t_comp_per_px,
            t_io_per_px=t_io_per_px,
            t_merge_per_tile=t_merge_per_tile,
            t_ipc_per_tile=0.0,
            net_latency_s=50e-6,
            net_bw_bytes_s=125e6,
            tile_payload_bytes=28_000.0,
        )
        m_ib = predict_runtime(
            n_pixels=total_pixels,
            n_tiles=total_tiles_1024,
            p_cores=vcpus,
            mode="mpi_cluster",
            t_comp_per_px=t_comp_per_px,
            t_io_per_px=t_io_per_px,
            t_merge_per_tile=t_merge_per_tile,
            t_ipc_per_tile=0.0,
            net_latency_s=2e-6,
            net_bw_bytes_s=12.5e9,
            tile_payload_bytes=28_000.0,
        )
        # Include coordinator checkpoint fsync cost (serial on rank 0)
        t_ckpt = t_ckpt_fsync_per_tile * total_tiles_1024
        t_gige_total = m_gige["t_pred_s"] + t_ckpt
        t_ib_total = m_ib["t_pred_s"] + t_ckpt

        # Billable cluster cost (minimum 1-minute instance-second billing granularity)
        cost_weekly_usd = (n_nodes * ec2_price_per_node_hr) * (max(t_gige_total, 60.0) / 3600.0)
        cost_annual_usd = cost_weekly_usd * 52.0
        cluster_rows.append(
            {
                "nodes_c6i_xlarge": n_nodes,
                "total_vcpus": vcpus,
                "compute_s": round(m_gige["t_compute_s"], 2),
                "io_s": round(m_gige["t_io_s"], 2),
                "ckpt_s": round(t_ckpt, 2),
                "comm_gige_s": round(m_gige["t_comm_s"], 3),
                "comm_ib_s": round(m_ib["t_comm_s"], 4),
                "total_gige_s": round(t_gige_total, 2),
                "total_ib_s": round(t_ib_total, 2),
                "est_weekly_cost_usd": round(cost_weekly_usd, 4),
                "est_annual_52wk_cost_usd": round(cost_annual_usd, 2),
            }
        )

    _write_csv(tables_dir / "south_punjab_11_districts_projection.csv", district_rows)
    _write_csv(tables_dir / "cluster_cost_projection.csv", cluster_rows)

    return {
        "district_count": len(district_rows),
        "total_area_km2": total_km2,
        "total_pixels_10m": total_pixels,
        "total_tiles_1024px": total_tiles_1024,
        "est_total_compressed_gb_per_pass": round(total_tiles_1024 * 3.05 / 1024.0, 2),
        "pricing_assumption": "Illustrative AWS EC2 c6i.xlarge (4 vCPU, 8 GiB, $0.17/hr, 60s min billing)",
        "districts": district_rows,
        "cluster_configs": cluster_rows,
    }


# ---------------------------------------------------------------------------
# Publication-quality 300 DPI plots
# ---------------------------------------------------------------------------


def plot_strong_scaling(
    strong_rows: Sequence[Dict[str, Any]],
    amdahl_s: float,
    out_path: Path,
) -> None:
    cores = [r["cores"] for r in strong_rows]
    omp_sp = [r["omp_speedup"] for r in strong_rows]
    omp_ef = [r["omp_efficiency_pct"] for r in strong_rows]
    mp_sp = [r["mp_speedup"] for r in strong_rows]
    mp_ef = [r["mp_efficiency_pct"] for r in strong_rows]

    p_dense = np.linspace(1, max(cores), 100)
    amdahl_curve = 1.0 / (amdahl_s + (1.0 - amdahl_s) / p_dense)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=300)

    ax1.plot(cores, cores, "--", color=C_IDEAL, linewidth=1.6, label="Ideal Linear Speedup")
    ax1.plot(p_dense, amdahl_curve, ":", color=C_AMDAHL, linewidth=1.6, label=f"Amdahl Limit (s = {amdahl_s:.3f})")
    ax1.plot(cores, omp_sp, "-o", color=C_OMP, linewidth=2.3, markersize=7.5, label="Numba OpenMP Threads (in-mem)")
    ax1.plot(cores, mp_sp, "-s", color=C_MP, linewidth=2.3, markersize=7.0, label="Process Pool + Disk I/O (warm)")
    for c, s1, s2 in zip(cores, omp_sp, mp_sp):
        ax1.annotate(f"{s1:.2f}x", (c, s1), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, color=C_OMP, fontweight="bold")
        ax1.annotate(f"{s2:.2f}x", (c, s2), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.5, color=C_MP, fontweight="bold")
    ax1.set_xticks(cores)
    ax1.set_ylim(0.5, max(cores) + 0.45)
    ax1.set_xlabel("Cores (Threads / Worker Processes)")
    ax1.set_ylabel("Speedup  $S(P) = T(1) / T(P)$")
    ax1.set_title("Strong Scaling Speedup (41.94M px / 20.97M px)")
    ax1.legend(loc="upper left", fontsize=8.2)

    ax2.axhline(100.0, linestyle="--", color=C_IDEAL, linewidth=1.4, label="Ideal Efficiency (100%)")
    ax2.plot(cores, omp_ef, "-o", color=C_OMP, linewidth=2.3, markersize=7.5, label="Numba OpenMP Efficiency")
    ax2.plot(cores, mp_ef, "-s", color=C_MP, linewidth=2.3, markersize=7.0, label="Process Pool + I/O Efficiency")
    for c, e1, e2 in zip(cores, omp_ef, mp_ef):
        ax2.annotate(f"{e1:.1f}%", (c, e1), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, color=C_OMP, fontweight="bold")
        ax2.annotate(f"{e2:.1f}%", (c, e2), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.5, color=C_MP, fontweight="bold")
    ax2.set_xticks(cores)
    ax2.set_ylim(0, 118)
    ax2.set_xlabel("Cores (Threads / Worker Processes)")
    ax2.set_ylabel("Parallel Efficiency  $E(P) = S(P) / P$ (%)")
    ax2.set_title("Strong Scaling Parallel Efficiency")
    ax2.legend(loc="lower left", fontsize=8.2)

    fig.suptitle(
        "South Punjab Crop Monitoring Pipeline — Strong Scaling Validation (4-Core Host, MNSUAM Group 11)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_weak_scaling(weak_rows: Sequence[Dict[str, Any]], out_path: Path) -> None:
    x = np.arange(len(weak_rows))
    labels = [f"{r['cores']} core(s)\n{r['omp_pixels_m']:.1f}M px" for r in weak_rows]
    omp_t = [r["omp_time_s"] for r in weak_rows]
    omp_std = [r["omp_std_s"] for r in weak_rows]
    mp_t = [r["mp_time_s"] for r in weak_rows]
    mp_std = [r["mp_std_s"] for r in weak_rows]
    omp_eff = [r["omp_weak_eff_pct"] for r in weak_rows]
    mp_eff = [r["mp_weak_eff_pct"] for r in weak_rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=300)
    w = 0.34
    b1 = ax1.bar(x - w / 2, omp_t, width=w, yerr=omp_std, capsize=4, color=C_OMP, alpha=0.92, label="Numba OpenMP (10.5M px/core)")
    b2 = ax1.bar(x + w / 2, mp_t, width=w, yerr=mp_std, capsize=4, color=C_MP, alpha=0.92, label="Process Pool + I/O (5.2M px/core)")
    ax1.axhline(omp_t[0], color=C_OMP, linestyle=":", linewidth=1.3, label=f"Ideal OpenMP ({omp_t[0]:.2f}s)")
    ax1.axhline(mp_t[0], color=C_MP, linestyle="--", linewidth=1.3, label=f"Ideal Pool+I/O ({mp_t[0]:.2f}s)")
    for bars, errs in ((b1, omp_std), (b2, mp_std)):
        for bar, err in zip(bars, errs):
            h = bar.get_height()
            ax1.annotate(
                f"{h:.2f}s",
                (bar.get_x() + bar.get_width() / 2, h + err),
                textcoords="offset points",
                xytext=(0, 4),
                ha="center",
                fontsize=8.2,
                fontweight="bold",
            )
    ax1.set_ylim(0, max(t + e for t, e in zip(mp_t, mp_std)) * 1.18)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Median Wall Time (s)")
    ax1.set_title("Weak Scaling Runtime (Fixed Work per Core)")
    ax1.legend(loc="upper left", fontsize=7.8)

    cores = [r["cores"] for r in weak_rows]
    ax2.axhline(100.0, linestyle="--", color=C_IDEAL, linewidth=1.4, label="Ideal Weak Efficiency (100%)")
    ax2.plot(cores, omp_eff, "-o", color=C_OMP, linewidth=2.3, markersize=7.5, label="OpenMP Weak Efficiency")
    ax2.plot(cores, mp_eff, "-s", color=C_MP, linewidth=2.3, markersize=7.0, label="Process Pool + I/O Efficiency")
    for c, e1, e2 in zip(cores, omp_eff, mp_eff):
        ax2.annotate(f"{e1:.1f}%", (c, e1), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, color=C_OMP, fontweight="bold")
        ax2.annotate(f"{e2:.1f}%", (c, e2), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.5, color=C_MP, fontweight="bold")
    ax2.set_xticks(cores)
    ax2.set_ylim(0, 120)
    ax2.set_xlabel("Cores (Threads / Worker Processes)")
    ax2.set_ylabel("Weak Scaling Efficiency  $T(1) / T(P)$ (%)")
    ax2.set_title("Gustafson Weak Scaling Efficiency")
    ax2.legend(loc="lower left", fontsize=8.2)

    fig.suptitle(
        "South Punjab Crop Monitoring Pipeline — Weak Scaling Validation (MNSUAM Group 11)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_model_vs_actual(
    model_rows: Sequence[Dict[str, Any]],
    fit_metrics: Mapping[str, float],
    cluster_rows: Sequence[Dict[str, Any]],
    out_path: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.7), dpi=300)

    measured = [r["measured_s"] for r in model_rows]
    predicted = [r["predicted_s"] for r in model_rows]
    hi = max(max(measured), max(predicted)) * 1.15
    line_x = np.linspace(0, hi, 100)
    ax1.fill_between(line_x, line_x * 0.85, line_x * 1.15, color="#94a3b8", alpha=0.18, label="±15% band")
    ax1.plot(line_x, line_x, "--", color=C_IDEAL, linewidth=1.6, label="Ideal 1:1 line")

    for mode, label, color, marker in (
        ("omp_in_mem", "OpenMP in-memory", C_OMP, "o"),
        ("mp_local", "Process Pool + Disk I/O", C_MP, "s"),
    ):
        pts = [r for r in model_rows if r["mode"] == mode]
        ax1.scatter(
            [r["measured_s"] for r in pts],
            [r["predicted_s"] for r in pts],
            s=72,
            color=color,
            marker=marker,
            edgecolor="white",
            linewidth=0.8,
            label=label,
            zorder=4,
        )

    ax1.text(
        0.04,
        0.74,
        f"$R^2$ = {fit_metrics['r2']:.4f}\nRMSE = {fit_metrics['rmse_s']:.3f} s\nMAPE = {fit_metrics['mape_pct']:.1f}%",
        transform=ax1.transAxes,
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#cbd5e1"},
    )
    ax1.set_xlim(0, hi)
    ax1.set_ylim(0, hi)
    ax1.set_xlabel("Measured Runtime (s)")
    ax1.set_ylabel("Model Predicted Runtime (s)")
    ax1.set_title("Analytical Model vs Measured Runtime")
    ax1.legend(loc="lower right", fontsize=8.0)

    # Panel 2: 11-District South Punjab Cluster Projection (stacked components + cost labels)
    vcpus = [f"{r['nodes_c6i_xlarge']}×4\n({r['total_vcpus']} vCPU)" for r in cluster_rows]
    comp = np.array([r["compute_s"] for r in cluster_rows])
    io = np.array([r["io_s"] for r in cluster_rows])
    ckpt = np.array([r["ckpt_s"] for r in cluster_rows])
    comm = np.array([r["comm_gige_s"] for r in cluster_rows])
    costs = [r["est_weekly_cost_usd"] for r in cluster_rows]
    x = np.arange(len(cluster_rows))

    ax2.bar(x, comp, color=C_OMP, label="Compute (Mask+NDVI+Zonal)")
    ax2.bar(x, io, bottom=comp, color=C_MP, label="Raster I/O + Rasterize")
    ax2.bar(x, ckpt, bottom=comp + io, color=C_AMBER, label="Atomic Checkpoint fsync")
    ax2.bar(x, comm, bottom=comp + io + ckpt, color=C_ACCENT, label="MPI Comm (GigE)")
    totals = comp + io + ckpt + comm
    exact_totals = [r["total_gige_s"] for r in cluster_rows]
    for xi, tot, exact_tot, cost in zip(x, totals, exact_totals, costs):
        ax2.annotate(f"{exact_tot:.1f}s\n(${cost:.3f})", (xi, tot), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=7.6, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(vcpus, fontsize=8.5)
    ax2.set_ylim(0, max(totals) * 1.24)
    ax2.set_xlabel("Illustrative Cluster Size (c6i.xlarge nodes)")
    ax2.set_ylabel("Predicted Runtime per Weekly Pass (s)")
    ax2.set_title("All 11 South Punjab Districts (~996M px) Projection")
    ax2.legend(loc="upper right", fontsize=7.6)

    fig.suptitle(
        "Analytical Performance Model Validation & 11-District Hybrid Cluster Projection (MNSUAM Group 11)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_ndvi_sample_map(out_path: Path, results_path: Path = PARALLEL_OUTPUT_PATH) -> None:
    """Render a 300 DPI two-panel real Sentinel-2 L2A NDVI heatmap with stressed fields highlighted."""
    if not results_path.exists():
        results_path = SERIAL_OUTPUT_PATH
    results = json.loads(results_path.read_text(encoding="utf-8"))
    fields_by_id = {f["field_id"]: f for f in results["fields"]}

    districts, _ = load_district_metadata(MANIFEST_PATH, FIELDS_GEOJSON_PATH, ["multan", "rahim_yar_khan"])
    d_map = {d.slug: d for d in districts}
    chosen = [d_map["multan"], d_map["rahim_yar_khan"]]

    # Clean NDVI colormap from barren brown -> dry yellow -> vigorous green
    ndvi_cmap = LinearSegmentedColormap.from_list(
        "ndvi_agri",
        ["#5c4033", "#a67c52", "#e5c158", "#9fd356", "#2d936c", "#0f5132"],
        N=256,
    )
    ndvi_cmap.set_bad("#94a3b8")  # masked clouds/shadows/water
    norm = Normalize(vmin=-0.05, vmax=0.80)

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 6.2), dpi=300, constrained_layout=True)
    im = None
    for ax, d in zip(axes, chosen):
        tasks, _ = build_tile_tasks([d], tile_px=d.width)
        b04, b08, scl, tile_transform = read_tile_bands(tasks[0])
        mask_code, ndvi, _, _, _ = cloud_mask_and_ndvi_numba(
            np.ascontiguousarray(b04),
            np.ascontiguousarray(b08),
            np.ascontiguousarray(scl),
            SCL_MASK_LUT,
            d.reflectance_scale,
            d.reflectance_offset,
            NDVI_EPS,
        )
        ndvi_masked = np.ma.masked_where(mask_code != 0, ndvi)
        left = tile_transform.c
        right = left + d.width * tile_transform.a
        top = tile_transform.f
        bottom = top + d.height * tile_transform.e
        extent_km = (0.0, (right - left) / 1000.0, 0.0, (top - bottom) / 1000.0)

        im = ax.imshow(ndvi_masked, cmap=ndvi_cmap, norm=norm, extent=extent_km, origin="upper")

        # Overlay agricultural field polygons color-coded by Phase 2 alert status
        flagged_count = 0
        for f in d.fields:
            fid = f["field_id"]
            f_res = fields_by_id.get(fid, {})
            level = f_res.get("alert_level", "healthy")
            coords_km = [((x - left) / 1000.0, (y - bottom) / 1000.0) for x, y in f["coords_utm"]]
            if level in ("critical_stress", "stressed"):
                flagged_count += 1
                edge_c = "#dc2626" if level == "critical_stress" else "#f97316"
                lw = 2.0 if level == "critical_stress" else 1.45
                poly_patch = MplPolygon(coords_km, closed=True, facecolor="none", edgecolor=edge_c, linewidth=lw, zorder=4)
                ax.add_patch(poly_patch)
                cx = sum(p[0] for p in coords_km) / len(coords_km)
                cy = sum(p[1] for p in coords_km) / len(coords_km)
                ax.text(
                    cx,
                    cy,
                    fid.split("-")[1],
                    color="white",
                    fontsize=5.6,
                    fontweight="bold",
                    ha="center",
                    va="center",
                    bbox={"boxstyle": "round,pad=0.1", "facecolor": edge_c, "alpha": 0.80, "edgecolor": "none"},
                    zorder=5,
                )
            elif level == "watch":
                poly_patch = MplPolygon(coords_km, closed=True, facecolor="none", edgecolor="#facc15", linewidth=0.75, alpha=0.85, zorder=3)
                ax.add_patch(poly_patch)
            else:
                poly_patch = MplPolygon(coords_km, closed=True, facecolor="none", edgecolor="white", linewidth=0.55, alpha=0.55, zorder=2)
                ax.add_patch(poly_patch)

        acq_date = (d.acquisition_datetime or "")[:10]
        d_summary = next(x for x in results["districts"] if x["district_slug"] == d.slug)
        ax.set_title(
            f"{d.name} ({d.stac_item_id}, {acq_date})\n"
            f"Mean NDVI = {d_summary['mean_ndvi']:.3f}  |  Stressed/Critical = {flagged_count}/{len(d.fields)} fields",
            fontsize=10.5,
            fontweight="bold",
        )
        ax.set_xlabel("East–West Distance (km)")
        ax.set_ylabel("North–South Distance (km)")
        ax.grid(False)

    cbar = fig.colorbar(im, ax=axes, shrink=0.86, pad=0.02, aspect=28)
    cbar.set_label("NDVI = (NIR - Red) / (NIR + Red + 1e-8)", fontsize=10.5)

    legend_handles = [
        Patch(facecolor="none", edgecolor="#dc2626", linewidth=2.0, label="Critical Stress (NDVI < 0.15)"),
        Patch(facecolor="none", edgecolor="#f97316", linewidth=1.6, label="Stressed (0.15 ≤ NDVI < 0.25)"),
        Patch(facecolor="none", edgecolor="#facc15", linewidth=1.1, label="Watch (0.25 ≤ NDVI < 0.35)"),
        Patch(facecolor="none", edgecolor="#475569", linewidth=0.9, label="Healthy (NDVI ≥ 0.35, white outline on map)"),
        Patch(facecolor="#94a3b8", edgecolor="none", label="Masked (Cloud / Shadow / Invalid)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.47, -0.09),
        fontsize=8.8,
        frameon=True,
    )
    fig.suptitle(
        "Real Sentinel-2 L2A NDVI & Extension Alert Map — South Punjab Districts (MNSUAM Group 11)",
        fontsize=13.0,
        fontweight="bold",
        y=1.06,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------


def run_scaling_analysis(
    repeats: int = 5,
    strong_omp_tiles: int = 40,
    strong_mp_tiles: int = 20,
    weak_omp_tiles_per_core: int = 10,
    weak_mp_tiles_per_core: int = 5,
) -> Dict[str, Any]:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    max_cores = min(4, os.cpu_count() or 1)
    core_list = [p for p in (1, 2, 4) if p <= max_cores]
    if 1 not in core_list:
        core_list = [1]

    LOGGER.info("Preloading 5 real Sentinel-2 L2A districts (1024x1024 px each) ...")
    in_mem_tiles, disk_pairs = _preload_district_tiles()
    tile_px_area = float(in_mem_tiles[0]["b04"].size)

    # Warm up Numba OpenMP once
    threads_default, layer_name = configure_and_warmup_numba(1)
    LOGGER.info("Numba warmup complete | layer=%s | max_threads=%d | core_list=%s", layer_name, numba.config.NUMBA_NUM_THREADS, core_list)

    # Measure baseline I/O, checkpoint fsync, and Chan merge overheads
    overhead = _measure_serial_overhead(in_mem_tiles, disk_pairs)
    LOGGER.info(
        "Measured overhead: io+rasterize=%.4fs/tile | ckpt_fsync=%.4fs/tile | merge=%.6fs/tile",
        overhead["t_io_rasterize_per_1m_px_s"],
        overhead["t_ckpt_fsync_per_tile_s"],
        overhead["t_merge_per_tile_s"],
    )

    # 1. Strong Scaling — OpenMP threads (fixed 40 tiles = 41.94M px)
    omp_strong: Dict[int, Dict[str, float]] = {}
    for p in core_list:
        numba.set_num_threads(p)
        _run_omp_batch(in_mem_tiles, 5)  # warm caches
        runs = [_run_omp_batch(in_mem_tiles, strong_omp_tiles) for _ in range(repeats)]
        omp_strong[p] = {"median": float(np.median(runs)), "std": float(np.std(runs)), "min": float(min(runs))}
        LOGGER.info("[Strong-OMP] P=%d threads | %d tiles (%.2fM px) | median=%.4fs ± %.4fs", p, strong_omp_tiles, strong_omp_tiles * tile_px_area / 1e6, omp_strong[p]["median"], omp_strong[p]["std"])

    # 2. Weak Scaling — OpenMP threads (10 tiles = 10.49M px per thread)
    omp_weak: Dict[int, Dict[str, float]] = {}
    for p in core_list:
        numba.set_num_threads(p)
        n_tiles = weak_omp_tiles_per_core * p
        runs = [_run_omp_batch(in_mem_tiles, n_tiles) for _ in range(repeats)]
        omp_weak[p] = {"median": float(np.median(runs)), "std": float(np.std(runs)), "n_tiles": float(n_tiles)}
        LOGGER.info("[Weak-OMP]   P=%d threads | %d tiles (%.2fM px) | median=%.4fs ± %.4fs", p, n_tiles, n_tiles * tile_px_area / 1e6, omp_weak[p]["median"], omp_weak[p]["std"])

    # 3. Strong & Weak Scaling — Persistent Pre-Warmed Process Pool + Real Disk I/O
    mp_strong: Dict[int, Dict[str, float]] = {}
    mp_weak: Dict[int, Dict[str, float]] = {}
    mp_repeats = max(3, repeats - 1)
    for p in core_list:
        with concurrent.futures.ProcessPoolExecutor(max_workers=p, initializer=_bench_mp_worker_init) as pool:
            # Warm pool workers once before timing
            _measure_mp_pool_batch(pool, disk_pairs, p, p)
            s_runs = [_measure_mp_pool_batch(pool, disk_pairs, strong_mp_tiles, p) for _ in range(mp_repeats)]
            mp_strong[p] = {"median": float(np.median(s_runs)), "std": float(np.std(s_runs))}
            LOGGER.info("[Strong-MP]  P=%d workers | %d tiles (%.2fM px) | median=%.4fs ± %.4fs", p, strong_mp_tiles, strong_mp_tiles * tile_px_area / 1e6, mp_strong[p]["median"], mp_strong[p]["std"])

            wn = weak_mp_tiles_per_core * p
            w_runs = [_measure_mp_pool_batch(pool, disk_pairs, wn, p) for _ in range(mp_repeats)]
            mp_weak[p] = {"median": float(np.median(w_runs)), "std": float(np.std(w_runs)), "n_tiles": float(wn)}
            LOGGER.info("[Weak-MP]    P=%d workers | %d tiles (%.2fM px) | median=%.4fs ± %.4fs", p, wn, wn * tile_px_area / 1e6, mp_weak[p]["median"], mp_weak[p]["std"])

    # Build strong & weak scaling tables
    t1_omp_s = omp_strong[1]["median"]
    t1_mp_s = mp_strong[1]["median"]
    strong_rows: List[Dict[str, Any]] = []
    for p in core_list:
        os_sp = t1_omp_s / omp_strong[p]["median"]
        ms_sp = t1_mp_s / mp_strong[p]["median"]
        strong_rows.append(
            {
                "cores": p,
                "omp_pixels_m": round(strong_omp_tiles * tile_px_area / 1e6, 2),
                "omp_time_s": round(omp_strong[p]["median"], 4),
                "omp_std_s": round(omp_strong[p]["std"], 4),
                "omp_speedup": round(os_sp, 3),
                "omp_efficiency_pct": round(os_sp / p * 100.0, 2),
                "mp_pixels_m": round(strong_mp_tiles * tile_px_area / 1e6, 2),
                "mp_time_s": round(mp_strong[p]["median"], 4),
                "mp_std_s": round(mp_strong[p]["std"], 4),
                "mp_speedup": round(ms_sp, 3),
                "mp_efficiency_pct": round(ms_sp / p * 100.0, 2),
            }
        )

    t1_omp_w = omp_weak[1]["median"]
    t1_mp_w = mp_weak[1]["median"]
    weak_rows: List[Dict[str, Any]] = []
    for p in core_list:
        weak_rows.append(
            {
                "cores": p,
                "omp_pixels_m": round(omp_weak[p]["n_tiles"] * tile_px_area / 1e6, 2),
                "omp_time_s": round(omp_weak[p]["median"], 4),
                "omp_std_s": round(omp_weak[p]["std"], 4),
                "omp_weak_eff_pct": round(t1_omp_w / omp_weak[p]["median"] * 100.0, 2),
                "mp_pixels_m": round(mp_weak[p]["n_tiles"] * tile_px_area / 1e6, 2),
                "mp_time_s": round(mp_weak[p]["median"], 4),
                "mp_std_s": round(mp_weak[p]["std"], 4),
                "mp_weak_eff_pct": round(t1_mp_w / mp_weak[p]["median"] * 100.0, 2),
            }
        )

    # Calibrate analytical performance model strictly from P=1 baselines
    t_comp_per_px = t1_omp_s / (strong_omp_tiles * tile_px_area)
    t_io_per_px = overhead["t_io_rasterize_per_1m_px_s"] / tile_px_area
    t_merge_per_tile = overhead["t_merge_per_tile_s"]
    # Effective IPC dispatch residual measured from P=1 MP run minus modeled compute+IO+serial
    t_mp1_base = (t_comp_per_px + t_io_per_px) * (strong_mp_tiles * tile_px_area) + t_merge_per_tile * strong_mp_tiles
    t_ipc_per_tile = max(0.0, (t1_mp_s - t_mp1_base) / strong_mp_tiles)

    # Mild memory-bandwidth contention slope estimated from OpenMP P=4 point (non-negative, transparent)
    if 4 in omp_strong:
        raw_bw = (omp_strong[4]["median"] * 4.0 / t1_omp_s) - 1.0
        mem_bw_alpha = max(0.0, raw_bw / 3.0)
    else:
        mem_bw_alpha = 0.0

    # Amdahl serial fraction from Phase 2 end-to-end serial output (tiling + stage5 merge)
    if SERIAL_OUTPUT_PATH.exists():
        ser = json.loads(SERIAL_OUTPUT_PATH.read_text(encoding="utf-8"))
        st = ser["timings_s"]
        amdahl_s = (st["stage1_tiling_s"] + st["stage5_alerts_and_merge_s"]) / max(st["total_wall_time_s"], 1e-9)
    else:
        amdahl_s = 0.04

    model_rows: List[Dict[str, Any]] = []
    for p in core_list:
        for exp_name, mode, n_tiles, measured in (
            ("strong", "omp_in_mem", strong_omp_tiles, omp_strong[p]["median"]),
            ("weak", "omp_in_mem", int(omp_weak[p]["n_tiles"]), omp_weak[p]["median"]),
            ("strong", "mp_local", strong_mp_tiles, mp_strong[p]["median"]),
            ("weak", "mp_local", int(mp_weak[p]["n_tiles"]), mp_weak[p]["median"]),
        ):
            n_px = n_tiles * tile_px_area
            pred = predict_runtime(
                n_pixels=n_px,
                n_tiles=n_tiles,
                p_cores=p,
                mode=mode,
                t_comp_per_px=t_comp_per_px,
                t_io_per_px=t_io_per_px,
                t_merge_per_tile=t_merge_per_tile,
                t_ipc_per_tile=t_ipc_per_tile,
                mem_bw_alpha=mem_bw_alpha,
            )
            abs_err = abs(pred["t_pred_s"] - measured)
            rel_err_pct = abs_err / max(measured, 1e-9) * 100.0
            model_rows.append(
                {
                    "experiment": exp_name,
                    "mode": mode,
                    "cores": p,
                    "tiles": n_tiles,
                    "pixels_m": round(n_px / 1e6, 2),
                    "measured_s": round(measured, 4),
                    "predicted_s": round(pred["t_pred_s"], 4),
                    "t_compute_s": round(pred["t_compute_s"], 4),
                    "t_io_s": round(pred["t_io_s"], 4),
                    "t_comm_s": round(pred["t_comm_s"], 4),
                    "t_serial_s": round(pred["t_serial_s"], 4),
                    "abs_err_s": round(abs_err, 4),
                    "rel_err_pct": round(rel_err_pct, 2),
                }
            )

    fit_metrics = _r2_rmse_mape([r["measured_s"] for r in model_rows], [r["predicted_s"] for r in model_rows])
    LOGGER.info("Analytical Model Fit: R^2=%.4f | RMSE=%.4fs | MAPE=%.2f%%", fit_metrics["r2"], fit_metrics["rmse_s"], fit_metrics["mape_pct"])

    # Extrapolate all 11 districts of South Punjab
    projection = build_11_district_projection(
        t_comp_per_px=t_comp_per_px,
        t_io_per_px=t_io_per_px,
        t_merge_per_tile=t_merge_per_tile,
        t_ckpt_fsync_per_tile=overhead["t_ckpt_fsync_per_tile_s"],
        tables_dir=TABLES_DIR,
    )

    _write_csv(TABLES_DIR / "strong_scaling.csv", strong_rows)
    _write_csv(TABLES_DIR / "weak_scaling.csv", weak_rows)
    _write_csv(TABLES_DIR / "model_vs_actual.csv", model_rows)

    # Render all 4 high-resolution 300 DPI plots
    plot_strong_scaling(strong_rows, amdahl_s, PLOTS_DIR / "strong_scaling.png")
    plot_weak_scaling(weak_rows, PLOTS_DIR / "weak_scaling.png")
    plot_model_vs_actual(model_rows, fit_metrics, projection["cluster_configs"], PLOTS_DIR / "model_vs_actual.png")
    plot_ndvi_sample_map(PLOTS_DIR / "ndvi_sample_map.png")
    LOGGER.info("Saved 4 publication-quality 300 DPI plots into %s", PLOTS_DIR)

    summary_json = {
        "host": {
            "logical_cpus": os.cpu_count(),
            "numba_version": numba.__version__,
            "numba_threading_layer": layer_name,
            "repeats_omp": repeats,
            "repeats_mp": mp_repeats,
        },
        "model_parameters": {
            "t_comp_per_px_s": t_comp_per_px,
            "t_io_per_px_s": t_io_per_px,
            "t_merge_per_tile_s": t_merge_per_tile,
            "t_ckpt_fsync_per_tile_s": overhead["t_ckpt_fsync_per_tile_s"],
            "t_ipc_per_tile_s": t_ipc_per_tile,
            "mem_bw_alpha": mem_bw_alpha,
            "amdahl_serial_fraction": amdahl_s,
        },
        "model_fit": fit_metrics,
        "strong_scaling": strong_rows,
        "weak_scaling": weak_rows,
        "model_vs_actual": model_rows,
        "south_punjab_11_districts_projection": projection,
    }
    out_json = PROJECT_ROOT / "results" / "scaling_analysis.json"
    out_json.write_text(json.dumps(summary_json, indent=2), encoding="utf-8")

    # Print clean tables
    print("\n" + "=" * 96)
    print("STRONG SCALING SUMMARY (Fixed Problem Size)")
    print("=" * 96)
    print(f"{'Cores':>5} | {'OMP (s)':>9} {'Speedup':>8} {'Eff%':>7} | {'MP+IO (s)':>10} {'Speedup':>8} {'Eff%':>7}")
    print("-" * 96)
    for r in strong_rows:
        print(
            f"{r['cores']:>5} | {r['omp_time_s']:>9.4f} {r['omp_speedup']:>7.2f}x {r['omp_efficiency_pct']:>6.1f}% | "
            f"{r['mp_time_s']:>10.4f} {r['mp_speedup']:>7.2f}x {r['mp_efficiency_pct']:>6.1f}%"
        )
    print("=" * 96)
    print("WEAK SCALING SUMMARY (Fixed Work per Core)")
    print("=" * 96)
    print(f"{'Cores':>5} | {'OMP Mpx':>8} {'OMP (s)':>9} {'Eff%':>7} | {'MP Mpx':>7} {'MP+IO (s)':>10} {'Eff%':>7}")
    print("-" * 96)
    for r in weak_rows:
        print(
            f"{r['cores']:>5} | {r['omp_pixels_m']:>8.1f} {r['omp_time_s']:>9.4f} {r['omp_weak_eff_pct']:>6.1f}% | "
            f"{r['mp_pixels_m']:>7.1f} {r['mp_time_s']:>10.4f} {r['mp_weak_eff_pct']:>6.1f}%"
        )
    print("=" * 96)
    print(f"ANALYTICAL MODEL FIT: R^2 = {fit_metrics['r2']:.4f} | RMSE = {fit_metrics['rmse_s']:.4f}s | MAPE = {fit_metrics['mape_pct']:.2f}%")
    print(f"11-DISTRICT PROJECTION (~{projection['total_area_km2']:,} km^2, {projection['total_pixels_10m']/1e6:.1f}M px, {projection['total_tiles_1024px']} tiles):")
    for c in projection["cluster_configs"]:
        print(
            f"  {c['nodes_c6i_xlarge']:>2}x c6i.xlarge ({c['total_vcpus']:>2} vCPU): "
            f"GigE={c['total_gige_s']:>6.1f}s | IB={c['total_ib_s']:>6.1f}s | "
            f"weekly=${c['est_weekly_cost_usd']:.4f} | annual(52w)=${c['est_annual_52wk_cost_usd']:.2f}"
        )
    print("=" * 96)
    return summary_json


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase 3 scaling benchmarks, analytical model, and plots.")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--log-file", type=Path, default=LOGS_DIR / "scaling_analysis.log")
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
    run_scaling_analysis(repeats=args.repeats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
