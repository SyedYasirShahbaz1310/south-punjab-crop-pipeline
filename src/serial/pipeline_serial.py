"""Serial reference crop monitoring pipeline (Phase 2).

Executes all 5 stages strictly sequentially on a single thread/process to provide
the baseline ground-truth output (`results/serial_output.json`) and timing reference:
  1) Tiling          — split Sentinel-2 district rasters into configurable tiles
  2) Cloud Masking   — mask clouds, shadows, and invalid pixels via SCL band
  3) NDVI            — (NIR - Red) / (NIR + Red + 1e-8) in float64 reflectance
  4) Zonal Stats     — per-field & per-district mean, min, max, std via Chan-Welford
  5) Anomaly Alerts  — flag stressed fields with mean NDVI < threshold (default 0.25)

Usage:
    python src/serial/pipeline_serial.py
    python src/serial/pipeline_serial.py --tile-px 256 --stress-threshold 0.25
"""

from __future__ import annotations

import os

# Keep BLAS/OpenMP strictly single-threaded for an honest serial reference baseline
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    DEFAULT_PROCESSING_TILE_PX,
    DEFAULT_STRESS_NDVI_THRESHOLD,
    FIELDS_GEOJSON_PATH,
    MANIFEST_PATH,
    SERIAL_OUTPUT_PATH,
)
from src.pipeline_common import (
    MASK_CLOUD_OR_SHADOW,
    MASK_OTHER_INVALID,
    MASK_VALID,
    NDVI_EPS,
    SCL_MASK_LUT,
    aggregate_and_build_output,
    build_tile_tasks,
    load_district_metadata,
    new_stats_dict,
    rasterize_tile_fields,
    read_tile_bands,
    save_json_atomic,
)

LOGGER = logging.getLogger("pipeline_serial")


def stage_cloud_mask(
    b04: np.ndarray,
    b08: np.ndarray,
    scl: np.ndarray,
) -> Tuple[np.ndarray, int, int]:
    """Stage 2: classify invalid / cloud / shadow pixels using the SCL band."""
    mask_code = SCL_MASK_LUT[scl].copy()
    zero_pair = (b04 == 0) & (b08 == 0)
    mask_code[zero_pair & (mask_code == MASK_VALID)] = MASK_OTHER_INVALID

    cloud_masked = int(np.count_nonzero(mask_code == MASK_CLOUD_OR_SHADOW))
    other_masked = int(np.count_nonzero(mask_code == MASK_OTHER_INVALID))
    return mask_code, cloud_masked, other_masked


def stage_compute_ndvi(
    b04: np.ndarray,
    b08: np.ndarray,
    mask_code: np.ndarray,
    scale: float,
    offset: float,
) -> np.ndarray:
    """Stage 3: compute float64 NDVI = (NIR - Red) / (NIR + Red + 1e-8) on valid pixels."""
    red = np.maximum(0.0, b04.astype(np.float64) * scale + offset)
    nir = np.maximum(0.0, b08.astype(np.float64) * scale + offset)

    ndvi = np.full(b04.shape, np.nan, dtype=np.float64)
    valid = mask_code == MASK_VALID
    if np.any(valid):
        r_v = red[valid]
        n_v = nir[valid]
        ndvi[valid] = (n_v - r_v) / (n_v + r_v + NDVI_EPS)
    return ndvi


def _stats_from_array(
    vals: np.ndarray,
    cloud_masked: int,
    other_masked: int,
    total_count: int,
) -> Dict[str, Any]:
    """Compute exact Chan-Welford accumulator dictionary from a 1-D valid array."""
    acc = new_stats_dict()
    acc["cloud_masked_count"] = int(cloud_masked)
    acc["other_masked_count"] = int(other_masked)
    acc["total_count"] = int(total_count)
    n = int(vals.size)
    if n == 0:
        return acc
    mean_v = float(np.mean(vals, dtype=np.float64))
    diff = vals - mean_v
    m2_v = float(np.sum(diff * diff, dtype=np.float64))
    acc["count"] = n
    acc["mean"] = mean_v
    acc["m2"] = m2_v
    acc["min"] = float(np.min(vals))
    acc["max"] = float(np.max(vals))
    return acc


def stage_zonal_stats(
    ndvi: np.ndarray,
    mask_code: np.ndarray,
    label_grid: np.ndarray,
    field_ids: Sequence[str],
    cloud_masked: int,
    other_masked: int,
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    """Stage 4: compute tile-local district and per-field zonal statistics."""
    valid_mask = mask_code == MASK_VALID
    valid_vals = ndvi[valid_mask]
    district_stats = _stats_from_array(
        valid_vals,
        cloud_masked=cloud_masked,
        other_masked=other_masked,
        total_count=int(ndvi.size),
    )

    field_stats: Dict[str, Dict[str, Any]] = {}
    for idx, fid in enumerate(field_ids, start=1):
        in_field = label_grid == idx
        total_f = int(np.count_nonzero(in_field))
        if total_f == 0:
            continue
        f_mask = mask_code[in_field]
        f_cloud = int(np.count_nonzero(f_mask == MASK_CLOUD_OR_SHADOW))
        f_other = int(np.count_nonzero(f_mask == MASK_OTHER_INVALID))
        f_valid = ndvi[in_field][f_mask == MASK_VALID]
        field_stats[fid] = _stats_from_array(
            f_valid,
            cloud_masked=f_cloud,
            other_masked=f_other,
            total_count=total_f,
        )

    return district_stats, field_stats


def run_serial_pipeline(
    manifest_path: Path = MANIFEST_PATH,
    fields_geojson_path: Path = FIELDS_GEOJSON_PATH,
    output_path: Path = SERIAL_OUTPUT_PATH,
    tile_px: int = DEFAULT_PROCESSING_TILE_PX,
    stress_threshold: float = DEFAULT_STRESS_NDVI_THRESHOLD,
    districts_filter: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Execute the complete 5-stage serial reference pipeline."""
    t_total0 = time.perf_counter()

    # Stage 1: Load metadata & tile all rasters
    t0 = time.perf_counter()
    districts, field_props = load_district_metadata(manifest_path, fields_geojson_path, districts_filter)
    tasks, tile_fields_map = build_tile_tasks(districts, tile_px)
    t_tiling = time.perf_counter() - t0
    LOGGER.info("Stage 1 [Tiling]: %d districts -> %d tiles (%dx%d px) in %.3fs", len(districts), len(tasks), tile_px, tile_px, t_tiling)

    t_io = 0.0
    t_mask = 0.0
    t_ndvi = 0.0
    t_zonal = 0.0
    tile_results: Dict[str, Dict[str, Any]] = {}

    for task in tasks:
        t_a = time.perf_counter()
        b04, b08, scl, tile_transform = read_tile_bands(task)
        label_grid, field_ids = rasterize_tile_fields(
            tile_fields_map[task.tile_id],
            height=task.height,
            width=task.width,
            tile_transform=tile_transform,
        )
        t_io += time.perf_counter() - t_a

        # Stage 2: Cloud Masking
        t_b = time.perf_counter()
        mask_code, cloud_masked, other_masked = stage_cloud_mask(b04, b08, scl)
        t_mask += time.perf_counter() - t_b

        # Stage 3: NDVI Computation
        t_c = time.perf_counter()
        ndvi = stage_compute_ndvi(b04, b08, mask_code, task.reflectance_scale, task.reflectance_offset)
        t_ndvi += time.perf_counter() - t_c

        # Stage 4: Zonal Statistics
        t_d = time.perf_counter()
        d_stats, f_stats = stage_zonal_stats(ndvi, mask_code, label_grid, field_ids, cloud_masked, other_masked)
        t_zonal += time.perf_counter() - t_d

        tile_results[task.tile_id] = {
            "tile_id": task.tile_id,
            "district_slug": task.district_slug,
            "district_stats": d_stats,
            "field_stats": f_stats,
        }

    LOGGER.info(
        "Stage 2 [Cloud Masking]: %.4fs | Stage 3 [NDVI]: %.4fs | Stage 4 [Zonal Stats]: %.4fs | Raster+Vector I/O: %.4fs",
        t_mask,
        t_ndvi,
        t_zonal,
        t_io,
    )

    # Stage 5: Aggregate & Anomaly Alert Generation
    t_e = time.perf_counter()
    stage_timings = {
        "stage1_tiling_s": t_tiling,
        "io_read_and_rasterize_s": t_io,
        "stage2_cloud_masking_s": t_mask,
        "stage3_ndvi_s": t_ndvi,
        "stage4_zonal_stats_s": t_zonal,
    }
    execution_meta = {
        "mode": "serial",
        "execution_backend": "numpy_single_thread",
        "worker_processes": 1,
        "threads_per_worker": 1,
        "mpi_world_size": 1,
        "numba_enabled": False,
        "resumed_from_checkpoint": False,
        "skipped_tiles_from_checkpoint": 0,
        "computed_tiles": len(tasks),
    }
    output = aggregate_and_build_output(
        districts=districts,
        field_props_by_id=field_props,
        tile_results=tile_results,
        tile_px=tile_px,
        stress_threshold=stress_threshold,
        execution_meta=execution_meta,
        stage_timings_s=stage_timings,
        total_wall_time_s=0.0,
    )
    t_alert = time.perf_counter() - t_e
    total_wall = time.perf_counter() - t_total0
    output["timings_s"]["stage5_alerts_and_merge_s"] = round(t_alert, 6)
    output["timings_s"]["total_wall_time_s"] = round(total_wall, 6)

    save_json_atomic(output_path, output)
    LOGGER.info("Stage 5 [Anomaly Alerts]: %.4fs | Total wall time: %.4fs | Saved -> %s", t_alert, total_wall, output_path)
    return output


def print_summary(output: Dict[str, Any]) -> None:
    s = output["summary"]
    t = output["timings_s"]
    print("\n" + "=" * 90)
    print("SERIAL REFERENCE PIPELINE SUMMARY")
    print("=" * 90)
    print(f"{'District':<18} {'Pixels':>10} {'Valid':>10} {'Cloud%':>8} {'MeanNDVI':>9} {'StdNDVI':>9} {'Flagged':>8}")
    print("-" * 90)
    for d in output["districts"]:
        mn = f"{d['mean_ndvi']:.4f}" if d["mean_ndvi"] is not None else "N/A"
        sd = f"{d['std_ndvi']:.4f}" if d["std_ndvi"] is not None else "N/A"
        print(
            f"{d['district']:<18} {d['total_pixel_count']:>10,} {d['valid_pixel_count']:>10,} "
            f"{d['cloud_masked_pct']:>8.2f} {mn:>9} {sd:>9} {d['flagged_field_count']:>8}"
        )
    print("-" * 90)
    print(
        f"Fields: {s['field_count']} | healthy={s['healthy_count']} watch={s['watch_count']} "
        f"stressed={s['stressed_count']} critical={s['critical_stress_count']} no_data={s['no_valid_data_count']}"
    )
    print(
        f"Timings: total={t['total_wall_time_s']:.3f}s | tiling={t['stage1_tiling_s']:.3f}s "
        f"io={t['io_read_and_rasterize_s']:.3f}s mask={t['stage2_cloud_masking_s']:.3f}s "
        f"ndvi={t['stage3_ndvi_s']:.3f}s zonal={t['stage4_zonal_stats_s']:.3f}s alerts={t['stage5_alerts_and_merge_s']:.3f}s"
    )
    print("=" * 90)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the 5-stage serial reference crop monitoring pipeline.")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--polygons", type=Path, default=FIELDS_GEOJSON_PATH)
    parser.add_argument("--output", type=Path, default=SERIAL_OUTPUT_PATH)
    parser.add_argument("--tile-px", type=int, default=DEFAULT_PROCESSING_TILE_PX)
    parser.add_argument("--stress-threshold", type=float, default=DEFAULT_STRESS_NDVI_THRESHOLD)
    parser.add_argument("--districts", nargs="+", default=None)
    parser.add_argument("--log-file", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    handlers: List[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if args.log_file is not None:
        args.log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(args.log_file, mode="w", encoding="utf-8"))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
    )
    output = run_serial_pipeline(
        manifest_path=args.manifest,
        fields_geojson_path=args.polygons,
        output_path=args.output,
        tile_px=args.tile_px,
        stress_threshold=args.stress_threshold,
        districts_filter=args.districts,
    )
    print_summary(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
