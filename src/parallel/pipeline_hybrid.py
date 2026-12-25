"""Hybrid parallel crop monitoring pipeline (Phase 2).

Combines two complementary programming models:
  1) Inter-node / inter-process parallelism:
     - Primary: `mpi4py` dynamic master-worker coordinator (rank 0 dispatches
       tiles on demand via tagged send/recv, balancing irregular cloud cover
       and polygon density across worker ranks 1..P-1).
     - Automatic local fallback: when `mpi4py` is unavailable or launched with
       a single MPI rank (e.g., a workstation without MS-MPI), runs the exact
       same LPT dynamic master-worker queue over `ProcessPoolExecutor` and
       explicitly reports `execution_backend = "multiprocessing_dynamic_master_worker"`.
  2) Intra-node shared-memory parallelism:
     - Numba `@njit(parallel=True)` (`prange`) kernels backed by OpenMP (`omp`)
       for pixel-level SCL cloud masking, NDVI computation, district statistics,
       and race-free per-field zonal statistics.

Supports durable atomic per-tile checkpointing (`src/parallel/checkpoint.py`),
seamless `--resume` recovery, and controlled crash injection for fault-tolerance
testing (`--simulate-crash-at-tile`, `--simulate-corrupt-tmp`).

Usage:
    # Single workstation (multiprocessing dynamic master-worker + Numba OpenMP)
    python src/parallel/pipeline_hybrid.py --workers 2 --numba-threads 2

    # Multi-node / MPI cluster (true mpi4py dynamic master-worker + Numba OpenMP)
    mpiexec -n 4 python src/parallel/pipeline_hybrid.py --numba-threads 2
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numba
import numpy as np
from numba import njit, prange

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    DEFAULT_CHECKPOINT_DIR,
    DEFAULT_PROCESSING_TILE_PX,
    DEFAULT_STRESS_NDVI_THRESHOLD,
    FIELDS_GEOJSON_PATH,
    MANIFEST_PATH,
    PARALLEL_OUTPUT_PATH,
)
from src.parallel.checkpoint import CheckpointManager
from src.parallel.kernels import (
    cloud_mask_and_ndvi_numba,
    compute_label_bboxes_numba,
    configure_and_warmup_numba,
    district_stats_numba,
    fields_zonal_stats_numba,
)
from src.pipeline_common import (
    MASK_CLOUD_OR_SHADOW,
    MASK_OTHER_INVALID,
    MASK_VALID,
    NDVI_EPS,
    SCL_MASK_LUT,
    TileTask,
    aggregate_and_build_output,
    build_tile_tasks,
    compute_run_fingerprint,
    load_district_metadata,
    new_stats_dict,
    rasterize_tile_fields,
    read_tile_bands,
    save_json_atomic,
)

LOGGER = logging.getLogger("pipeline_hybrid")

# MPI message tags
TAG_TASK = 1
TAG_RESULT = 2
TAG_STOP = 3

# Optional mpi4py import
try:
    from mpi4py import MPI  # type: ignore[import-not-found]
except ImportError:
    MPI = None


# ---------------------------------------------------------------------------
# Tile worker wrapper calling Numba OpenMP kernels (src.parallel.kernels)
# ---------------------------------------------------------------------------


def process_single_tile_numba(
    task: TileTask,
    tile_fields: Sequence[Dict[str, Any]],
    worker_id: str,
) -> Dict[str, Any]:
    """Execute Stages 2–4 for one tile using Numba OpenMP-backed kernels."""
    t_total0 = time.perf_counter()

    t_io0 = time.perf_counter()
    b04, b08, scl, tile_transform = read_tile_bands(task)
    label_grid, field_ids = rasterize_tile_fields(
        tile_fields,
        height=task.height,
        width=task.width,
        tile_transform=tile_transform,
    )
    t_io = time.perf_counter() - t_io0

    t_mn0 = time.perf_counter()
    mask_code, ndvi, _, cloud_masked, other_masked = cloud_mask_and_ndvi_numba(
        b04,
        b08,
        scl,
        SCL_MASK_LUT,
        task.reflectance_scale,
        task.reflectance_offset,
        NDVI_EPS,
    )
    t_mask_ndvi = time.perf_counter() - t_mn0

    t_z0 = time.perf_counter()
    d_cnt, d_mean, d_m2, d_min, d_max = district_stats_numba(ndvi, mask_code)
    district_stats = new_stats_dict()
    district_stats["cloud_masked_count"] = int(cloud_masked)
    district_stats["other_masked_count"] = int(other_masked)
    district_stats["total_count"] = int(task.width * task.height)
    if d_cnt > 0:
        district_stats["count"] = int(d_cnt)
        district_stats["mean"] = float(d_mean)
        district_stats["m2"] = float(d_m2)
        district_stats["min"] = float(d_min)
        district_stats["max"] = float(d_max)

    field_stats: Dict[str, Dict[str, Any]] = {}
    if field_ids:
        bboxes = compute_label_bboxes_numba(label_grid, len(field_ids))
        counts, means, m2s, mins, maxs, f_cm, f_om, totals = fields_zonal_stats_numba(
            ndvi, mask_code, label_grid, bboxes
        )
        for idx, fid in enumerate(field_ids):
            tot = int(totals[idx])
            if tot == 0:
                continue
            acc = new_stats_dict()
            acc["cloud_masked_count"] = int(f_cm[idx])
            acc["other_masked_count"] = int(f_om[idx])
            acc["total_count"] = tot
            cnt = int(counts[idx])
            if cnt > 0:
                acc["count"] = cnt
                acc["mean"] = float(means[idx])
                acc["m2"] = float(m2s[idx])
                acc["min"] = float(mins[idx])
                acc["max"] = float(maxs[idx])
            field_stats[fid] = acc
    t_zonal = time.perf_counter() - t_z0

    return {
        "tile_id": task.tile_id,
        "district_slug": task.district_slug,
        "district_stats": district_stats,
        "field_stats": field_stats,
        "meta": {
            "worker_id": worker_id,
            "pid": os.getpid(),
            "io_s": round(t_io, 6),
            "mask_ndvi_s": round(t_mask_ndvi, 6),
            "zonal_s": round(t_zonal, 6),
            "compute_total_s": round(time.perf_counter() - t_total0, 6),
        },
    }


# ---------------------------------------------------------------------------
# Multiprocessing worker pool initializer & entry point
# ---------------------------------------------------------------------------

_WORKER_THREADS = 1
_WORKER_LAYER = "unknown"


def _mp_worker_init(numba_threads: int) -> None:
    global _WORKER_THREADS, _WORKER_LAYER
    os.environ.setdefault("NUMBA_THREADING_LAYER", "omp")
    _WORKER_THREADS, _WORKER_LAYER = configure_and_warmup_numba(numba_threads)


def _mp_worker_exec(payload: Tuple[TileTask, List[Dict[str, Any]]]) -> Tuple[Dict[str, Any], int, str]:
    task, tile_fields = payload
    worker_id = f"mp_pid_{os.getpid()}"
    res = process_single_tile_numba(task, tile_fields, worker_id=worker_id)
    return res, _WORKER_THREADS, _WORKER_LAYER


def _inject_corruption_artifacts(ckpt: CheckpointManager, completed_ids: Sequence[str]) -> None:
    """Inject one stale `.tmp` file and corrupt one committed JSON payload for FT tests."""
    # 1. Stale truncated temp write simulating crash mid-flush
    stale_tmp = ckpt.tiles_dir / "SIM_CRASH_PARTIAL.json.tmp.99999"
    stale_tmp.write_text('{"schema_version": "1.0", "payload": {"trunc', encoding="utf-8")
    LOGGER.critical("[FaultInjection] Wrote simulated partial temp file: %s", stale_tmp.name)

    # 2. Bit-flip/corrupt one committed checkpoint file to prove SHA-256 quarantine
    if completed_ids:
        victim_id = completed_ids[-1]
        victim_path = ckpt.tiles_dir / f"{victim_id}.json"
        if victim_path.exists():
            data = json.loads(victim_path.read_text(encoding="utf-8"))
            data["payload"]["district_stats"]["cloud_masked_count"] = (
                int(data["payload"]["district_stats"]["cloud_masked_count"]) + 999
            )
            victim_path.write_text(json.dumps(data, sort_keys=True), encoding="utf-8")
            LOGGER.critical(
                "[FaultInjection] Corrupted committed checkpoint %s (SHA-256 mismatch injected).",
                victim_path.name,
            )


def _run_mp_coordinator(
    pending_tasks: List[TileTask],
    tile_fields_map: Mapping[str, List[Dict[str, Any]]],
    tile_results: Dict[str, Dict[str, Any]],
    ckpt: CheckpointManager,
    total_tiles: int,
    skipped_count: int,
    workers: int,
    numba_threads: int,
    simulate_crash_at_tile: Optional[int],
    simulate_corrupt_tmp: bool,
) -> Tuple[bool, int, str, Dict[str, Dict[str, Any]]]:
    """Dynamic master-worker loop over ProcessPoolExecutor (LPT ordering)."""
    newly_completed_ids: List[str] = []
    worker_stats: Dict[str, Dict[str, Any]] = {}
    actual_threads = numba_threads
    actual_layer = "omp"
    crashed = False

    if not pending_tasks:
        return False, actual_threads, actual_layer, worker_stats

    task_iter = iter(pending_tasks)
    in_flight: Dict[concurrent.futures.Future[Any], TileTask] = {}

    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers,
        initializer=_mp_worker_init,
        initargs=(numba_threads,),
    ) as pool:
        # Prime each worker with one task
        for _ in range(min(workers, len(pending_tasks))):
            t = next(task_iter, None)
            if t is None:
                break
            fut = pool.submit(_mp_worker_exec, (t, tile_fields_map[t.tile_id]))
            in_flight[fut] = t

        while in_flight:
            done, _ = concurrent.futures.wait(
                list(in_flight.keys()),
                return_when=concurrent.futures.FIRST_COMPLETED,
            )
            for fut in done:
                task = in_flight.pop(fut)
                res, w_threads, w_layer = fut.result()
                actual_threads = w_threads
                actual_layer = w_layer

                tile_results[task.tile_id] = res
                ckpt.save_tile(task.tile_id, res)
                newly_completed_ids.append(task.tile_id)

                w_id = str(res["meta"]["worker_id"])
                ws = worker_stats.setdefault(w_id, {"tiles_processed": 0, "total_compute_s": 0.0})
                ws["tiles_processed"] += 1
                ws["total_compute_s"] = round(ws["total_compute_s"] + float(res["meta"]["compute_total_s"]), 6)

                ckpt.write_state(
                    status="running",
                    total_tiles=total_tiles,
                    completed_tiles=len(tile_results),
                    skipped_tiles=skipped_count,
                )

                if simulate_crash_at_tile is not None and len(tile_results) >= simulate_crash_at_tile:
                    crashed = True
                    LOGGER.critical(
                        "[SIMULATED CRASH] Worker %s crashed after committing %d/%d tiles (tile=%s).",
                        w_id,
                        len(tile_results),
                        total_tiles,
                        task.tile_id,
                    )
                    if simulate_corrupt_tmp:
                        _inject_corruption_artifacts(ckpt, newly_completed_ids)
                    # Cancel queued futures and stop dispatching
                    for pending_fut in list(in_flight.keys()):
                        pending_fut.cancel()
                    in_flight.clear()
                    ckpt.write_state(
                        status="crashed",
                        total_tiles=total_tiles,
                        completed_tiles=len(tile_results),
                        skipped_tiles=skipped_count,
                        extra={"crash_tile_id": task.tile_id, "crash_worker_id": w_id},
                    )
                    break

                if not crashed:
                    next_task = next(task_iter, None)
                    if next_task is not None:
                        next_fut = pool.submit(_mp_worker_exec, (next_task, tile_fields_map[next_task.tile_id]))
                        in_flight[next_fut] = next_task

    return crashed, actual_threads, actual_layer, worker_stats


# ---------------------------------------------------------------------------
# True mpi4py dynamic master-worker coordinator & worker loop
# ---------------------------------------------------------------------------


def _run_mpi_worker(comm: Any, rank: int, numba_threads: int) -> None:
    """MPI worker rank: warm up Numba OpenMP once, then pull tiles dynamically."""
    os.environ.setdefault("NUMBA_THREADING_LAYER", "omp")
    actual_threads, actual_layer = configure_and_warmup_numba(numba_threads)
    status = MPI.Status()
    while True:
        msg = comm.recv(source=0, tag=MPI.ANY_TAG, status=status)
        tag = status.Get_tag()
        if tag == TAG_STOP:
            break
        task, tile_fields = msg
        res = process_single_tile_numba(task, tile_fields, worker_id=f"mpi_rank_{rank}")
        comm.send((res, actual_threads, actual_layer), dest=0, tag=TAG_RESULT)


def _run_mpi_coordinator(
    comm: Any,
    pending_tasks: List[TileTask],
    tile_fields_map: Mapping[str, List[Dict[str, Any]]],
    tile_results: Dict[str, Dict[str, Any]],
    ckpt: CheckpointManager,
    total_tiles: int,
    skipped_count: int,
    numba_threads: int,
    simulate_crash_at_tile: Optional[int],
    simulate_corrupt_tmp: bool,
) -> Tuple[bool, int, str, Dict[str, Dict[str, Any]]]:
    """MPI rank 0 dynamic master-worker scheduler with atomic per-tile checkpointing."""
    world_size = comm.Get_size()
    num_workers = world_size - 1
    task_iter = iter(pending_tasks)
    active_workers = 0
    newly_completed_ids: List[str] = []
    worker_stats: Dict[str, Dict[str, Any]] = {}
    actual_threads = numba_threads
    actual_layer = "omp"
    crashed = False

    # Initial dispatch
    for w_rank in range(1, world_size):
        t = next(task_iter, None)
        if t is not None:
            comm.send((t, tile_fields_map[t.tile_id]), dest=w_rank, tag=TAG_TASK)
            active_workers += 1
        else:
            comm.send(None, dest=w_rank, tag=TAG_STOP)

    status = MPI.Status()
    while active_workers > 0:
        res, w_threads, w_layer = comm.recv(source=MPI.ANY_SOURCE, tag=TAG_RESULT, status=status)
        src_rank = status.Get_source()
        active_workers -= 1
        actual_threads = w_threads
        actual_layer = w_layer

        tid = str(res["tile_id"])
        tile_results[tid] = res
        ckpt.save_tile(tid, res)
        newly_completed_ids.append(tid)

        w_id = str(res["meta"]["worker_id"])
        ws = worker_stats.setdefault(w_id, {"tiles_processed": 0, "total_compute_s": 0.0})
        ws["tiles_processed"] += 1
        ws["total_compute_s"] = round(ws["total_compute_s"] + float(res["meta"]["compute_total_s"]), 6)

        ckpt.write_state(
            status="running",
            total_tiles=total_tiles,
            completed_tiles=len(tile_results),
            skipped_tiles=skipped_count,
        )

        if not crashed and simulate_crash_at_tile is not None and len(tile_results) >= simulate_crash_at_tile:
            crashed = True
            LOGGER.critical(
                "[SIMULATED CRASH] MPI worker rank %d crashed after committing %d/%d tiles (tile=%s).",
                src_rank,
                len(tile_results),
                total_tiles,
                tid,
            )
            if simulate_corrupt_tmp:
                _inject_corruption_artifacts(ckpt, newly_completed_ids)
            ckpt.write_state(
                status="crashed",
                total_tiles=total_tiles,
                completed_tiles=len(tile_results),
                skipped_tiles=skipped_count,
                extra={"crash_tile_id": tid, "crash_worker_id": w_id},
            )
            comm.send(None, dest=src_rank, tag=TAG_STOP)
            # Drain remaining in-flight workers cleanly then stop them
            continue

        if crashed:
            comm.send(None, dest=src_rank, tag=TAG_STOP)
        else:
            next_task = next(task_iter, None)
            if next_task is not None:
                comm.send((next_task, tile_fields_map[next_task.tile_id]), dest=src_rank, tag=TAG_TASK)
                active_workers += 1
            else:
                comm.send(None, dest=src_rank, tag=TAG_STOP)

    return crashed, actual_threads, actual_layer, worker_stats


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Hybrid MPI + Numba OpenMP crop monitoring pipeline.")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--polygons", type=Path, default=FIELDS_GEOJSON_PATH)
    parser.add_argument("--output", type=Path, default=PARALLEL_OUTPUT_PATH)
    parser.add_argument("--tile-px", type=int, default=DEFAULT_PROCESSING_TILE_PX)
    parser.add_argument("--stress-threshold", type=float, default=DEFAULT_STRESS_NDVI_THRESHOLD)
    parser.add_argument("--workers", type=int, default=2, help="Worker processes for non-MPI local fallback.")
    parser.add_argument("--numba-threads", type=int, default=2, help="OpenMP/Numba threads per worker process.")
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--resume", action="store_true", help="Resume from valid atomic checkpoints.")
    parser.add_argument("--fresh", action="store_true", help="Clear checkpoint directory before running.")
    parser.add_argument("--simulate-crash-at-tile", type=int, default=None, help="Inject a mid-run worker crash after N committed tiles.")
    parser.add_argument("--simulate-corrupt-tmp", action="store_true", help="Also leave a partial .tmp and corrupt 1 JSON file on simulated crash.")
    parser.add_argument("--districts", nargs="+", default=None)
    parser.add_argument("--log-file", type=Path, default=None)
    return parser.parse_args(argv)


def _configure_logging(log_file: Optional[Path]) -> None:
    handlers: List[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, mode="w", encoding="utf-8"))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
    )


def print_summary(output: Dict[str, Any]) -> None:
    ex = output["execution"]
    s = output["summary"]
    t = output["timings_s"]
    print("\n" + "=" * 92)
    print(f"HYBRID PARALLEL PIPELINE SUMMARY ({ex['execution_backend']})")
    print("=" * 92)
    print(
        f"Workers: {ex['worker_processes']} | Numba threads/worker: {ex['threads_per_worker']} "
        f"(layer={ex['numba_threading_layer']}) | MPI world={ex['mpi_world_size']}"
    )
    print(
        f"Tiles: total={output['parameters']['tile_count']} | "
        f"skipped_from_ckpt={ex['skipped_tiles_from_checkpoint']} | computed={ex['computed_tiles']}"
    )
    if ex.get("worker_stats"):
        load_str = " | ".join(
            f"{wid}: {st['tiles_processed']} tiles ({st['total_compute_s']:.3f}s)"
            for wid, st in sorted(ex["worker_stats"].items())
        )
        print(f"Worker Load Balance: {load_str}")
    print("-" * 92)
    print(f"{'District':<18} {'Pixels':>10} {'Valid':>10} {'Cloud%':>8} {'MeanNDVI':>9} {'StdNDVI':>9} {'Flagged':>8}")
    print("-" * 92)
    for d in output["districts"]:
        mn = f"{d['mean_ndvi']:.4f}" if d["mean_ndvi"] is not None else "N/A"
        sd = f"{d['std_ndvi']:.4f}" if d["std_ndvi"] is not None else "N/A"
        print(
            f"{d['district']:<18} {d['total_pixel_count']:>10,} {d['valid_pixel_count']:>10,} "
            f"{d['cloud_masked_pct']:>8.2f} {mn:>9} {sd:>9} {d['flagged_field_count']:>8}"
        )
    print("-" * 92)
    print(
        f"Fields: {s['field_count']} | healthy={s['healthy_count']} watch={s['watch_count']} "
        f"stressed={s['stressed_count']} critical={s['critical_stress_count']} no_data={s['no_valid_data_count']}"
    )
    print(
        f"Total wall time: {t['total_wall_time_s']:.3f}s | tiling={t['stage1_tiling_s']:.3f}s | "
        f"dispatch+compute={t['parallel_dispatch_and_compute_s']:.3f}s | merge+alerts={t['stage5_alerts_and_merge_s']:.3f}s"
    )
    print("=" * 92)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    os.environ.setdefault("NUMBA_THREADING_LAYER", "omp")

    comm = MPI.COMM_WORLD if MPI is not None else None
    rank = int(comm.Get_rank()) if comm is not None else 0
    world_size = int(comm.Get_size()) if comm is not None else 1
    use_mpi = comm is not None and world_size >= 2

    if use_mpi and rank != 0:
        _run_mpi_worker(comm, rank, args.numba_threads)
        return 0

    _configure_logging(args.log_file)
    t_total0 = time.perf_counter()

    # Stage 1: Load district metadata & build tile plan
    t0 = time.perf_counter()
    districts, field_props = load_district_metadata(args.manifest, args.polygons, args.districts)
    all_tasks, tile_fields_map = build_tile_tasks(districts, args.tile_px)
    # Longest Processing Time first (LPT): polygon-dense tiles dispatched first
    all_tasks.sort(key=lambda tk: (-tk.estimated_fields, tk.tile_id))
    t_tiling = time.perf_counter() - t0

    fingerprint = compute_run_fingerprint(districts, args.tile_px, args.stress_threshold)
    ckpt = CheckpointManager(args.checkpoint_dir, run_fingerprint=fingerprint)

    tile_results: Dict[str, Dict[str, Any]] = {}
    recovery_report: Dict[str, Any] = {
        "valid_loaded": 0,
        "cleaned_tmp_files": [],
        "quarantined_files": [],
        "fingerprint_mismatch_count": 0,
    }

    if args.fresh and not args.resume:
        ckpt.clear()
    elif args.resume:
        tile_results, recovery_report = ckpt.load_completed()
    else:
        # Clean run by default avoids accidentally picking up unrelated checkpoints
        ckpt.clear()

    skipped_count = len(tile_results)
    pending_tasks = [tk for tk in all_tasks if tk.tile_id not in tile_results]
    backend_name = "mpi4py_dynamic_master_worker" if use_mpi else "multiprocessing_dynamic_master_worker"
    effective_workers = (world_size - 1) if use_mpi else max(1, int(args.workers))

    LOGGER.info(
        "Hybrid pipeline start | backend=%s | workers=%d | numba_threads=%d | tiles=%d (skipped=%d, pending=%d)",
        backend_name,
        effective_workers,
        args.numba_threads,
        len(all_tasks),
        skipped_count,
        len(pending_tasks),
    )

    ckpt.write_state(
        status="running",
        total_tiles=len(all_tasks),
        completed_tiles=skipped_count,
        skipped_tiles=skipped_count,
    )

    # Stages 2, 3, 4: Dynamic master-worker dispatch + Numba OpenMP kernels
    t_disp0 = time.perf_counter()
    if use_mpi:
        crashed, actual_threads, actual_layer, worker_stats = _run_mpi_coordinator(
            comm=comm,
            pending_tasks=pending_tasks,
            tile_fields_map=tile_fields_map,
            tile_results=tile_results,
            ckpt=ckpt,
            total_tiles=len(all_tasks),
            skipped_count=skipped_count,
            numba_threads=args.numba_threads,
            simulate_crash_at_tile=args.simulate_crash_at_tile,
            simulate_corrupt_tmp=args.simulate_corrupt_tmp,
        )
    else:
        crashed, actual_threads, actual_layer, worker_stats = _run_mp_coordinator(
            pending_tasks=pending_tasks,
            tile_fields_map=tile_fields_map,
            tile_results=tile_results,
            ckpt=ckpt,
            total_tiles=len(all_tasks),
            skipped_count=skipped_count,
            workers=effective_workers,
            numba_threads=args.numba_threads,
            simulate_crash_at_tile=args.simulate_crash_at_tile,
            simulate_corrupt_tmp=args.simulate_corrupt_tmp,
        )
    t_dispatch = time.perf_counter() - t_disp0

    if crashed:
        LOGGER.error(
            "Pipeline aborted due to simulated worker crash. Checkpoints preserved at %s (%d/%d tiles committed).",
            args.checkpoint_dir,
            len(tile_results),
            len(all_tasks),
        )
        return 42

    # Stage 5: Aggregate Chan-Welford tile accumulators & generate anomaly alerts
    t_merge0 = time.perf_counter()
    computed_now = len(tile_results) - skipped_count
    sum_io = sum(float(r.get("meta", {}).get("io_s", 0.0)) for r in tile_results.values())
    sum_mn = sum(float(r.get("meta", {}).get("mask_ndvi_s", 0.0)) for r in tile_results.values())
    sum_z = sum(float(r.get("meta", {}).get("zonal_s", 0.0)) for r in tile_results.values())

    stage_timings = {
        "stage1_tiling_s": t_tiling,
        "parallel_dispatch_and_compute_s": t_dispatch,
        "worker_sum_io_s": sum_io,
        "worker_sum_mask_ndvi_s": sum_mn,
        "worker_sum_zonal_s": sum_z,
    }
    execution_meta = {
        "mode": "hybrid_parallel",
        "execution_backend": backend_name,
        "worker_processes": effective_workers,
        "threads_per_worker": actual_threads,
        "numba_threading_layer": actual_layer,
        "mpi_world_size": world_size,
        "mpi_available": MPI is not None,
        "numba_enabled": True,
        "resumed_from_checkpoint": bool(args.resume),
        "skipped_tiles_from_checkpoint": skipped_count,
        "computed_tiles": computed_now,
        "checkpoint_dir": str(args.checkpoint_dir),
        "checkpoint_recovery": recovery_report,
        "worker_stats": worker_stats,
    }
    output = aggregate_and_build_output(
        districts=districts,
        field_props_by_id=field_props,
        tile_results=tile_results,
        tile_px=args.tile_px,
        stress_threshold=args.stress_threshold,
        execution_meta=execution_meta,
        stage_timings_s=stage_timings,
        total_wall_time_s=0.0,
    )
    t_merge = time.perf_counter() - t_merge0
    total_wall = time.perf_counter() - t_total0
    output["timings_s"]["stage5_alerts_and_merge_s"] = round(t_merge, 6)
    output["timings_s"]["total_wall_time_s"] = round(total_wall, 6)

    save_json_atomic(args.output, output)
    ckpt.write_state(
        status="completed",
        total_tiles=len(all_tasks),
        completed_tiles=len(tile_results),
        skipped_tiles=skipped_count,
    )
    LOGGER.info("Hybrid pipeline completed cleanly in %.3fs | Saved -> %s", total_wall, args.output)
    print_summary(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
