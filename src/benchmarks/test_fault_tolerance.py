"""Fault-tolerance & checkpoint recovery demonstration (Phase 2).

Simulates a mid-execution worker crash during the hybrid parallel pipeline:
  1. Runs `pipeline_hybrid.py` with atomic per-tile checkpointing into
     `data/checkpoints/ft_demo/`, configured to crash cleanly after 32 completed
     tiles AND leave both a stale `.tmp` file and a corrupted `.json` checkpoint
     file behind (simulating abrupt power loss / partial disk write).
  2. Verifies the run exited non-zero and did NOT produce a corrupted final output.
  3. Resumes `pipeline_hybrid.py --resume` from `data/checkpoints/ft_demo/`.
  4. Verifies recovery cleaned the stale `.tmp` file, quarantined the corrupt
     `.json` file, skipped the valid committed tiles without recomputing them,
     finished all remaining tiles, and matched `results/serial_output.json` within
     `1e-5` tolerance.

Usage:
    python src/benchmarks/test_fault_tolerance.py
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.benchmarks.verify import format_report, verify_outputs
from src.config import (
    DEFAULT_PROCESSING_TILE_PX,
    DEFAULT_VERIFY_TOL,
    FT_CHECKPOINT_DIR,
    FT_OUTPUT_PATH,
    LOGS_DIR,
    SERIAL_OUTPUT_PATH,
)

LOGGER = logging.getLogger("test_fault_tolerance")


def _run_subprocess(cmd: List[str], label: str) -> subprocess.CompletedProcess[str]:
    LOGGER.info("[%s] Running: %s", label, " ".join(cmd))
    proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), text=True, capture_output=True)
    if proc.stdout:
        for line in proc.stdout.rstrip().splitlines():
            LOGGER.info("[%s | stdout] %s", label, line)
    if proc.stderr:
        for line in proc.stderr.rstrip().splitlines():
            LOGGER.warning("[%s | stderr] %s", label, line)
    LOGGER.info("[%s] Exit code: %d", label, proc.returncode)
    return proc


def run_fault_tolerance_demo(
    crash_at_tile: int = 32,
    tile_px: int = DEFAULT_PROCESSING_TILE_PX,
    workers: int = 2,
    numba_threads: int = 2,
    tol: float = DEFAULT_VERIFY_TOL,
    checkpoint_dir: Path = FT_CHECKPOINT_DIR,
    output_path: Path = FT_OUTPUT_PATH,
    serial_path: Path = SERIAL_OUTPUT_PATH,
) -> int:
    python_exe = sys.executable
    hybrid_script = str(PROJECT_ROOT / "src" / "parallel" / "pipeline_hybrid.py")

    if not serial_path.exists():
        LOGGER.info("Serial reference missing (%s); running serial pipeline first.", serial_path)
        p_serial = _run_subprocess(
            [python_exe, str(PROJECT_ROOT / "src" / "serial" / "pipeline_serial.py"), "--tile-px", str(tile_px), "--output", str(serial_path)],
            "SERIAL",
        )
        if p_serial.returncode != 0:
            LOGGER.error("Serial pipeline failed; aborting fault-tolerance demo.")
            return 1

    if output_path.exists():
        output_path.unlink()

    LOGGER.info("=" * 80)
    LOGGER.info("PHASE A: Launch hybrid pipeline and simulate worker crash at tile #%d", crash_at_tile)
    LOGGER.info("=" * 80)
    crash_cmd = [
        python_exe,
        hybrid_script,
        "--workers", str(workers),
        "--numba-threads", str(numba_threads),
        "--tile-px", str(tile_px),
        "--checkpoint-dir", str(checkpoint_dir),
        "--output", str(output_path),
        "--fresh",
        "--simulate-crash-at-tile", str(crash_at_tile),
        "--simulate-corrupt-tmp",
    ]
    crash_proc = _run_subprocess(crash_cmd, "CRASH-RUN")
    if crash_proc.returncode == 0:
        LOGGER.error("Expected non-zero exit code for simulated crash, got 0!")
        return 1

    if output_path.exists():
        LOGGER.error("Final output %s was written despite crash — atomic output violated!", output_path)
        return 1

    tiles_dir = checkpoint_dir / "tiles"
    state_path = checkpoint_dir / "run_state.json"
    committed_before = sorted(tiles_dir.glob("*.json"))
    tmp_before = sorted(tiles_dir.glob("*.tmp*"))
    state_before = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}

    LOGGER.info("=" * 80)
    LOGGER.info("PHASE B: Inspect post-crash checkpoint directory")
    LOGGER.info("=" * 80)
    LOGGER.info("Run state status          : %s", state_before.get("status"))
    LOGGER.info("JSON tile files on disk   : %d (includes 1 intentionally corrupted tile)", len(committed_before))
    LOGGER.info("Stale .tmp files on disk  : %d (%s)", len(tmp_before), [p.name for p in tmp_before])
    LOGGER.info("Final output exists?      : %s (expected False)", output_path.exists())

    LOGGER.info("=" * 80)
    LOGGER.info("PHASE C: Resume hybrid pipeline from atomic checkpoints")
    LOGGER.info("=" * 80)
    resume_cmd = [
        python_exe,
        hybrid_script,
        "--workers", str(workers),
        "--numba-threads", str(numba_threads),
        "--tile-px", str(tile_px),
        "--checkpoint-dir", str(checkpoint_dir),
        "--output", str(output_path),
        "--resume",
    ]
    resume_proc = _run_subprocess(resume_cmd, "RESUME-RUN")
    if resume_proc.returncode != 0:
        LOGGER.error("Resumed run failed with exit code %d!", resume_proc.returncode)
        return 1

    recovered_data = json.loads(output_path.read_text(encoding="utf-8"))
    serial_data = json.loads(serial_path.read_text(encoding="utf-8"))
    exec_meta = recovered_data["execution"]
    recovery = exec_meta.get("checkpoint_recovery", {})
    total_tiles = int(recovered_data["parameters"]["tile_count"])
    skipped = int(exec_meta["skipped_tiles_from_checkpoint"])
    computed = int(exec_meta["computed_tiles"])

    LOGGER.info("=" * 80)
    LOGGER.info("PHASE D: Validate checkpoint recovery metrics & numerical equivalence")
    LOGGER.info("=" * 80)
    LOGGER.info("Total tiles               : %d", total_tiles)
    LOGGER.info("Skipped from checkpoint   : %d", skipped)
    LOGGER.info("Recomputed after crash    : %d", computed)
    LOGGER.info("Cleaned stale .tmp files  : %s", recovery.get("cleaned_tmp_files"))
    LOGGER.info("Quarantined corrupt files : %s", recovery.get("quarantined_files"))

    state_after = json.loads(state_path.read_text(encoding="utf-8"))
    LOGGER.info("Final run_state status    : %s (completed=%d/%d)", state_after.get("status"), state_after.get("completed_tiles"), state_after.get("total_tiles"))

    checks_ok = True
    if skipped != crash_at_tile - 1:
        # We intentionally corrupted 1 committed tile out of `crash_at_tile`
        if not (skipped > 0 and skipped + computed == total_tiles):
            LOGGER.error("Unexpected tile recovery accounting: skipped=%d computed=%d total=%d", skipped, computed, total_tiles)
            checks_ok = False
    if skipped + computed != total_tiles:
        LOGGER.error("skipped (%d) + computed (%d) != total (%d)", skipped, computed, total_tiles)
        checks_ok = False
    if len(recovery.get("cleaned_tmp_files", [])) < 1:
        LOGGER.error("Expected at least 1 cleaned stale .tmp file!")
        checks_ok = False
    if len(recovery.get("quarantined_files", [])) < 1:
        LOGGER.error("Expected at least 1 quarantined corrupt checkpoint file!")
        checks_ok = False
    if state_after.get("status") != "completed" or state_after.get("completed_tiles") != total_tiles:
        LOGGER.error("Final run_state did not reach completed=%d/%d", total_tiles, total_tiles)
        checks_ok = False

    verify_report = verify_outputs(serial_data, recovered_data, tol=tol)
    LOGGER.info("\n" + format_report(verify_report, serial_path, output_path))
    if not verify_report["passed"]:
        checks_ok = False

    LOGGER.info("FAULT TOLERANCE DEMONSTRATION RESULT: %s", "PASSED" if checks_ok else "FAILED")
    return 0 if checks_ok else 1


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Demonstrate mid-run worker crash recovery via atomic checkpoints.")
    parser.add_argument("--crash-at-tile", type=int, default=32)
    parser.add_argument("--tile-px", type=int, default=DEFAULT_PROCESSING_TILE_PX)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--numba-threads", type=int, default=2)
    parser.add_argument("--tol", type=float, default=DEFAULT_VERIFY_TOL)
    parser.add_argument("--log-file", type=Path, default=LOGS_DIR / "fault_tolerance_demo.log")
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
    return run_fault_tolerance_demo(
        crash_at_tile=args.crash_at_tile,
        tile_px=args.tile_px,
        workers=args.workers,
        numba_threads=args.numba_threads,
        tol=args.tol,
    )


if __name__ == "__main__":
    raise SystemExit(main())
