"""Atomic, corruption-resilient per-tile checkpointing for fault tolerance.

Each completed tile is persisted durably inside `<checkpoint_dir>/tiles/<tile_id>.json`:
  1. Serialize payload + schema version + run fingerprint + SHA-256 checksum.
  2. Write to a unique temporary file (`*.tmp.<pid>`).
  3. Flush Python buffers and call `os.fsync()` to commit bytes to disk.
  4. Atomically swap into place via `os.replace()`.

On recovery/resume, stale `*.tmp*` leftovers from crashed workers are cleaned up and
logged, and every existing tile checkpoint is verified for valid JSON, schema match,
compatible run fingerprint, and SHA-256 checksum integrity. Corrupted files are
quarantined (moved to `<checkpoint_dir>/quarantine/`) and recomputed cleanly.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple

LOGGER = logging.getLogger("checkpoint")
CHECKPOINT_SCHEMA_VERSION = "1.0"


def _compute_payload_sha256(payload: Mapping[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _atomic_write_json(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, sort_keys=True)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, path)


class CheckpointManager:
    """Manages atomic per-tile checkpoints and run-state recovery."""

    def __init__(self, checkpoint_dir: Path, run_fingerprint: str) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.tiles_dir = self.checkpoint_dir / "tiles"
        self.quarantine_dir = self.checkpoint_dir / "quarantine"
        self.state_path = self.checkpoint_dir / "run_state.json"
        self.run_fingerprint = run_fingerprint
        self.tiles_dir.mkdir(parents=True, exist_ok=True)

    def clear(self) -> None:
        """Delete previous checkpoint artifacts for a fresh run."""
        if self.checkpoint_dir.exists():
            shutil.rmtree(self.checkpoint_dir)
        self.tiles_dir.mkdir(parents=True, exist_ok=True)
        LOGGER.info("[Checkpoint] Cleared checkpoint directory: %s", self.checkpoint_dir)

    def save_tile(self, tile_id: str, payload: Mapping[str, Any]) -> Path:
        """Atomically persist one completed tile result with SHA-256 verification."""
        envelope = {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "run_fingerprint": self.run_fingerprint,
            "tile_id": tile_id,
            "saved_at_utc": datetime.now(timezone.utc).isoformat(),
            "sha256": _compute_payload_sha256(payload),
            "payload": payload,
        }
        target = self.tiles_dir / f"{tile_id}.json"
        _atomic_write_json(target, envelope)
        return target

    def write_state(
        self,
        status: str,
        total_tiles: int,
        completed_tiles: int,
        skipped_tiles: int,
        extra: Mapping[str, Any] | None = None,
    ) -> Path:
        """Atomically update the coordinator run-state snapshot."""
        state: Dict[str, Any] = {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "run_fingerprint": self.run_fingerprint,
            "status": status,
            "total_tiles": int(total_tiles),
            "completed_tiles": int(completed_tiles),
            "pending_tiles": max(0, int(total_tiles) - int(completed_tiles)),
            "skipped_from_checkpoint": int(skipped_tiles),
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        if extra:
            state.update(dict(extra))
        _atomic_write_json(self.state_path, state)
        return self.state_path

    def _quarantine(self, path: Path, reason: str) -> None:
        self.quarantine_dir.mkdir(parents=True, exist_ok=True)
        dest = self.quarantine_dir / path.name
        if dest.exists():
            dest.unlink()
        os.replace(path, dest)
        LOGGER.warning("[Checkpoint] Quarantined %s (%s) -> %s", path.name, reason, dest)

    def load_completed(self) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
        """Validate and load all intact completed tile checkpoints for resume.

        Returns `(completed_payloads_by_tile_id, recovery_report)`.
        """
        completed: Dict[str, Dict[str, Any]] = {}
        cleaned_tmp: List[str] = []
        quarantined: List[Dict[str, str]] = []
        fingerprint_mismatch = 0

        if not self.tiles_dir.exists():
            return completed, {
                "valid_loaded": 0,
                "cleaned_tmp_files": cleaned_tmp,
                "quarantined_files": quarantined,
                "fingerprint_mismatch_count": 0,
            }

        # 1. Remove any leftover temporary files created during an abrupt crash
        for tmp_file in sorted(self.tiles_dir.glob("*.tmp*")):
            cleaned_tmp.append(tmp_file.name)
            try:
                tmp_file.unlink()
                LOGGER.warning("[Checkpoint] Cleaned stale partial temp file: %s", tmp_file.name)
            except OSError as exc:
                LOGGER.warning("[Checkpoint] Could not remove temp file %s: %s", tmp_file.name, exc)

        # 2. Verify JSON syntax, schema, fingerprint, and SHA-256 checksum on every tile file
        for tile_file in sorted(self.tiles_dir.glob("*.json")):
            try:
                envelope = json.loads(tile_file.read_text(encoding="utf-8"))
                if not isinstance(envelope, dict):
                    raise ValueError("top-level JSON is not an object")
                if envelope.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
                    raise ValueError(f"schema mismatch ({envelope.get('schema_version')})")
                if envelope.get("run_fingerprint") != self.run_fingerprint:
                    fingerprint_mismatch += 1
                    raise ValueError("run_fingerprint mismatch (incompatible configuration)")
                payload = envelope["payload"]
                expected_sha = envelope["sha256"]
                actual_sha = _compute_payload_sha256(payload)
                if actual_sha != expected_sha:
                    raise ValueError("SHA-256 checksum mismatch (corrupted payload)")
                tile_id = str(envelope["tile_id"])
                if tile_id != tile_file.stem:
                    raise ValueError(f"tile_id mismatch ({tile_id} != {tile_file.stem})")
                completed[tile_id] = payload
            except Exception as exc:
                self._quarantine(tile_file, str(exc))
                quarantined.append({"file": tile_file.name, "reason": str(exc)})

        report = {
            "valid_loaded": len(completed),
            "cleaned_tmp_files": cleaned_tmp,
            "quarantined_files": quarantined,
            "fingerprint_mismatch_count": fingerprint_mismatch,
        }
        LOGGER.info(
            "[Checkpoint] Recovery scan complete: valid=%d | cleaned_tmp=%d | quarantined=%d",
            report["valid_loaded"],
            len(cleaned_tmp),
            len(quarantined),
        )
        return completed, report
