"""Replicated FastAPI web service for district-scale crop monitoring results.

Exposes three core endpoints designed to run identically across 3 stateless
replicas behind an NGINX round-robin load balancer:
  - GET /health               — service health, uptime, and replica instance ID
  - GET /api/districts/stats  — weekly district-level NDVI zonal statistics
  - GET /api/alerts           — stressed field anomaly alerts for extension officers

Reads `RESULTS_PATH` (default: `results/parallel_output.json`, falling back to
`results/serial_output.json`) once at startup into memory so API latency stays
sub-millisecond under high concurrency.
"""

from __future__ import annotations

import json
import os
import socket
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query, Request, Response

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_RESULTS_CANDIDATES = (
    PROJECT_ROOT / "results" / "parallel_output.json",
    PROJECT_ROOT / "results" / "serial_output.json",
)


def _resolve_results_path() -> Path:
    env_path = os.environ.get("RESULTS_PATH")
    if env_path:
        p = Path(env_path)
        if p.exists():
            return p
    for candidate in DEFAULT_RESULTS_CANDIDATES:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "No pipeline results JSON found. Run Phase 2 or set RESULTS_PATH."
    )


def _recommendation_for_alert(level: str, crop_type: Optional[str]) -> str:
    crop_label = crop_type or "crop"
    if level == "critical_stress":
        return (
            f"Urgent field inspection recommended for {crop_label}: verify irrigation "
            "deficit, salinity, or pest damage within 48 hours."
        )
    return (
        f"Schedule advisory follow-up for {crop_label}: check soil moisture, "
        "nutrient status, and recent canal delivery."
    )


STATE: Dict[str, Any] = {
    "instance_id": os.environ.get("INSTANCE_ID", f"{socket.gethostname()}-{os.getpid()}"),
    "started_at": time.monotonic(),
    "requests_served": 0,
    "results_path": None,
    "data": None,
}


def _load_results_into_state() -> None:
    path = _resolve_results_path()
    payload = json.loads(path.read_text(encoding="utf-8"))
    STATE["results_path"] = str(path)
    STATE["data"] = payload


@asynccontextmanager
async def lifespan(_app: FastAPI):
    STATE["instance_id"] = os.environ.get("INSTANCE_ID", f"{socket.gethostname()}-{os.getpid()}")
    STATE["started_at"] = time.monotonic()
    _load_results_into_state()
    yield


app = FastAPI(
    title="South Punjab Crop Monitoring API",
    description=(
        "Replicated FastAPI service delivering district-scale Sentinel-2 NDVI "
        "zonal statistics and extension-officer anomaly alerts (MNSUAM Group 11)."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def attach_instance_header(request: Request, call_next):
    STATE["requests_served"] += 1
    response: Response = await call_next(request)
    response.headers["X-Replica-Instance"] = str(STATE["instance_id"])
    return response


def _get_loaded_data() -> Dict[str, Any]:
    if STATE["data"] is None:
        _load_results_into_state()
    return STATE["data"]


@app.get("/")
async def root() -> Dict[str, Any]:
    return {
        "service": "South Punjab Crop Monitoring API",
        "institution": "MNS University of Agriculture, Multan (MNSUAM) — Group 11",
        "instance_id": STATE["instance_id"],
        "endpoints": {
            "health": "/health",
            "district_stats": "/api/districts/stats",
            "alerts": "/api/alerts",
            "docs": "/docs",
        },
    }


@app.get("/health")
async def health() -> Dict[str, Any]:
    data = _get_loaded_data()
    summary = data.get("summary", {})
    return {
        "status": "ok",
        "instance_id": STATE["instance_id"],
        "uptime_s": round(time.monotonic() - float(STATE["started_at"]), 3),
        "requests_served": int(STATE["requests_served"]),
        "results_source": Path(str(STATE["results_path"])).name if STATE["results_path"] else None,
        "district_count": summary.get("district_count", 0),
        "field_count": summary.get("field_count", 0),
    }


@app.get("/api/districts/stats")
async def get_district_stats(
    district: Optional[str] = Query(
        default=None,
        description="Optional district name or slug filter (e.g. 'multan' or 'Multan').",
    ),
) -> Dict[str, Any]:
    data = _get_loaded_data()
    districts: List[Dict[str, Any]] = data.get("districts", [])

    if district is not None:
        q = district.strip().lower().replace(" ", "_")
        filtered = [
            d
            for d in districts
            if d.get("district_slug", "").lower() == q
            or d.get("district", "").lower().replace(" ", "_") == q
        ]
        if not filtered:
            raise HTTPException(status_code=404, detail=f"District '{district}' not found.")
        districts = filtered

    dates = sorted(
        str(d["acquisition_datetime"])[:10]
        for d in data.get("districts", [])
        if d.get("acquisition_datetime")
    )
    reporting_window = f"{dates[0]} to {dates[-1]}" if dates else "unknown"

    return {
        "instance_id": STATE["instance_id"],
        "reporting_window": reporting_window,
        "stress_ndvi_threshold": data.get("parameters", {}).get("stress_ndvi_threshold", 0.25),
        "summary": data.get("summary", {}),
        "count": len(districts),
        "districts": districts,
    }


@app.get("/api/alerts")
async def get_alerts(
    district: Optional[str] = Query(
        default=None,
        description="Optional district name or slug filter.",
    ),
    level: Optional[str] = Query(
        default=None,
        description="Optional severity filter: 'critical_stress' or 'stressed'.",
    ),
    min_valid_pixels: int = Query(
        default=1,
        ge=0,
        description="Minimum valid cloud-free pixels required for an alert.",
    ),
    limit: int = Query(
        default=100,
        ge=1,
        le=500,
        description="Maximum number of alerts to return.",
    ),
) -> Dict[str, Any]:
    data = _get_loaded_data()
    alerts: List[Dict[str, Any]] = data.get("alerts", [])

    results: List[Dict[str, Any]] = []
    q_dist = district.strip().lower().replace(" ", "_") if district else None
    q_lvl = level.strip().lower() if level else None

    for a in alerts:
        d_norm = str(a.get("district", "")).lower().replace(" ", "_")
        if q_dist and d_norm != q_dist:
            continue
        if q_lvl and str(a.get("alert_level", "")).lower() != q_lvl:
            continue
        if int(a.get("valid_pixel_count", 0)) < min_valid_pixels:
            continue
        results.append(
            {
                **a,
                "recommended_action": _recommendation_for_alert(
                    str(a.get("alert_level", "")),
                    a.get("crop_type"),
                ),
            }
        )

    total_matching = len(results)
    results = results[:limit]

    return {
        "instance_id": STATE["instance_id"],
        "threshold": data.get("parameters", {}).get("stress_ndvi_threshold", 0.25),
        "total_matching_alerts": total_matching,
        "returned_count": len(results),
        "alerts": results,
    }
