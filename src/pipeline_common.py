"""Shared data structures, tiling, masking rules, and numerically stable statistics.

Used by both the serial reference (`src/serial/pipeline_serial.py`) and the hybrid
parallel pipeline (`src/parallel/pipeline_hybrid.py`) to guarantee identical domain
decomposition, formulas, and output schemas.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.transform import Affine
from rasterio.windows import Window, bounds as window_bounds
from shapely.geometry import Polygon

from src.config import (
    DEFAULT_CRITICAL_NDVI_THRESHOLD,
    DEFAULT_STRESS_NDVI_THRESHOLD,
    DEFAULT_WATCH_NDVI_THRESHOLD,
    FIELDS_GEOJSON_PATH,
    MANIFEST_PATH,
    PROJECT_METADATA,
    PROJECT_ROOT,
    SCL_CLOUD_CODES,
    SCL_INVALID_CODES,
)

# Mask code constants shared between NumPy serial and Numba parallel kernels
MASK_VALID = 0
MASK_CLOUD_OR_SHADOW = 1
MASK_OTHER_INVALID = 2

# Lookup table indexed by uint8 SCL code (0..255) for O(1) classification
SCL_MASK_LUT = np.zeros(256, dtype=np.uint8)
for _c in SCL_INVALID_CODES:
    SCL_MASK_LUT[_c] = MASK_OTHER_INVALID
for _c in SCL_CLOUD_CODES:
    SCL_MASK_LUT[_c] = MASK_CLOUD_OR_SHADOW

SCHEMA_VERSION = "1.0"
NDVI_EPS = 1e-8


@dataclass(frozen=True)
class TileTask:
    """Descriptor for one processing tile inside a district raster."""

    tile_id: str
    district_slug: str
    district: str
    district_code: str
    b04_path: str
    b08_path: str
    scl_path: str
    reflectance_scale: float
    reflectance_offset: float
    col_off: int
    row_off: int
    width: int
    height: int
    bounds_utm: Tuple[float, float, float, float]
    estimated_fields: int


@dataclass
class DistrictMeta:
    """District raster metadata and loaded field geometries in tile UTM CRS."""

    slug: str
    name: str
    code: str
    crs: str
    width: int
    height: int
    pixel_size_m: float
    b04_path: str
    b08_path: str
    scl_path: str
    reflectance_scale: float
    reflectance_offset: float
    source: str
    stac_item_id: Optional[str]
    acquisition_datetime: Optional[str]
    transform: Tuple[float, float, float, float, float, float]
    fields: List[Dict[str, Any]]  # each entry includes UTM bbox + coords for fast worker IPC


def new_stats_dict() -> Dict[str, Any]:
    """Create an empty Chan-Welford accumulator dictionary."""
    return {
        "count": 0,
        "mean": 0.0,
        "m2": 0.0,
        "min": None,
        "max": None,
        "cloud_masked_count": 0,
        "other_masked_count": 0,
        "total_count": 0,
    }


def merge_stats(acc: Dict[str, Any], other: Mapping[str, Any]) -> Dict[str, Any]:
    """Merge two Chan-Welford accumulators in place (associative & numerically stable)."""
    acc["cloud_masked_count"] += int(other["cloud_masked_count"])
    acc["other_masked_count"] += int(other["other_masked_count"])
    acc["total_count"] += int(other["total_count"])

    n_b = int(other["count"])
    if n_b == 0:
        return acc

    mu_b = float(other["mean"])
    m2_b = float(other["m2"])
    min_b = float(other["min"])
    max_b = float(other["max"])

    n_a = int(acc["count"])
    if n_a == 0:
        acc["count"] = n_b
        acc["mean"] = mu_b
        acc["m2"] = m2_b
        acc["min"] = min_b
        acc["max"] = max_b
        return acc

    mu_a = float(acc["mean"])
    m2_a = float(acc["m2"])
    n = n_a + n_b
    delta = mu_b - mu_a
    acc["count"] = n
    acc["mean"] = mu_a + delta * (n_b / n)
    acc["m2"] = m2_a + m2_b + delta * delta * (n_a * n_b / n)
    acc["min"] = min(float(acc["min"]), min_b)
    acc["max"] = max(float(acc["max"]), max_b)
    return acc


def finalize_stats(acc: Mapping[str, Any]) -> Dict[str, Any]:
    """Convert an accumulator into rounded/exact final zonal metrics."""
    count = int(acc["count"])
    cloud_m = int(acc["cloud_masked_count"])
    other_m = int(acc["other_masked_count"])
    masked = cloud_m + other_m
    total = int(acc["total_count"])
    if count == 0:
        return {
            "total_pixel_count": total,
            "valid_pixel_count": 0,
            "masked_pixel_count": masked,
            "cloud_shadow_masked_pixels": cloud_m,
            "other_invalid_pixels": other_m,
            "cloud_masked_pct": round((cloud_m / total * 100.0) if total else 0.0, 4),
            "mean_ndvi": None,
            "min_ndvi": None,
            "max_ndvi": None,
            "std_ndvi": None,
        }
    variance = max(0.0, float(acc["m2"]) / count)
    return {
        "total_pixel_count": total,
        "valid_pixel_count": count,
        "masked_pixel_count": masked,
        "cloud_shadow_masked_pixels": cloud_m,
        "other_invalid_pixels": other_m,
        "cloud_masked_pct": round((cloud_m / total * 100.0) if total else 0.0, 4),
        "mean_ndvi": float(acc["mean"]),
        "min_ndvi": float(acc["min"]),
        "max_ndvi": float(acc["max"]),
        "std_ndvi": math.sqrt(variance),
    }


def classify_anomaly(
    mean_ndvi: Optional[float],
    valid_pixel_count: int,
    stress_threshold: float = DEFAULT_STRESS_NDVI_THRESHOLD,
    critical_threshold: float = DEFAULT_CRITICAL_NDVI_THRESHOLD,
    watch_threshold: float = DEFAULT_WATCH_NDVI_THRESHOLD,
) -> Tuple[bool, str]:
    """Classify field crop health and flag stress anomalies."""
    if valid_pixel_count == 0 or mean_ndvi is None:
        return False, "no_valid_data"
    if mean_ndvi < critical_threshold:
        return True, "critical_stress"
    if mean_ndvi < stress_threshold:
        return True, "stressed"
    if mean_ndvi < watch_threshold:
        return False, "watch"
    return False, "healthy"


def load_district_metadata(
    manifest_path: Path = MANIFEST_PATH,
    fields_geojson_path: Path = FIELDS_GEOJSON_PATH,
    selected_slugs: Optional[Sequence[str]] = None,
) -> Tuple[List[DistrictMeta], Dict[str, Dict[str, Any]]]:
    """Load district raster specs and project field polygons into each district's UTM CRS."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    geojson = json.loads(fields_geojson_path.read_text(encoding="utf-8"))

    raw_fields_by_slug: Dict[str, List[Dict[str, Any]]] = {}
    field_props_by_id: Dict[str, Dict[str, Any]] = {}
    for feat in geojson["features"]:
        props = dict(feat["properties"])
        slug = props["district_slug"]
        fid = props["field_id"]
        field_props_by_id[fid] = props
        raw_fields_by_slug.setdefault(slug, []).append({"props": props, "geometry": feat["geometry"]})

    wanted = set(selected_slugs) if selected_slugs else None
    districts: List[DistrictMeta] = []

    for d_entry in manifest["districts"]:
        slug = d_entry["slug"]
        if wanted is not None and slug not in wanted:
            continue

        b04_path = str((PROJECT_ROOT / d_entry["files"]["B04"]).resolve())
        b08_path = str((PROJECT_ROOT / d_entry["files"]["B08"]).resolve())
        scl_path = str((PROJECT_ROOT / d_entry["files"]["SCL"]).resolve())

        with rasterio.open(b04_path) as src:
            crs = str(src.crs)
            width = int(src.width)
            height = int(src.height)
            pixel_size_m = float(abs(src.transform.a))
            t = src.transform
            tags = src.tags()
            scale = float(tags.get("REFLECTANCE_SCALE", d_entry.get("reflectance_scale", 0.0001)))
            offset = float(tags.get("REFLECTANCE_OFFSET", d_entry.get("reflectance_offset", 0.0)))

        transformer = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        projected_fields: List[Dict[str, Any]] = []
        for f_item in raw_fields_by_slug.get(slug, []):
            geom = f_item["geometry"]
            ring = geom["coordinates"][0]
            lons = [pt[0] for pt in ring]
            lats = [pt[1] for pt in ring]
            xs, ys = transformer.transform(lons, lats)
            coords_utm = [[float(x), float(y)] for x, y in zip(xs, ys)]
            poly = Polygon(coords_utm)
            projected_fields.append(
                {
                    "field_id": f_item["props"]["field_id"],
                    "district_slug": slug,
                    "bounds_utm": [float(v) for v in poly.bounds],
                    "coords_utm": coords_utm,
                }
            )

        districts.append(
            DistrictMeta(
                slug=slug,
                name=d_entry["district"],
                code=d_entry["code"],
                crs=crs,
                width=width,
                height=height,
                pixel_size_m=pixel_size_m,
                b04_path=b04_path,
                b08_path=b08_path,
                scl_path=scl_path,
                reflectance_scale=scale,
                reflectance_offset=offset,
                source=d_entry["source"],
                stac_item_id=d_entry.get("stac_item_id"),
                acquisition_datetime=d_entry.get("acquisition_datetime"),
                transform=(float(t.a), float(t.b), float(t.c), float(t.d), float(t.e), float(t.f)),
                fields=projected_fields,
            )
        )

    return districts, field_props_by_id


def _bounds_intersect(
    a: Tuple[float, float, float, float] | Sequence[float],
    b: Tuple[float, float, float, float] | Sequence[float],
) -> bool:
    return not (a[2] <= b[0] or a[0] >= b[2] or a[3] <= b[1] or a[1] >= b[3])


def build_tile_tasks(
    districts: Sequence[DistrictMeta],
    tile_px: int,
) -> Tuple[List[TileTask], Dict[str, List[Dict[str, Any]]]]:
    """Stage 1 (Tiling): split each district raster into tile_px x tile_px tiles."""
    if tile_px <= 0:
        raise ValueError(f"tile_px must be positive, got {tile_px}")

    tasks: List[TileTask] = []
    tile_fields_map: Dict[str, List[Dict[str, Any]]] = {}

    for d in districts:
        full_transform = Affine(*d.transform)
        for row_off in range(0, d.height, tile_px):
            h = min(tile_px, d.height - row_off)
            for col_off in range(0, d.width, tile_px):
                w = min(tile_px, d.width - col_off)
                win = Window(col_off=col_off, row_off=row_off, width=w, height=h)
                b = window_bounds(win, full_transform)
                bounds_utm = (float(b[0]), float(b[1]), float(b[2]), float(b[3]))

                overlapping = [f for f in d.fields if _bounds_intersect(f["bounds_utm"], bounds_utm)]
                tile_id = f"{d.code}_r{row_off:04d}_c{col_off:04d}"
                tasks.append(
                    TileTask(
                        tile_id=tile_id,
                        district_slug=d.slug,
                        district=d.name,
                        district_code=d.code,
                        b04_path=d.b04_path,
                        b08_path=d.b08_path,
                        scl_path=d.scl_path,
                        reflectance_scale=d.reflectance_scale,
                        reflectance_offset=d.reflectance_offset,
                        col_off=col_off,
                        row_off=row_off,
                        width=w,
                        height=h,
                        bounds_utm=bounds_utm,
                        estimated_fields=len(overlapping),
                    )
                )
                tile_fields_map[tile_id] = overlapping

    return tasks, tile_fields_map


def read_tile_bands(task: TileTask) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Affine]:
    """Read aligned B04, B08, SCL arrays for a single tile window."""
    win = Window(col_off=task.col_off, row_off=task.row_off, width=task.width, height=task.height)
    with rasterio.open(task.b04_path) as s4:
        b04 = s4.read(1, window=win)
        tile_transform = s4.window_transform(win)
    with rasterio.open(task.b08_path) as s8:
        b08 = s8.read(1, window=win)
    with rasterio.open(task.scl_path) as ss:
        scl = ss.read(1, window=win)
    return b04, b08, scl, tile_transform


def rasterize_tile_fields(
    tile_fields: Sequence[Dict[str, Any]],
    height: int,
    width: int,
    tile_transform: Affine,
) -> Tuple[np.ndarray, List[str]]:
    """Rasterize intersecting field polygons onto a tile grid (0=background, 1..K=field index)."""
    if not tile_fields:
        return np.zeros((height, width), dtype=np.int32), []

    shapes: List[Tuple[Polygon, int]] = []
    field_ids: List[str] = []
    for idx, f in enumerate(tile_fields, start=1):
        shapes.append((Polygon(f["coords_utm"]), idx))
        field_ids.append(f["field_id"])

    label_grid = rasterize(
        shapes=shapes,
        out_shape=(height, width),
        transform=tile_transform,
        fill=0,
        dtype=np.int32,
        all_touched=False,
    )
    return label_grid, field_ids


def compute_run_fingerprint(
    districts: Sequence[DistrictMeta],
    tile_px: int,
    stress_threshold: float,
) -> str:
    """Compute a deterministic fingerprint so incompatible checkpoints are never mixed."""
    payload = {
        "schema_version": SCHEMA_VERSION,
        "tile_px": tile_px,
        "stress_threshold": round(stress_threshold, 6),
        "scl_cloud_codes": list(SCL_CLOUD_CODES),
        "scl_invalid_codes": list(SCL_INVALID_CODES),
        "ndvi_eps": NDVI_EPS,
        "districts": [
            {
                "slug": d.slug,
                "w": d.width,
                "h": d.height,
                "scale": d.reflectance_scale,
                "offset": d.reflectance_offset,
                "stac_item_id": d.stac_item_id,
                "n_fields": len(d.fields),
            }
            for d in sorted(districts, key=lambda x: x.slug)
        ],
    }
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def aggregate_and_build_output(
    districts: Sequence[DistrictMeta],
    field_props_by_id: Mapping[str, Dict[str, Any]],
    tile_results: Mapping[str, Dict[str, Any]],
    tile_px: int,
    stress_threshold: float,
    execution_meta: Dict[str, Any],
    stage_timings_s: Dict[str, float],
    total_wall_time_s: float,
) -> Dict[str, Any]:
    """Merge all tile results into the canonical JSON output schema."""
    district_accs: Dict[str, Dict[str, Any]] = {d.slug: new_stats_dict() for d in districts}
    field_accs: Dict[str, Dict[str, Any]] = {}
    for d in districts:
        for f in d.fields:
            field_accs[f["field_id"]] = new_stats_dict()

    for tile_id in sorted(tile_results.keys()):
        res = tile_results[tile_id]
        slug = res["district_slug"]
        merge_stats(district_accs[slug], res["district_stats"])
        for fid, f_acc in res["field_stats"].items():
            if fid not in field_accs:
                field_accs[fid] = new_stats_dict()
            merge_stats(field_accs[fid], f_acc)

    fields_out: List[Dict[str, Any]] = []
    alerts_out: List[Dict[str, Any]] = []
    district_flag_counts: Dict[str, int] = {d.slug: 0 for d in districts}

    for fid in sorted(field_accs.keys()):
        props = field_props_by_id[fid]
        slug = props["district_slug"]
        stats = finalize_stats(field_accs[fid])
        flagged, alert_level = classify_anomaly(
            mean_ndvi=stats["mean_ndvi"],
            valid_pixel_count=stats["valid_pixel_count"],
            stress_threshold=stress_threshold,
        )
        if flagged:
            district_flag_counts[slug] = district_flag_counts.get(slug, 0) + 1

        record = {
            "field_id": fid,
            "district": props["district"],
            "district_slug": slug,
            "tehsil": props.get("tehsil"),
            "crop_type": props.get("crop_type"),
            "irrigation_type": props.get("irrigation_type"),
            "soil_zone": props.get("soil_zone"),
            "area_ha": props.get("area_ha"),
            "centroid_lat": props.get("centroid_lat"),
            "centroid_lon": props.get("centroid_lon"),
            **stats,
            "anomaly_flagged": flagged,
            "alert_level": alert_level,
        }
        fields_out.append(record)
        if flagged:
            alerts_out.append(
                {
                    "field_id": fid,
                    "district": props["district"],
                    "crop_type": props.get("crop_type"),
                    "mean_ndvi": stats["mean_ndvi"],
                    "min_ndvi": stats["min_ndvi"],
                    "valid_pixel_count": stats["valid_pixel_count"],
                    "alert_level": alert_level,
                    "threshold": stress_threshold,
                }
            )

    alerts_out.sort(key=lambda a: (float(a["mean_ndvi"]), a["field_id"]))

    districts_out: List[Dict[str, Any]] = []
    total_pixels_all = 0
    valid_pixels_all = 0
    cloud_masked_all = 0
    for d in sorted(districts, key=lambda x: x.slug):
        d_stats = finalize_stats(district_accs[d.slug])
        total_pixels_all += d_stats["total_pixel_count"]
        valid_pixels_all += d_stats["valid_pixel_count"]
        cloud_masked_all += d_stats["cloud_shadow_masked_pixels"]
        districts_out.append(
            {
                "district": d.name,
                "district_slug": d.slug,
                "code": d.code,
                "source": d.source,
                "stac_item_id": d.stac_item_id,
                "acquisition_datetime": d.acquisition_datetime,
                "crs": d.crs,
                "width": d.width,
                "height": d.height,
                "field_count": len(d.fields),
                "flagged_field_count": district_flag_counts.get(d.slug, 0),
                **d_stats,
            }
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "project": PROJECT_METADATA,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "parameters": {
            "tile_px": tile_px,
            "tile_count": len(tile_results),
            "stress_ndvi_threshold": stress_threshold,
            "critical_ndvi_threshold": DEFAULT_CRITICAL_NDVI_THRESHOLD,
            "watch_ndvi_threshold": DEFAULT_WATCH_NDVI_THRESHOLD,
            "scl_cloud_codes": list(SCL_CLOUD_CODES),
            "scl_invalid_codes": list(SCL_INVALID_CODES),
            "ndvi_formula": "(NIR - Red) / (NIR + Red + 1e-8)",
            "ndvi_eps": NDVI_EPS,
        },
        "execution": execution_meta,
        "timings_s": {
            **{k: round(float(v), 6) for k, v in stage_timings_s.items()},
            "total_wall_time_s": round(float(total_wall_time_s), 6),
        },
        "summary": {
            "district_count": len(districts_out),
            "field_count": len(fields_out),
            "total_pixels": total_pixels_all,
            "valid_pixels": valid_pixels_all,
            "cloud_shadow_masked_pixels": cloud_masked_all,
            "flagged_field_count": len(alerts_out),
            "critical_stress_count": sum(1 for a in alerts_out if a["alert_level"] == "critical_stress"),
            "stressed_count": sum(1 for a in alerts_out if a["alert_level"] == "stressed"),
            "watch_count": sum(1 for f in fields_out if f["alert_level"] == "watch"),
            "healthy_count": sum(1 for f in fields_out if f["alert_level"] == "healthy"),
            "no_valid_data_count": sum(1 for f in fields_out if f["alert_level"] == "no_valid_data"),
        },
        "districts": districts_out,
        "fields": fields_out,
        "alerts": alerts_out,
    }


def save_json_atomic(path: Path, data: Mapping[str, Any]) -> None:
    """Write JSON atomically via temp file + fsync + replace."""
    import os

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, path)


def serialize_task(task: TileTask) -> Dict[str, Any]:
    return asdict(task)
