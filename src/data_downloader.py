"""Automated Sentinel-2 L2A dataset acquisition for South Punjab districts.

Downloads windowed Cloud-Optimized GeoTIFF (COG) subsets of bands B04 (Red),
B08 (NIR), and SCL (Scene Classification Layer) from the free Element84 Earth
Search STAC API (no API key required), aligns SCL to the 10 m B04/B08 grid,
generates realistic agricultural field polygons in GeoJSON format, and
automatically falls back to physically plausible synthetic Sentinel-2 tiles
whenever a download fails, exceeds size limits, or contains excessive nodata/cloud.

Usage:
    python src/data_downloader.py
    python src/data_downloader.py --fallback-only
    python src/data_downloader.py --districts multan bahawalpur --tile-size 1024
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import struct
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import rasterio
import requests
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.io import MemoryFile
from rasterio.transform import Affine, from_origin
from rasterio.windows import Window, bounds as window_bounds, from_bounds
from shapely.geometry import Polygon, mapping, shape

# Allow running both as `python src/data_downloader.py` and `python -m src.data_downloader`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    BAND_ASSET_MAP,
    DEFAULT_HTTP_TIMEOUT_S,
    DEFAULT_MAX_CLOUD_COVER,
    DEFAULT_MAX_NODATA_FRAC,
    DEFAULT_MAX_TILE_MB,
    DEFAULT_MAX_WINDOW_CLOUD_FRAC,
    DEFAULT_PIXEL_SIZE_M,
    DEFAULT_TILE_SIZE_PX,
    DISTRICT_BY_SLUG,
    DISTRICTS,
    FIELDS_GEOJSON_PATH,
    MANIFEST_PATH,
    POLYGONS_DIR,
    PROJECT_METADATA,
    RAW_DATA_DIR,
    SCL_CLOUD_CODES,
    SCL_INVALID_CODES,
    SENTINEL2_COLLECTION,
    STAC_API_URL,
    DistrictSpec,
)

try:
    from pystac_client import Client
except ImportError:  # pragma: no cover - graceful error if deps missing
    Client = None  # type: ignore[assignment]


LOGGER = logging.getLogger("data_downloader")


@dataclass
class DistrictTileRecord:
    """Metadata and validation summary for one district's Sentinel-2 tile."""

    district: str
    slug: str
    code: str
    source: str  # "stac_real" | "synthetic_fallback" | "cached"
    fallback_reason: Optional[str]
    stac_item_id: Optional[str]
    acquisition_datetime: Optional[str]
    scene_cloud_cover_pct: Optional[float]
    processing_baseline: Optional[str]
    reflectance_scale: float
    reflectance_offset: float
    stac_reported_offset: float
    harmonized_offset_detected: bool
    crs: str
    width: int
    height: int
    pixel_size_m: float
    bounds_utm: List[float]
    bounds_wgs84: List[float]
    transform: List[float]
    files: Dict[str, str]
    total_size_mb: float
    window_cloud_pct: float
    window_nodata_pct: float
    valid_vegetation_pct: float
    b04_stats: Dict[str, float]
    b08_stats: Dict[str, float]
    approx_veg_ndvi_median: Optional[float]


def _display_path(path: Path) -> str:
    """Return POSIX path relative to PROJECT_ROOT when possible, else absolute."""
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix())
    except ValueError:
        return str(path.resolve().as_posix())


def configure_logging(verbose: bool = False) -> None:
    """Configure concise console logging."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )


def compute_approx_aoi_bbox_wgs84(
    center_lat: float,
    center_lon: float,
    tile_size_px: int,
    pixel_size_m: float,
) -> Tuple[float, float, float, float]:
    """Compute an approximate WGS84 bounding box centered on (lat, lon)."""
    half_extent_m = (tile_size_px * pixel_size_m) / 2.0
    meters_per_deg_lat = 111_132.0
    meters_per_deg_lon = 111_320.0 * math.cos(math.radians(center_lat))
    d_lat = half_extent_m / meters_per_deg_lat
    d_lon = half_extent_m / meters_per_deg_lon
    return (
        center_lon - d_lon,
        center_lat - d_lat,
        center_lon + d_lon,
        center_lat + d_lat,
    )


def reproject_bounds(
    bounds: Tuple[float, float, float, float],
    src_crs: Any,
    dst_crs: Any,
) -> Tuple[float, float, float, float]:
    """Reproject a bounding box cleanly by transforming all four corners."""
    left, bottom, right, top = bounds
    transformer = Transformer.from_crs(src_crs, dst_crs, always_xy=True)
    xs = [left, right, right, left]
    ys = [bottom, bottom, top, top]
    tx, ty = transformer.transform(xs, ys)
    return (float(min(tx)), float(min(ty)), float(max(tx)), float(max(ty)))


def resolve_asset(item: Any, band_name: str) -> Tuple[Optional[str], Any]:
    """Resolve canonical band name (B04/B08/SCL) to a STAC asset key and object."""
    for candidate in BAND_ASSET_MAP.get(band_name, (band_name,)):
        if candidate in item.assets:
            return candidate, item.assets[candidate]
    return None, None


def extract_radiometric_params(asset: Any) -> Tuple[float, float]:
    """Read scale and offset metadata from STAC raster:bands if present."""
    raster_bands = asset.extra_fields.get("raster:bands") if asset else None
    if isinstance(raster_bands, list) and raster_bands:
        band0 = raster_bands[0]
        if isinstance(band0, dict):
            scale = float(band0.get("scale", 0.0001))
            offset = float(band0.get("offset", 0.0))
            return scale, offset
    return 0.0001, 0.0


def resolve_effective_radiometry(
    b04: np.ndarray,
    stac_scale: float,
    stac_offset: float,
) -> Tuple[float, float, bool]:
    """Detect Earth Search COGs whose pixel DNs are already harmonized to offset=0.0.

    ESA Sentinel-2 L2A PB >= 04.00 adds +1000 DN (offset = -0.1), but Element84
    Earth Search v1 COGs can report offset=-0.1 in STAC metadata while storing
    harmonized DNs (minimum reflectance values well below 900 DN).
    """
    if stac_offset < 0.0:
        valid = b04[b04 > 0]
        if valid.size > 0 and float(np.percentile(valid, 5)) < 900.0:
            return stac_scale, 0.0, True
    return stac_scale, stac_offset, False


def _bbox_contains(outer: Optional[Sequence[float]], inner: Tuple[float, float, float, float]) -> bool:
    """Return True if outer WGS84 bbox fully contains inner bbox (or outer is absent)."""
    if not outer or len(outer) < 4:
        return True
    return (
        float(outer[0]) <= inner[0]
        and float(outer[1]) <= inner[1]
        and float(outer[2]) >= inner[2]
        and float(outer[3]) >= inner[3]
    )


def compute_band_stats(arr: np.ndarray, nodata_mask: np.ndarray) -> Dict[str, float]:
    """Compute basic summary statistics on valid pixels."""
    valid = arr[~nodata_mask]
    if valid.size == 0:
        return {"min": 0.0, "max": 0.0, "mean": 0.0, "std": 0.0}
    return {
        "min": round(float(np.min(valid)), 2),
        "max": round(float(np.max(valid)), 2),
        "mean": round(float(np.mean(valid)), 2),
        "std": round(float(np.std(valid)), 2),
    }


def compute_tile_quality_metrics(
    b04: np.ndarray,
    b08: np.ndarray,
    scl: np.ndarray,
    scale: float,
    offset: float,
) -> Dict[str, Any]:
    """Calculate cloud/nodata/vegetation fractions and approximate NDVI."""
    total = float(scl.size)
    nodata_mask = (scl == 0) | ((b04 == 0) & (b08 == 0))
    cloud_mask = np.isin(scl, SCL_CLOUD_CODES)
    veg_mask = (scl == 4) & (~nodata_mask)

    nodata_frac = float(np.count_nonzero(nodata_mask)) / total
    cloud_frac = float(np.count_nonzero(cloud_mask)) / total
    veg_frac = float(np.count_nonzero(veg_mask)) / total

    ndvi_median: Optional[float] = None
    clear_veg = veg_mask & (~np.isin(scl, SCL_INVALID_CODES))
    if np.count_nonzero(clear_veg) > 0:
        red_refl = np.clip(b04[clear_veg].astype(np.float32) * scale + offset, 0.0, 1.5)
        nir_refl = np.clip(b08[clear_veg].astype(np.float32) * scale + offset, 0.0, 1.5)
        denom = nir_refl + red_refl
        valid_d = denom > 1e-4
        if np.count_nonzero(valid_d) > 0:
            ndvi = (nir_refl[valid_d] - red_refl[valid_d]) / denom[valid_d]
            ndvi_median = round(float(np.median(ndvi)), 4)

    return {
        "window_cloud_pct": round(cloud_frac * 100.0, 2),
        "window_nodata_pct": round(nodata_frac * 100.0, 2),
        "valid_vegetation_pct": round(veg_frac * 100.0, 2),
        "b04_stats": compute_band_stats(b04, nodata_mask),
        "b08_stats": compute_band_stats(b08, nodata_mask),
        "approx_veg_ndvi_median": ndvi_median,
    }


def write_geotiff(
    path: Path,
    array: np.ndarray,
    crs: Any,
    transform: Affine,
    nodata: int,
    description: str,
    tags: Dict[str, str],
) -> None:
    """Write a tiled, deflate-compressed single-band GeoTIFF."""
    path.parent.mkdir(parents=True, exist_ok=True)
    height, width = array.shape
    block_size = min(256, width, height)
    # GeoTIFF tile dimensions must be multiples of 16
    block_size = max(16, (block_size // 16) * 16)

    profile: Dict[str, Any] = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": 1,
        "dtype": array.dtype,
        "crs": crs,
        "transform": transform,
        "nodata": nodata,
        "compress": "deflate",
        "tiled": True,
        "blockxsize": block_size,
        "blockysize": block_size,
    }
    if np.issubdtype(array.dtype, np.integer) and array.dtype.itemsize >= 2:
        profile["predictor"] = 2

    with rasterio.open(path, "w", **profile) as dst:
        dst.write(array, 1)
        dst.set_band_description(1, description)
        dst.update_tags(**tags)


def load_cached_tile_record(
    district: DistrictSpec,
    out_dir: Path,
    tile_size_px: int,
) -> Optional[DistrictTileRecord]:
    """Validate and load an existing district tile directory if complete."""
    b04_path = out_dir / f"{district.slug}_B04.tif"
    b08_path = out_dir / f"{district.slug}_B08.tif"
    scl_path = out_dir / f"{district.slug}_SCL.tif"
    if not (b04_path.exists() and b08_path.exists() and scl_path.exists()):
        return None

    try:
        with rasterio.open(b04_path) as s4, rasterio.open(b08_path) as s8, rasterio.open(scl_path) as ss:
            if s4.width != tile_size_px or s4.height != tile_size_px:
                return None
            if (s4.width, s4.height) != (s8.width, s8.height) or (s4.width, s4.height) != (ss.width, ss.height):
                return None
            if s4.crs != s8.crs or s4.crs != ss.crs:
                return None
            b04 = s4.read(1)
            b08 = s8.read(1)
            scl = ss.read(1)
            tags = s4.tags()
            stac_scale = float(tags.get("REFLECTANCE_SCALE", "0.0001"))
            stac_offset = float(tags.get("STAC_REPORTED_OFFSET", tags.get("REFLECTANCE_OFFSET", "0.0")))
            scale, offset, harmonized = resolve_effective_radiometry(b04, stac_scale, stac_offset)
            if tags.get("HARMONIZED_OFFSET_DETECTED", "").lower() == "true":
                harmonized = True
            crs = s4.crs
            transform = s4.transform
            bounds_utm = [round(float(v), 2) for v in s4.bounds]
            bounds_wgs84 = [round(v, 6) for v in reproject_bounds(tuple(s4.bounds), crs, "EPSG:4326")]
    except Exception as exc:
        LOGGER.warning("[%s] Cached tile failed validation (%s); will re-acquire.", district.code, exc)
        return None

    metrics = compute_tile_quality_metrics(b04, b08, scl, scale, offset)
    total_bytes = b04_path.stat().st_size + b08_path.stat().st_size + scl_path.stat().st_size

    return DistrictTileRecord(
        district=district.name,
        slug=district.slug,
        code=district.code,
        source=tags.get("SOURCE", "cached"),
        fallback_reason=tags.get("FALLBACK_REASON") or None,
        stac_item_id=tags.get("STAC_ITEM_ID") or None,
        acquisition_datetime=tags.get("ACQ_DATE") or None,
        scene_cloud_cover_pct=float(tags["SCENE_CLOUD_PCT"]) if tags.get("SCENE_CLOUD_PCT") else None,
        processing_baseline=tags.get("PROCESSING_BASELINE") or None,
        reflectance_scale=scale,
        reflectance_offset=offset,
        stac_reported_offset=stac_offset,
        harmonized_offset_detected=harmonized,
        crs=str(crs),
        width=int(b04.shape[1]),
        height=int(b04.shape[0]),
        pixel_size_m=round(abs(float(transform.a)), 3),
        bounds_utm=bounds_utm,
        bounds_wgs84=bounds_wgs84,
        transform=[round(float(v), 6) for v in (transform.a, transform.b, transform.c, transform.d, transform.e, transform.f)],
        files={
            "B04": _display_path(b04_path),
            "B08": _display_path(b08_path),
            "SCL": _display_path(scl_path),
        },
        total_size_mb=round(total_bytes / (1024 * 1024), 3),
        **metrics,
    )


def _compute_aligned_window(
    src_b04: rasterio.io.DatasetReader,
    center_lat: float,
    center_lon: float,
    tile_size_px: int,
) -> Optional[Window]:
    """Compute a tile_size x tile_size window centered on (lat, lon) inside src_b04."""
    transformer = Transformer.from_crs("EPSG:4326", src_b04.crs, always_xy=True)
    cx, cy = transformer.transform(center_lon, center_lat)
    row_c, col_c = src_b04.index(cx, cy)

    col_off = int(col_c - tile_size_px // 2)
    row_off = int(row_c - tile_size_px // 2)

    # Require the full tile to lie inside the raster extent (no edge padding)
    if (
        col_off < 0
        or row_off < 0
        or col_off + tile_size_px > src_b04.width
        or row_off + tile_size_px > src_b04.height
    ):
        return None
    return Window(col_off=col_off, row_off=row_off, width=tile_size_px, height=tile_size_px)


# TIFF field type byte sizes (RFC/TIFF 6.0)
_TIFF_TYPE_SIZES: Dict[int, int] = {
    1: 1,   # BYTE
    2: 1,   # ASCII
    3: 2,   # SHORT
    4: 4,   # LONG
    5: 8,   # RATIONAL
    6: 1,   # SBYTE
    7: 1,   # UNDEFINED
    8: 2,   # SSHORT
    9: 4,   # SLONG
    10: 8,  # SRATIONAL
    11: 4,  # FLOAT
    12: 8,  # DOUBLE
}
_TIFF_STRUCT_FMT: Dict[int, str] = {1: "B", 3: "H", 4: "I", 12: "d"}


def _http_get_range(
    session: requests.Session,
    url: str,
    start: int,
    end: int,
    timeout_s: int,
    retries: int = 2,
) -> bytes:
    """Fetch an inclusive byte range over TLS-verified HTTPS with transient retries."""
    last_exc: Optional[Exception] = None
    for attempt in range(retries + 1):
        try:
            resp = session.get(
                url,
                headers={"Range": f"bytes={start}-{end}"},
                timeout=(min(15, timeout_s), timeout_s),
                verify=True,
            )
            if resp.status_code in (500, 502, 503, 504) and attempt < retries:
                time.sleep(1.5 * (attempt + 1))
                continue
            if resp.status_code not in (200, 206):
                raise RuntimeError(f"HTTP {resp.status_code} fetching range {start}-{end} from {url}")
            data = resp.content
            if resp.status_code == 200 and start > 0:
                return data[start : end + 1]
            return data
        except requests.RequestException as exc:
            last_exc = exc
            if attempt < retries:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise
    raise RuntimeError(f"Failed range {start}-{end} from {url}: {last_exc}")


def _read_tiff_tag_bytes(
    session: requests.Session,
    url: str,
    header_buf: bytes,
    typ: int,
    count: int,
    raw_val_bytes: bytes,
    timeout_s: int,
) -> bytes:
    """Extract raw bytes for a TIFF IFD entry, fetching past header_buf if needed."""
    nbytes = _TIFF_TYPE_SIZES[typ] * count
    if nbytes <= 4:
        return raw_val_bytes[:nbytes]
    offset = struct.unpack("<I", raw_val_bytes)[0]
    if offset + nbytes <= len(header_buf):
        return header_buf[offset : offset + nbytes]
    return _http_get_range(session, url, offset, offset + nbytes - 1, timeout_s)


def _unpack_tiff_values(data: bytes, typ: int, count: int) -> Tuple[Any, ...]:
    fmt = _TIFF_STRUCT_FMT[typ]
    return struct.unpack(f"<{count}{fmt}", data[: _TIFF_TYPE_SIZES[typ] * count])


def _build_subset_cog_bytes(
    session: requests.Session,
    url: str,
    bounds_utm: Optional[Tuple[float, float, float, float]],
    center_lat_lon: Optional[Tuple[float, float]],
    tile_size_px: Optional[int],
    timeout_s: int,
) -> Tuple[bytes, int, int, Optional[Window]]:
    """Fetch only the intersecting COG tiles over certifi-verified HTTPS into a mini TIFF."""
    hdr = _http_get_range(session, url, 0, 16383, timeout_s)
    if len(hdr) < 8 or hdr[:2] != b"II":
        raise RuntimeError("Unsupported TIFF endianness (expected little-endian 'II')")
    magic, ifd_off = struct.unpack("<HI", hdr[2:8])
    if magic != 42:
        raise RuntimeError(f"Unsupported TIFF magic {magic} (expected Classic TIFF 42)")

    if ifd_off + 2 > len(hdr):
        hdr_extra = _http_get_range(session, url, 0, ifd_off + 4096, timeout_s)
        hdr = hdr_extra
    n_entries = struct.unpack("<H", hdr[ifd_off : ifd_off + 2])[0]
    ifd_end = ifd_off + 2 + n_entries * 12 + 4
    if ifd_end > len(hdr):
        hdr = _http_get_range(session, url, 0, ifd_end + 4096, timeout_s)

    entries: List[Tuple[int, int, int, bytes]] = []
    parsed: Dict[int, Tuple[int, int, bytes]] = {}
    for i in range(n_entries):
        pos = ifd_off + 2 + i * 12
        tag, typ, cnt = struct.unpack("<HHI", hdr[pos : pos + 8])
        raw_val = hdr[pos + 8 : pos + 12]
        if typ not in _TIFF_TYPE_SIZES:
            continue
        val_bytes = _read_tiff_tag_bytes(session, url, hdr, typ, cnt, raw_val, timeout_s)
        entries.append((tag, typ, cnt, val_bytes))
        parsed[tag] = (typ, cnt, val_bytes)

    required = (256, 257, 322, 323, 324, 325, 33550, 33922, 34735)
    missing = [t for t in required if t not in parsed]
    if missing:
        raise RuntimeError(f"COG missing required tiled GeoTIFF tags: {missing}")

    full_w = int(_unpack_tiff_values(parsed[256][2], parsed[256][0], 1)[0])
    full_h = int(_unpack_tiff_values(parsed[257][2], parsed[257][0], 1)[0])
    tile_w = int(_unpack_tiff_values(parsed[322][2], parsed[322][0], 1)[0])
    tile_h = int(_unpack_tiff_values(parsed[323][2], parsed[323][0], 1)[0])
    tile_offsets = _unpack_tiff_values(parsed[324][2], parsed[324][0], parsed[324][1])
    tile_counts = _unpack_tiff_values(parsed[325][2], parsed[325][0], parsed[325][1])
    pixel_scale = _unpack_tiff_values(parsed[33550][2], parsed[33550][0], parsed[33550][1])
    tiepoint = _unpack_tiff_values(parsed[33922][2], parsed[33922][0], parsed[33922][1])

    px_x, px_y = float(pixel_scale[0]), float(pixel_scale[1])
    origin_x = float(tiepoint[3]) - float(tiepoint[0]) * px_x
    origin_y = float(tiepoint[4]) + float(tiepoint[1]) * px_y
    full_transform = from_origin(origin_x, origin_y, px_x, px_y)

    # Probe CRS using a 1-pixel header-only metadata mini-TIFF (or assume from GeoKey tag via rasterio)
    # Build target pixel bounds in full-image coordinates
    target_win: Optional[Window] = None
    if center_lat_lon is not None and tile_size_px is not None:
        # Build lightweight EPSG lookup from GeoKeyDirectoryTag (key 3072 ProjectedCSTypeGeoKey)
        geokeys = _unpack_tiff_values(parsed[34735][2], parsed[34735][0], parsed[34735][1])
        proj_epsg: Optional[int] = None
        for k in range(1, geokeys[3] + 1):
            base = k * 4
            if base + 3 < len(geokeys) and geokeys[base] == 3072 and geokeys[base + 1] == 0:
                proj_epsg = int(geokeys[base + 3])
                break
        if proj_epsg is None:
            raise RuntimeError("Could not resolve ProjectedCSTypeGeoKey (3072) from COG header")
        transformer = Transformer.from_crs("EPSG:4326", f"EPSG:{proj_epsg}", always_xy=True)
        cx, cy = transformer.transform(center_lat_lon[1], center_lat_lon[0])
        row_c = int(math.floor((origin_y - cy) / px_y))
        col_c = int(math.floor((cx - origin_x) / px_x))
        col_off = col_c - tile_size_px // 2
        row_off = row_c - tile_size_px // 2
        if col_off < 0 or row_off < 0 or col_off + tile_size_px > full_w or row_off + tile_size_px > full_h:
            raise RuntimeError("Window lies outside scene extent")
        win_col0, win_row0, win_col1, win_row1 = col_off, row_off, col_off + tile_size_px, row_off + tile_size_px
        target_win = Window(col_off, row_off, tile_size_px, tile_size_px)
    elif bounds_utm is not None:
        left, bottom, right, top = bounds_utm
        win_col0 = max(0, int(math.floor((left - origin_x) / px_x)))
        win_col1 = min(full_w, int(math.ceil((right - origin_x) / px_x)))
        win_row0 = max(0, int(math.floor((origin_y - top) / px_y)))
        win_row1 = min(full_h, int(math.ceil((origin_y - bottom) / px_y)))
    else:
        raise ValueError("Either bounds_utm or center_lat_lon + tile_size_px must be provided")

    tiles_across = math.ceil(full_w / tile_w)
    tiles_down = math.ceil(full_h / tile_h)
    tc0 = max(0, win_col0 // tile_w)
    tc1 = min(tiles_across - 1, max(tc0, (win_col1 - 1) // tile_w))
    tr0 = max(0, win_row0 // tile_h)
    tr1 = min(tiles_down - 1, max(tr0, (win_row1 - 1) // tile_h))

    n_tc = tc1 - tc0 + 1
    n_tr = tr1 - tr0 + 1
    sub_w = min(n_tc * tile_w, full_w - tc0 * tile_w)
    sub_h = min(n_tr * tile_h, full_h - tr0 * tile_h)
    sub_origin_x = origin_x + tc0 * tile_w * px_x
    sub_origin_y = origin_y - tr0 * tile_h * px_y

    # Fetch only intersecting compressed tile payloads over HTTP Range requests
    tile_blobs: List[bytes] = []
    new_counts: List[int] = []
    for tr in range(tr0, tr1 + 1):
        for tc in range(tc0, tc1 + 1):
            t_idx = tr * tiles_across + tc
            t_off = int(tile_offsets[t_idx])
            t_len = int(tile_counts[t_idx])
            if t_len == 0:
                tile_blobs.append(b"")
                new_counts.append(0)
            else:
                blob = _http_get_range(session, url, t_off, t_off + t_len - 1, timeout_s)
                tile_blobs.append(blob)
                new_counts.append(len(blob))

    # Assemble a valid Classic little-endian tiled GeoTIFF in memory (no overview IFD)
    new_tiepoint = struct.pack("<6d", 0.0, 0.0, 0.0, sub_origin_x, sub_origin_y, 0.0)
    patched_entries: List[Tuple[int, int, int, bytes]] = []
    for tag, typ, cnt, val_bytes in entries:
        if tag == 256:
            patched_entries.append((256, 4, 1, struct.pack("<I", sub_w)))
        elif tag == 257:
            patched_entries.append((257, 4, 1, struct.pack("<I", sub_h)))
        elif tag == 324:
            # Placeholder filled after data layout is computed
            patched_entries.append((324, 4, len(tile_blobs), b""))
        elif tag == 325:
            patched_entries.append((325, 4, len(new_counts), struct.pack(f"<{len(new_counts)}I", *new_counts)))
        elif tag == 33922:
            patched_entries.append((33922, 12, 6, new_tiepoint))
        else:
            patched_entries.append((tag, typ, cnt, val_bytes))

    patched_entries.sort(key=lambda e: e[0])
    ifd_start = 8
    ifd_size = 2 + len(patched_entries) * 12 + 4
    extra_buf = bytearray()
    tile_data_start_placeholder = ifd_start + ifd_size

    # Pre-calculate extra tag payload offsets
    tag_offsets: Dict[int, int] = {}
    for tag, typ, cnt, val_bytes in patched_entries:
        nbytes = _TIFF_TYPE_SIZES[typ] * cnt
        if nbytes > 4:
            if len(extra_buf) % 2:
                extra_buf.append(0)
            tag_offsets[tag] = tile_data_start_placeholder + len(extra_buf)
            if tag == 324:
                extra_buf.extend(b"\x00" * nbytes)
            else:
                extra_buf.extend(val_bytes)

    if len(extra_buf) % 4:
        extra_buf.extend(b"\x00" * (4 - (len(extra_buf) % 4)))
    tile_data_base = tile_data_start_placeholder + len(extra_buf)

    # Compute final TileOffsets and patch them into extra_buf or inline slot
    new_offsets: List[int] = []
    cursor = tile_data_base
    for blob in tile_blobs:
        new_offsets.append(cursor if blob else 0)
        cursor += len(blob)
    tile_offsets_bytes = struct.pack(f"<{len(new_offsets)}I", *new_offsets)
    if 324 in tag_offsets:
        rel = tag_offsets[324] - tile_data_start_placeholder
        extra_buf[rel : rel + len(tile_offsets_bytes)] = tile_offsets_bytes

    out = bytearray()
    out.extend(b"II")
    out.extend(struct.pack("<HI", 42, ifd_start))
    out.extend(struct.pack("<H", len(patched_entries)))
    for tag, typ, cnt, val_bytes in patched_entries:
        nbytes = _TIFF_TYPE_SIZES[typ] * cnt
        if nbytes <= 4:
            raw = tile_offsets_bytes if tag == 324 else val_bytes
            raw_padded = raw.ljust(4, b"\x00")
            out.extend(struct.pack("<HHI", tag, typ, cnt) + raw_padded)
        else:
            out.extend(struct.pack("<HHII", tag, typ, cnt, tag_offsets[tag]))
    out.extend(struct.pack("<I", 0))  # next IFD = 0 (single-level GeoTIFF)
    out.extend(extra_buf)
    for blob in tile_blobs:
        if blob:
            out.extend(blob)

    sub_col_off = tc0 * tile_w
    sub_row_off = tr0 * tile_h
    if target_win is not None:
        local_win = Window(
            col_off=int(target_win.col_off - sub_col_off),
            row_off=int(target_win.row_off - sub_row_off),
            width=int(target_win.width),
            height=int(target_win.height),
        )
    else:
        local_win = None
    _ = full_transform  # clarity
    return bytes(out), sub_col_off, sub_row_off, local_win


def _read_window_via_requests_cog(
    session: requests.Session,
    b04_url: str,
    b08_url: str,
    scl_url: str,
    center_lat: float,
    center_lon: float,
    tile_size_px: int,
    timeout_s: int,
) -> Tuple[Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, Any, Affine, Tuple[float, float, float, float]]], Optional[str]]:
    """Read aligned B04/B08/SCL windows using certifi-verified HTTPS Range requests."""
    # Check SCL first after locating exact UTM window from B04 header
    b04_bytes, _, _, b04_local_win = _build_subset_cog_bytes(
        session=session,
        url=b04_url,
        bounds_utm=None,
        center_lat_lon=(center_lat, center_lon),
        tile_size_px=tile_size_px,
        timeout_s=timeout_s,
    )
    if b04_local_win is None:
        return None, "B04 window could not be mapped inside scene"

    with MemoryFile(b04_bytes) as mem4, mem4.open() as src_b04:
        win_transform = src_b04.window_transform(b04_local_win)
        win_bounds = window_bounds(b04_local_win, src_b04.transform)
        win_crs = src_b04.crs
        b04 = src_b04.read(1, window=b04_local_win).astype(np.uint16)

    scl_bytes, _, _, _ = _build_subset_cog_bytes(
        session=session,
        url=scl_url,
        bounds_utm=win_bounds,
        center_lat_lon=None,
        tile_size_px=None,
        timeout_s=timeout_s,
    )
    with MemoryFile(scl_bytes) as mems, mems.open() as src_scl:
        scl_win = from_bounds(*win_bounds, transform=src_scl.transform)
        scl = src_scl.read(
            1,
            window=scl_win,
            out_shape=(tile_size_px, tile_size_px),
            resampling=Resampling.nearest,
            boundless=True,
            fill_value=0,
        ).astype(np.uint8)

    nodata_frac = float(np.count_nonzero(scl == 0)) / float(scl.size)
    cloud_frac = float(np.count_nonzero(np.isin(scl, SCL_CLOUD_CODES))) / float(scl.size)
    if nodata_frac > DEFAULT_MAX_NODATA_FRAC:
        return None, f"AOI nodata {nodata_frac * 100:.1f}% > {DEFAULT_MAX_NODATA_FRAC * 100:.0f}%"
    if cloud_frac > DEFAULT_MAX_WINDOW_CLOUD_FRAC:
        return None, f"AOI cloud/shadow {cloud_frac * 100:.1f}% > {DEFAULT_MAX_WINDOW_CLOUD_FRAC * 100:.0f}%"

    b08_bytes, _, _, _ = _build_subset_cog_bytes(
        session=session,
        url=b08_url,
        bounds_utm=win_bounds,
        center_lat_lon=None,
        tile_size_px=None,
        timeout_s=timeout_s,
    )
    with MemoryFile(b08_bytes) as mem8, mem8.open() as src_b08:
        b08_win = from_bounds(*win_bounds, transform=src_b08.transform)
        b08 = src_b08.read(
            1,
            window=b08_win,
            out_shape=(tile_size_px, tile_size_px),
            resampling=Resampling.bilinear,
            boundless=True,
            fill_value=0,
        ).astype(np.uint16)

    return (b04, b08, scl, win_crs, win_transform, win_bounds), None


def try_download_stac_district(
    district: DistrictSpec,
    out_dir: Path,
    stac_client: Any,
    tile_size_px: int,
    max_cloud_cover: float,
    max_tile_mb: float,
    timeout_s: int,
    date_range: str,
    transport_state: Optional[Dict[str, bool]] = None,
    max_candidates: int = 10,
) -> Tuple[Optional[DistrictTileRecord], Optional[str]]:
    """Attempt to download a real windowed Sentinel-2 L2A tile via Earth Search STAC."""
    est_raw_mb = (tile_size_px * tile_size_px * (2 + 2 + 1)) / (1024 * 1024)
    if est_raw_mb > max_tile_mb:
        return None, f"Estimated uncompressed tile size ({est_raw_mb:.1f} MB) exceeds --max-tile-mb ({max_tile_mb:.1f} MB)"

    approx_bbox = compute_approx_aoi_bbox_wgs84(
        district.center_lat,
        district.center_lon,
        tile_size_px,
        DEFAULT_PIXEL_SIZE_M,
    )

    LOGGER.info("[%s] Querying STAC (%s) cloud<=%.0f%% ...", district.code, date_range, max_cloud_cover)
    search = stac_client.search(
        collections=[SENTINEL2_COLLECTION],
        bbox=list(approx_bbox),
        datetime=date_range,
        query={"eo:cloud_cover": {"lte": max_cloud_cover}},
        max_items=25,
    )
    items = list(search.items())
    if not items:
        return None, f"No STAC scenes found in {date_range} with eo:cloud_cover <= {max_cloud_cover}%"

    items.sort(
        key=lambda it: (
            0 if _bbox_contains(it.bbox, approx_bbox) else 1,
            float(it.properties.get("eo:cloud_cover", 100.0)),
            -(it.datetime.timestamp() if it.datetime else 0.0),
        )
    )

    env_opts = {
        "AWS_NO_SIGN_REQUEST": "YES",
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.TIF",
        "GDAL_HTTP_TIMEOUT": str(timeout_s),
        "GDAL_HTTP_CONNECTTIMEOUT": str(min(15, timeout_s)),
        "GDAL_HTTP_MAX_RETRY": "2",
        "GDAL_HTTP_RETRY_DELAY": "2",
        "VSI_CACHE": "TRUE",
        "VSI_CACHE_SIZE": str(8 * 1024 * 1024),
    }

    last_reason = "No candidate STAC item passed AOI coverage and quality checks"
    best_payload: Optional[Tuple[Any, ...]] = None
    state = transport_state if transport_state is not None else {"use_requests_cog": False}
    http_session = requests.Session()

    try:
        with rasterio.Env(**env_opts):
            for item in items[:max_candidates]:
                _, asset_b04 = resolve_asset(item, "B04")
                _, asset_b08 = resolve_asset(item, "B08")
                _, asset_scl = resolve_asset(item, "SCL")
                if not (asset_b04 and asset_b08 and asset_scl):
                    last_reason = f"STAC item {item.id} missing required assets (B04/B08/SCL)"
                    continue

                if not state["use_requests_cog"]:
                    try:
                        with rasterio.open(asset_b04.href) as src_b04:
                            win = _compute_aligned_window(src_b04, district.center_lat, district.center_lon, tile_size_px)
                            if win is None:
                                last_reason = f"STAC item {item.id} does not fully cover requested {tile_size_px}x{tile_size_px} window"
                                continue

                            win_transform = src_b04.window_transform(win)
                            win_bounds = window_bounds(win, src_b04.transform)
                            win_crs = src_b04.crs

                            with rasterio.open(asset_scl.href) as src_scl:
                                scl_win = from_bounds(*win_bounds, transform=src_scl.transform)
                                scl = src_scl.read(
                                    1,
                                    window=scl_win,
                                    out_shape=(tile_size_px, tile_size_px),
                                    resampling=Resampling.nearest,
                                    boundless=True,
                                    fill_value=0,
                                ).astype(np.uint8)

                            nodata_frac = float(np.count_nonzero(scl == 0)) / float(scl.size)
                            cloud_frac = float(np.count_nonzero(np.isin(scl, SCL_CLOUD_CODES))) / float(scl.size)
                            if nodata_frac > DEFAULT_MAX_NODATA_FRAC:
                                last_reason = f"{item.id} AOI nodata {nodata_frac * 100:.1f}% > {DEFAULT_MAX_NODATA_FRAC * 100:.0f}%"
                                continue
                            if cloud_frac > DEFAULT_MAX_WINDOW_CLOUD_FRAC:
                                last_reason = f"{item.id} AOI cloud/shadow {cloud_frac * 100:.1f}% > {DEFAULT_MAX_WINDOW_CLOUD_FRAC * 100:.0f}%"
                                continue

                            b04 = src_b04.read(1, window=win).astype(np.uint16)

                        with rasterio.open(asset_b08.href) as src_b08:
                            b08_win = from_bounds(*win_bounds, transform=src_b08.transform)
                            b08 = src_b08.read(
                                1,
                                window=b08_win,
                                out_shape=(tile_size_px, tile_size_px),
                                resampling=Resampling.bilinear,
                                boundless=True,
                                fill_value=0,
                            ).astype(np.uint16)
                    except Exception as exc:
                        err_msg = str(exc)
                        if "CERT_TRUST_IS_PARTIAL_CHAIN" in err_msg or "schannel" in err_msg.lower():
                            LOGGER.info(
                                "[%s] GDAL Schannel TLS trust error detected; switching to TLS-verified HTTP Range COG reader.",
                                district.code,
                            )
                            state["use_requests_cog"] = True
                        else:
                            last_reason = f"{item.id} download error: {exc}"
                            LOGGER.warning("[%s] Candidate %s failed: %s", district.code, item.id, exc)
                            continue

                if state["use_requests_cog"]:
                    try:
                        cog_result, cog_reason = _read_window_via_requests_cog(
                            session=http_session,
                            b04_url=asset_b04.href,
                            b08_url=asset_b08.href,
                            scl_url=asset_scl.href,
                            center_lat=district.center_lat,
                            center_lon=district.center_lon,
                            tile_size_px=tile_size_px,
                            timeout_s=timeout_s,
                        )
                        if cog_result is None:
                            last_reason = f"{item.id}: {cog_reason}"
                            LOGGER.debug("[%s] Skipping %s", district.code, last_reason)
                            continue
                        b04, b08, scl, win_crs, win_transform, win_bounds = cog_result
                    except Exception as exc:
                        last_reason = f"{item.id} range-read error: {exc}"
                        LOGGER.warning("[%s] Candidate %s range-read failed: %s", district.code, item.id, exc)
                        continue

                stac_scale, stac_offset = extract_radiometric_params(asset_b04)
                scale, offset, harmonized = resolve_effective_radiometry(b04, stac_scale, stac_offset)
                if harmonized:
                    LOGGER.info(
                        "[%s] Detected harmonized Earth Search DN values for %s (using offset=0.0 instead of STAC-reported %.2f).",
                        district.code,
                        item.id,
                        stac_offset,
                    )
                metrics = compute_tile_quality_metrics(b04, b08, scl, scale, offset)
                if metrics["window_nodata_pct"] > DEFAULT_MAX_NODATA_FRAC * 100.0:
                    last_reason = f"{item.id} combined B04/B08/SCL nodata {metrics['window_nodata_pct']:.1f}%"
                    continue

                best_payload = (
                    item,
                    b04,
                    b08,
                    scl,
                    win_crs,
                    win_transform,
                    win_bounds,
                    scale,
                    offset,
                    stac_offset,
                    harmonized,
                    metrics,
                )
                break
    finally:
        http_session.close()

    if best_payload is None:
        return None, last_reason

    item, b04, b08, scl, win_crs, win_transform, win_bounds, scale, offset, stac_offset, harmonized, metrics = best_payload
    acq_dt = item.datetime.isoformat() if item.datetime else str(item.properties.get("datetime", ""))
    scene_cloud = float(item.properties.get("eo:cloud_cover", 0.0))
    baseline = str(item.properties.get("s2:processing_baseline", ""))

    common_tags = {
        "DISTRICT": district.name,
        "DISTRICT_CODE": district.code,
        "SOURCE": "stac_real",
        "STAC_API": STAC_API_URL,
        "STAC_ITEM_ID": item.id,
        "ACQ_DATE": acq_dt,
        "SCENE_CLOUD_PCT": f"{scene_cloud:.2f}",
        "PROCESSING_BASELINE": baseline,
        "REFLECTANCE_SCALE": str(scale),
        "REFLECTANCE_OFFSET": str(offset),
        "STAC_REPORTED_OFFSET": str(stac_offset),
        "HARMONIZED_OFFSET_DETECTED": str(harmonized).lower(),
    }

    b04_path = out_dir / f"{district.slug}_B04.tif"
    b08_path = out_dir / f"{district.slug}_B08.tif"
    scl_path = out_dir / f"{district.slug}_SCL.tif"

    write_geotiff(b04_path, b04, win_crs, win_transform, 0, "Sentinel-2 B04 Red (665nm)", common_tags)
    write_geotiff(b08_path, b08, win_crs, win_transform, 0, "Sentinel-2 B08 NIR (842nm)", common_tags)
    write_geotiff(scl_path, scl, win_crs, win_transform, 0, "Sentinel-2 SCL Scene Classification (aligned 10m)", common_tags)

    total_mb = (b04_path.stat().st_size + b08_path.stat().st_size + scl_path.stat().st_size) / (1024 * 1024)
    if total_mb > max_tile_mb:
        for p in (b04_path, b08_path, scl_path):
            p.unlink(missing_ok=True)
        return None, f"Saved tile ({total_mb:.2f} MB) exceeded --max-tile-mb ({max_tile_mb:.1f} MB)"

    bounds_wgs84 = [round(v, 6) for v in reproject_bounds(tuple(win_bounds), win_crs, "EPSG:4326")]
    LOGGER.info(
        "[%s] Downloaded REAL STAC tile %s (%s) | cloud=%.1f%% | veg=%.1f%% | med_NDVI=%s | %.2f MB",
        district.code,
        item.id,
        acq_dt[:10],
        metrics["window_cloud_pct"],
        metrics["valid_vegetation_pct"],
        metrics["approx_veg_ndvi_median"],
        total_mb,
    )

    return (
        DistrictTileRecord(
            district=district.name,
            slug=district.slug,
            code=district.code,
            source="stac_real",
            fallback_reason=None,
            stac_item_id=item.id,
            acquisition_datetime=acq_dt,
            scene_cloud_cover_pct=round(scene_cloud, 2),
            processing_baseline=baseline or None,
            reflectance_scale=scale,
            reflectance_offset=offset,
            stac_reported_offset=stac_offset,
            harmonized_offset_detected=harmonized,
            crs=str(win_crs),
            width=tile_size_px,
            height=tile_size_px,
            pixel_size_m=round(abs(float(win_transform.a)), 3),
            bounds_utm=[round(float(v), 2) for v in win_bounds],
            bounds_wgs84=bounds_wgs84,
            transform=[
                round(float(v), 6)
                for v in (
                    win_transform.a,
                    win_transform.b,
                    win_transform.c,
                    win_transform.d,
                    win_transform.e,
                    win_transform.f,
                )
            ],
            files={
                "B04": _display_path(b04_path),
                "B08": _display_path(b08_path),
                "SCL": _display_path(scl_path),
            },
            total_size_mb=round(total_mb, 3),
            **metrics,
        ),
        None,
    )


def _generate_district_polygons_utm(
    district: DistrictSpec,
    bounds_utm: Tuple[float, float, float, float],
    num_fields: int,
    seed: int,
) -> List[Tuple[Polygon, Dict[str, Any]]]:
    """Generate realistic non-overlapping rectilinear South Punjab field parcels inside bounds_utm."""
    rng = np.random.default_rng(seed)
    left, bottom, right, top = bounds_utm
    width_m = right - left
    height_m = top - bottom
    margin_x = width_m * 0.08
    margin_y = height_m * 0.08

    inner_left = left + margin_x
    inner_right = right - margin_x
    inner_bottom = bottom + margin_y
    inner_top = top - margin_y

    # Organize fields into realistic canal-command grid blocks (e.g., 10 cols x 6 rows = 60)
    cols = max(2, int(round(math.sqrt(num_fields * (width_m / height_m) * 1.4))))
    rows = max(2, int(math.ceil(num_fields / cols)))
    cell_w = (inner_right - inner_left) / cols
    cell_h = (inner_top - inner_bottom) / rows

    irrigation_options = ("Canal", "Canal + Tubewell", "Tubewell", "Drip")
    irrigation_weights = (0.45, 0.35, 0.16, 0.04)

    features: List[Tuple[Polygon, Dict[str, Any]]] = []
    idx = 0
    for r in range(rows):
        for c in range(cols):
            if idx >= num_fields:
                break
            idx += 1

            # Slightly varied agricultural parcel dimensions (~250m-560m => ~6-28 ha)
            cx = inner_left + (c + 0.5 + float(rng.uniform(-0.10, 0.10))) * cell_w
            cy = inner_bottom + (r + 0.5 + float(rng.uniform(-0.10, 0.10))) * cell_h
            fw = cell_w * float(rng.uniform(0.42, 0.72))
            fh = cell_h * float(rng.uniform(0.40, 0.68))

            # Mild field rotation simulating local canal orientation
            angle = float(rng.uniform(-0.12, 0.12))
            ca, sa = math.cos(angle), math.sin(angle)
            half_w, half_h = fw / 2.0, fh / 2.0
            local_corners = [(-half_w, -half_h), (half_w, -half_h), (half_w, half_h), (-half_w, half_h)]
            coords = [(cx + x * ca - y * sa, cy + x * sa + y * ca) for x, y in local_corners]

            # Clamp softly within inner bounds so every parcel stays cleanly inside the GeoTIFF
            coords = [
                (
                    min(max(x, left + width_m * 0.03), right - width_m * 0.03),
                    min(max(y, bottom + height_m * 0.03), top - height_m * 0.03),
                )
                for x, y in coords
            ]
            poly_utm = Polygon(coords)
            area_ha = round(poly_utm.area / 10_000.0, 2)

            # Distribute representative crop health regimes (used by fallback tile synthesis)
            health_roll = float(rng.random())
            if health_roll < 0.60:
                sim_regime = "healthy"
            elif health_roll < 0.85:
                sim_regime = "moderate_stress"
            else:
                sim_regime = "severe_stress"

            props: Dict[str, Any] = {
                "field_id": f"{district.code}-{idx:03d}",
                "district": district.name,
                "district_slug": district.slug,
                "tehsil": str(rng.choice(district.tehsils)),
                "crop_type": str(rng.choice(district.dominant_crops)),
                "irrigation_type": str(rng.choice(irrigation_options, p=irrigation_weights)),
                "soil_zone": str(rng.choice(district.soil_zones)),
                "area_ha": area_ha,
                "_sim_regime": sim_regime,
            }
            features.append((poly_utm, props))
    return features


def _smooth_noise(rng: np.random.Generator, height: int, width: int, coarse: int = 16) -> np.ndarray:
    """Generate smooth 2D field variation via bilinear upsampling of a coarse noise grid."""
    gh = max(2, height // coarse)
    gw = max(2, width // coarse)
    grid = rng.standard_normal((gh, gw)).astype(np.float32)

    y_idx = np.linspace(0, gh - 1, height, dtype=np.float32)
    x_idx = np.linspace(0, gw - 1, width, dtype=np.float32)
    y0 = np.floor(y_idx).astype(np.int32)
    x0 = np.floor(x_idx).astype(np.int32)
    y1 = np.minimum(y0 + 1, gh - 1)
    x1 = np.minimum(x0 + 1, gw - 1)
    wy = (y_idx - y0)[:, None]
    wx = (x_idx - x0)[None, :]

    top_row = grid[y0[:, None], x0[None, :]] * (1.0 - wx) + grid[y0[:, None], x1[None, :]] * wx
    bot_row = grid[y1[:, None], x0[None, :]] * (1.0 - wx) + grid[y1[:, None], x1[None, :]] * wx
    return top_row * (1.0 - wy) + bot_row * wy


def generate_synthetic_district_tile(
    district: DistrictSpec,
    out_dir: Path,
    tile_size_px: int,
    fields_per_district: int,
    fallback_reason: str,
    seed: int,
) -> DistrictTileRecord:
    """Generate a physically realistic Sentinel-2-style synthetic tile (B04, B08, SCL)."""
    rng = np.random.default_rng(seed)
    crs = f"EPSG:{district.utm_epsg}"
    transformer = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    cx, cy = transformer.transform(district.center_lon, district.center_lat)

    half_m = (tile_size_px * DEFAULT_PIXEL_SIZE_M) / 2.0
    # Snap origin to clean 10 m grid
    left = math.floor((cx - half_m) / DEFAULT_PIXEL_SIZE_M) * DEFAULT_PIXEL_SIZE_M
    top = math.ceil((cy + half_m) / DEFAULT_PIXEL_SIZE_M) * DEFAULT_PIXEL_SIZE_M
    right = left + tile_size_px * DEFAULT_PIXEL_SIZE_M
    bottom = top - tile_size_px * DEFAULT_PIXEL_SIZE_M
    transform = from_origin(left, top, DEFAULT_PIXEL_SIZE_M, DEFAULT_PIXEL_SIZE_M)
    bounds_utm = (left, bottom, right, top)

    # Background agricultural mosaic with smooth spatial heterogeneity
    bg_noise = _smooth_noise(rng, tile_size_px, tile_size_px, coarse=max(16, tile_size_px // 32))
    fine_noise = rng.normal(0.0, 0.018, size=(tile_size_px, tile_size_px)).astype(np.float32)

    # Background mix of fallow soil and light vegetation in L2A reflectance (0..1)
    red_refl = np.clip(0.11 - 0.025 * bg_noise - 0.015 * district.veg_vigor_bias + fine_noise, 0.02, 0.45)
    nir_refl = np.clip(0.30 + 0.055 * bg_noise + 0.04 * district.veg_vigor_bias + fine_noise * 1.4, 0.05, 0.65)
    scl = np.where((nir_refl - red_refl) / (nir_refl + red_refl + 1e-5) > 0.25, 4, 5).astype(np.uint8)

    # Add a meandering irrigation canal / river channel (SCL = 6 water)
    ys, xs = np.mgrid[0:tile_size_px, 0:tile_size_px]
    canal_phase = float(rng.uniform(0.0, 2.0 * math.pi))
    canal_center_x = (
        tile_size_px * float(rng.uniform(0.25, 0.75))
        + tile_size_px * 0.09 * np.sin(ys / (tile_size_px * 0.22) + canal_phase)
    )
    canal_half_width = max(3.0, tile_size_px * 0.008)
    canal_mask = np.abs(xs - canal_center_x) <= canal_half_width
    red_refl[canal_mask] = np.clip(0.035 + rng.normal(0, 0.005, size=np.count_nonzero(canal_mask)), 0.01, 0.08)
    nir_refl[canal_mask] = np.clip(0.022 + rng.normal(0, 0.005, size=np.count_nonzero(canal_mask)), 0.005, 0.07)
    scl[canal_mask] = 6

    # Paint field parcels with healthy, moderately stressed, and severely stressed reflectance
    parcels = _generate_district_polygons_utm(district, bounds_utm, fields_per_district, seed=seed + 100)
    for poly_utm, props in parcels:
        mask = rasterize(
            [(poly_utm, 1)],
            out_shape=(tile_size_px, tile_size_px),
            transform=transform,
            fill=0,
            dtype=np.uint8,
        ).astype(bool)
        n_pix = int(np.count_nonzero(mask))
        if n_pix == 0:
            continue

        regime = props["_sim_regime"]
        bias = district.veg_vigor_bias
        if regime == "healthy":
            r_mu = max(0.03, 0.055 - 0.15 * bias + float(rng.uniform(-0.012, 0.015)))
            n_mu = min(0.65, 0.42 + 0.35 * bias + float(rng.uniform(-0.04, 0.06)))
            scl_val = 4
        elif regime == "moderate_stress":
            r_mu = 0.115 + float(rng.uniform(-0.018, 0.022))
            n_mu = 0.255 + float(rng.uniform(-0.035, 0.035))
            scl_val = 4
        else:
            r_mu = 0.175 + float(rng.uniform(-0.02, 0.03))
            n_mu = 0.235 + float(rng.uniform(-0.025, 0.025))
            scl_val = 5

        patch_grad = bg_noise[mask] * 0.018
        red_refl[mask] = np.clip(r_mu + patch_grad + rng.normal(0.0, 0.010, size=n_pix), 0.015, 0.50)
        nir_refl[mask] = np.clip(n_mu - patch_grad * 1.6 + rng.normal(0.0, 0.018, size=n_pix), 0.05, 0.72)
        scl[mask] = scl_val

    # Inject a few realistic patchy cumulus clouds (SCL=9/8) + offset cloud shadows (SCL=3)
    cloud_noise = _smooth_noise(rng, tile_size_px, tile_size_px, coarse=max(12, tile_size_px // 24))
    n_clouds = 4
    cloud_core = np.zeros((tile_size_px, tile_size_px), dtype=bool)
    cloud_halo = np.zeros((tile_size_px, tile_size_px), dtype=bool)
    shadow_mask = np.zeros((tile_size_px, tile_size_px), dtype=bool)
    shadow_dy = int(tile_size_px * 0.028)
    shadow_dx = int(tile_size_px * 0.022)

    for _ in range(n_clouds):
        cy_px = float(rng.uniform(tile_size_px * 0.12, tile_size_px * 0.88))
        cx_px = float(rng.uniform(tile_size_px * 0.12, tile_size_px * 0.88))
        rad = float(rng.uniform(tile_size_px * 0.04, tile_size_px * 0.095))
        dist = np.sqrt(((ys - cy_px) / 0.85) ** 2 + ((xs - cx_px) / 1.15) ** 2) + cloud_noise * (rad * 0.25)
        core = dist < rad * 0.72
        halo = (dist >= rad * 0.72) & (dist < rad)
        cloud_core |= core
        cloud_halo |= halo

        s_dist = np.sqrt(((ys - (cy_px + shadow_dy)) / 0.85) ** 2 + ((xs - (cx_px + shadow_dx)) / 1.15) ** 2)
        s_dist = s_dist + cloud_noise * (rad * 0.20)
        shadow_mask |= s_dist < rad * 0.82

    # Apply shadows first so clouds stay on top
    shadow_only = shadow_mask & (~cloud_core) & (~cloud_halo)
    red_refl[shadow_only] *= 0.38
    nir_refl[shadow_only] *= 0.40
    scl[shadow_only] = 3

    red_refl[cloud_halo] = np.clip(0.38 + rng.normal(0.0, 0.04, size=np.count_nonzero(cloud_halo)), 0.22, 0.75)
    nir_refl[cloud_halo] = np.clip(0.41 + rng.normal(0.0, 0.04, size=np.count_nonzero(cloud_halo)), 0.25, 0.78)
    scl[cloud_halo] = 8

    red_refl[cloud_core] = np.clip(0.68 + rng.normal(0.0, 0.06, size=np.count_nonzero(cloud_core)), 0.48, 0.95)
    nir_refl[cloud_core] = np.clip(0.70 + rng.normal(0.0, 0.06, size=np.count_nonzero(cloud_core)), 0.50, 0.96)
    scl[cloud_core] = 9

    # Convert reflectance to Sentinel-2 L2A uint16 DN scale (0..10000, scale=0.0001, offset=0.0)
    b04 = np.clip(np.round(red_refl * 10_000.0), 1, 10_000).astype(np.uint16)
    b08 = np.clip(np.round(nir_refl * 10_000.0), 1, 10_000).astype(np.uint16)

    acq_dt = datetime.now(timezone.utc).replace(hour=5, minute=45, second=0, microsecond=0).isoformat()
    scale, offset = 0.0001, 0.0
    metrics = compute_tile_quality_metrics(b04, b08, scl, scale, offset)

    tags = {
        "DISTRICT": district.name,
        "DISTRICT_CODE": district.code,
        "SOURCE": "synthetic_fallback",
        "FALLBACK_REASON": fallback_reason[:240],
        "STAC_ITEM_ID": f"SYNTH_{district.code}_{acq_dt[:10].replace('-', '')}",
        "ACQ_DATE": acq_dt,
        "SCENE_CLOUD_PCT": f"{metrics['window_cloud_pct']:.2f}",
        "PROCESSING_BASELINE": "SYNTH-1.0",
        "REFLECTANCE_SCALE": str(scale),
        "REFLECTANCE_OFFSET": str(offset),
        "STAC_REPORTED_OFFSET": str(offset),
        "HARMONIZED_OFFSET_DETECTED": "false",
    }

    b04_path = out_dir / f"{district.slug}_B04.tif"
    b08_path = out_dir / f"{district.slug}_B08.tif"
    scl_path = out_dir / f"{district.slug}_SCL.tif"

    write_geotiff(b04_path, b04, crs, transform, 0, "Synthetic Sentinel-2 B04 Red (665nm)", tags)
    write_geotiff(b08_path, b08, crs, transform, 0, "Synthetic Sentinel-2 B08 NIR (842nm)", tags)
    write_geotiff(scl_path, scl, crs, transform, 0, "Synthetic Sentinel-2 SCL Scene Classification", tags)

    total_mb = (b04_path.stat().st_size + b08_path.stat().st_size + scl_path.stat().st_size) / (1024 * 1024)
    bounds_wgs84 = [round(v, 6) for v in reproject_bounds(bounds_utm, crs, "EPSG:4326")]

    LOGGER.warning(
        "[%s] Generated SYNTHETIC fallback tile (%s) | cloud=%.1f%% | veg=%.1f%% | med_NDVI=%s | %.2f MB",
        district.code,
        fallback_reason,
        metrics["window_cloud_pct"],
        metrics["valid_vegetation_pct"],
        metrics["approx_veg_ndvi_median"],
        total_mb,
    )

    return DistrictTileRecord(
        district=district.name,
        slug=district.slug,
        code=district.code,
        source="synthetic_fallback",
        fallback_reason=fallback_reason,
        stac_item_id=tags["STAC_ITEM_ID"],
        acquisition_datetime=acq_dt,
        scene_cloud_cover_pct=metrics["window_cloud_pct"],
        processing_baseline="SYNTH-1.0",
        reflectance_scale=scale,
        reflectance_offset=offset,
        stac_reported_offset=offset,
        harmonized_offset_detected=False,
        crs=crs,
        width=tile_size_px,
        height=tile_size_px,
        pixel_size_m=DEFAULT_PIXEL_SIZE_M,
        bounds_utm=[round(float(v), 2) for v in bounds_utm],
        bounds_wgs84=bounds_wgs84,
        transform=[round(float(v), 6) for v in (transform.a, transform.b, transform.c, transform.d, transform.e, transform.f)],
        files={
            "B04": _display_path(b04_path),
            "B08": _display_path(b08_path),
            "SCL": _display_path(scl_path),
        },
        total_size_mb=round(total_mb, 3),
        **metrics,
    )


def build_fields_geojson(
    records: Sequence[DistrictTileRecord],
    fields_per_district: int,
    base_seed: int,
    output_path: Path,
) -> Dict[str, Any]:
    """Build EPSG:4326 GeoJSON field polygons aligned strictly inside each district tile."""
    features: List[Dict[str, Any]] = []
    for idx, rec in enumerate(records):
        district = DISTRICT_BY_SLUG[rec.slug]
        seed = base_seed + idx * 1000
        bounds_utm = (rec.bounds_utm[0], rec.bounds_utm[1], rec.bounds_utm[2], rec.bounds_utm[3])
        parcels = _generate_district_polygons_utm(district, bounds_utm, fields_per_district, seed=seed + 100)

        to_wgs84 = Transformer.from_crs(rec.crs, "EPSG:4326", always_xy=True)
        for poly_utm, props in parcels:
            xs_u, ys_u = zip(*poly_utm.exterior.coords)
            lons, lats = to_wgs84.transform(list(xs_u), list(ys_u))
            rounded_coords = [
                (round(float(x), 6), round(float(y), 6))
                for x, y in zip(lons, lats)
            ]
            poly_clean = Polygon(rounded_coords)
            centroid = poly_clean.centroid
            props_clean = {k: v for k, v in props.items() if k != "_sim_regime"}
            props_full = {
                **props_clean,
                "centroid_lon": round(float(centroid.x), 6),
                "centroid_lat": round(float(centroid.y), 6),
                "tile_source": rec.source,
                "tile_crs": rec.crs,
            }
            if rec.source == "synthetic_fallback":
                props_full["synthetic_health_regime"] = props["_sim_regime"]
            features.append(
                {
                    "type": "Feature",
                    "id": props_full["field_id"],
                    "properties": props_full,
                    "geometry": mapping(poly_clean),
                }
            )

    geojson: Dict[str, Any] = {
        "type": "FeatureCollection",
        "name": "south_punjab_fields",
        "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:OGC:1.3:CRS84"}},
        "metadata": {
            "project": PROJECT_METADATA["title"],
            "institution": PROJECT_METADATA["institution"],
            "group": PROJECT_METADATA["group"],
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "district_count": len(records),
            "field_count": len(features),
        },
        "features": features,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(geojson, indent=2), encoding="utf-8")
    LOGGER.info("Wrote %d field polygons across %d districts to %s", len(features), len(records), output_path)
    return geojson


def validate_outputs(records: Sequence[DistrictTileRecord], geojson_path: Path) -> Dict[str, Any]:
    """Verify GeoTIFF readability, band alignment, and polygon-inside-tile coverage."""
    geojson = json.loads(geojson_path.read_text(encoding="utf-8"))
    features_by_slug: Dict[str, List[Any]] = {}
    for feat in geojson["features"]:
        slug = feat["properties"]["district_slug"]
        features_by_slug.setdefault(slug, []).append(shape(feat["geometry"]))

    all_ok = True
    checks: List[Dict[str, Any]] = []
    for rec in records:
        paths = {band: PROJECT_ROOT / rel for band, rel in rec.files.items()}
        missing = [b for b, p in paths.items() if not p.exists()]
        if missing:
            all_ok = False
            checks.append({"slug": rec.slug, "ok": False, "error": f"Missing bands: {missing}"})
            continue

        shapes = {}
        crs_set = set()
        for band, p in paths.items():
            with rasterio.open(p) as src:
                shapes[band] = (src.height, src.width)
                crs_set.add(str(src.crs))

        aligned = len(set(shapes.values())) == 1 and len(crs_set) == 1
        polys = features_by_slug.get(rec.slug, [])
        left, bottom, right, top = rec.bounds_wgs84
        inside_count = sum(
            1
            for poly in polys
            if poly.bounds[0] >= left and poly.bounds[1] >= bottom and poly.bounds[2] <= right and poly.bounds[3] <= top
        )
        ok = aligned and len(polys) > 0 and inside_count == len(polys)
        if not ok:
            all_ok = False
        checks.append(
            {
                "slug": rec.slug,
                "ok": ok,
                "bands_aligned": aligned,
                "fields_total": len(polys),
                "fields_inside_tile": inside_count,
            }
        )

    return {"all_checks_passed": all_ok, "districts": checks}


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    default_end = datetime.now(timezone.utc).date()
    default_start = default_end - timedelta(days=180)
    parser = argparse.ArgumentParser(
        description="Download Sentinel-2 L2A bands for South Punjab districts with synthetic fallback."
    )
    parser.add_argument(
        "--districts",
        nargs="+",
        choices=[d.slug for d in DISTRICTS],
        default=[d.slug for d in DISTRICTS],
        help="District slugs to acquire (default: all 5).",
    )
    parser.add_argument(
        "--tile-size",
        type=int,
        default=DEFAULT_TILE_SIZE_PX,
        help=f"Square tile dimension in pixels at 10 m resolution (default: {DEFAULT_TILE_SIZE_PX}).",
    )
    parser.add_argument(
        "--max-cloud",
        type=float,
        default=DEFAULT_MAX_CLOUD_COVER,
        help=f"Maximum scene cloud cover percentage for STAC query (default: {DEFAULT_MAX_CLOUD_COVER}).",
    )
    parser.add_argument(
        "--max-tile-mb",
        type=float,
        default=DEFAULT_MAX_TILE_MB,
        help=f"Per-district size ceiling in MB before falling back to synthetic (default: {DEFAULT_MAX_TILE_MB}).",
    )
    parser.add_argument(
        "--date-range",
        type=str,
        default=f"{default_start.isoformat()}/{default_end.isoformat()}",
        help="ISO-8601 date range for STAC search (default: last 180 days).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_HTTP_TIMEOUT_S,
        help=f"HTTP read timeout per COG request in seconds (default: {DEFAULT_HTTP_TIMEOUT_S}).",
    )
    parser.add_argument(
        "--fields-per-district",
        type=int,
        default=60,
        help="Number of GeoJSON field polygons to generate per district (default: 60).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic RNG seed for polygons and synthetic fallback tiles (default: 42).",
    )
    parser.add_argument(
        "--fallback-only",
        action="store_true",
        help="Skip STAC API and generate synthetic Sentinel-2-style tiles for all districts.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download or regenerate district tiles even if valid files already exist.",
    )
    parser.add_argument(
        "--force-polygons",
        action="store_true",
        help="Regenerate south_punjab_fields.geojson even if it already exists.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    configure_logging(args.verbose)

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    POLYGONS_DIR.mkdir(parents=True, exist_ok=True)

    selected_districts = [DISTRICT_BY_SLUG[s] for s in args.districts]
    LOGGER.info(
        "Starting Phase 1 dataset acquisition for %d districts (%dx%d px, 10 m) ...",
        len(selected_districts),
        args.tile_size,
        args.tile_size,
    )

    stac_client: Any = None
    stac_init_error: Optional[str] = None
    if not args.fallback_only:
        if Client is None:
            stac_init_error = "pystac-client is not installed"
        else:
            try:
                LOGGER.info("Connecting to STAC API: %s", STAC_API_URL)
                stac_client = Client.open(STAC_API_URL)
            except Exception as exc:
                stac_init_error = f"Failed to open STAC API: {exc}"
                LOGGER.warning("%s — falling back to synthetic tiles.", stac_init_error)

    transport_state: Dict[str, bool] = {"use_requests_cog": False}
    records: List[DistrictTileRecord] = []
    for idx, district in enumerate(selected_districts):
        district_dir = RAW_DATA_DIR / district.slug
        district_dir.mkdir(parents=True, exist_ok=True)
        seed = args.seed + idx * 1000

        if not args.force:
            cached = load_cached_tile_record(district, district_dir, args.tile_size)
            if cached is not None:
                LOGGER.info("[%s] Using existing valid tile (%s, %.2f MB).", district.code, cached.source, cached.total_size_mb)
                records.append(cached)
                continue

        record: Optional[DistrictTileRecord] = None
        fallback_reason: Optional[str] = None

        if args.fallback_only:
            fallback_reason = "fallback_only flag requested"
        elif stac_client is None:
            fallback_reason = stac_init_error or "STAC client unavailable"
        else:
            record, fallback_reason = try_download_stac_district(
                district=district,
                out_dir=district_dir,
                stac_client=stac_client,
                tile_size_px=args.tile_size,
                max_cloud_cover=args.max_cloud,
                max_tile_mb=args.max_tile_mb,
                timeout_s=args.timeout,
                date_range=args.date_range,
                transport_state=transport_state,
            )

        if record is None:
            record = generate_synthetic_district_tile(
                district=district,
                out_dir=district_dir,
                tile_size_px=args.tile_size,
                fields_per_district=args.fields_per_district,
                fallback_reason=fallback_reason or "unknown download failure",
                seed=seed,
            )

        records.append(record)

    if args.force_polygons or args.force or not FIELDS_GEOJSON_PATH.exists():
        build_fields_geojson(
            records=records,
            fields_per_district=args.fields_per_district,
            base_seed=args.seed,
            output_path=FIELDS_GEOJSON_PATH,
        )
    else:
        LOGGER.info("Using existing field polygons at %s", FIELDS_GEOJSON_PATH)

    validation = validate_outputs(records, FIELDS_GEOJSON_PATH)
    real_count = sum(1 for r in records if r.source == "stac_real")
    synth_count = sum(1 for r in records if r.source == "synthetic_fallback")
    total_size_mb = round(sum(r.total_size_mb for r in records), 3)

    manifest = {
        "project": PROJECT_METADATA,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "stac_api_url": STAC_API_URL,
        "collection": SENTINEL2_COLLECTION,
        "polygons_file": str(FIELDS_GEOJSON_PATH.relative_to(PROJECT_ROOT).as_posix()),
        "summary": {
            "total_districts": len(records),
            "stac_real_tiles": real_count,
            "synthetic_fallback_tiles": synth_count,
            "total_size_mb": total_size_mb,
            "validation_passed": validation["all_checks_passed"],
        },
        "validation": validation,
        "districts": [asdict(r) for r in records],
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    LOGGER.info("Saved dataset manifest to %s", MANIFEST_PATH)

    print("\n" + "=" * 96)
    print(f"{'District':<18} {'Source':<20} {'Date':<12} {'Shape':<11} {'Cloud%':>7} {'Veg%':>7} {'NDVI':>7} {'SizeMB':>7}")
    print("-" * 96)
    for r in records:
        dt_str = (r.acquisition_datetime or "-")[:10]
        ndvi_str = f"{r.approx_veg_ndvi_median:.3f}" if r.approx_veg_ndvi_median is not None else "N/A"
        print(
            f"{r.district:<18} {r.source:<20} {dt_str:<12} {f'{r.width}x{r.height}':<11} "
            f"{r.window_cloud_pct:>7.1f} {r.valid_vegetation_pct:>7.1f} {ndvi_str:>7} {r.total_size_mb:>7.2f}"
        )
    print("-" * 96)
    print(
        f"Total: {len(records)} districts | real={real_count} | synthetic={synth_count} | "
        f"size={total_size_mb:.2f} MB | validation={'PASSED' if validation['all_checks_passed'] else 'FAILED'}"
    )
    print("=" * 96)

    return 0 if validation["all_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
