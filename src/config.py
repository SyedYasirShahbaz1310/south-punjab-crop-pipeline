"""Shared project configuration for the South Punjab Crop Monitoring Pipeline.

MNS University of Agriculture, Multan (MNSUAM) — Group 11
Complex Computing Problem (CCP): Scalable District-Scale Crop Monitoring Pipeline
on a Hybrid Cluster.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

# Project paths
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
ASSETS_DIR: Path = PROJECT_ROOT / "assets"
LOGO_PATH: Path = ASSETS_DIR / "mnsuam_logo.png"

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
CHECKPOINTS_DIR: Path = DATA_DIR / "checkpoints"
POLYGONS_DIR: Path = DATA_DIR / "polygons"
FIELDS_GEOJSON_PATH: Path = POLYGONS_DIR / "south_punjab_fields.geojson"
MANIFEST_PATH: Path = RAW_DATA_DIR / "download_manifest.json"

RESULTS_DIR: Path = PROJECT_ROOT / "results"
PLOTS_DIR: Path = RESULTS_DIR / "plots"
TABLES_DIR: Path = RESULTS_DIR / "tables"
LOGS_DIR: Path = RESULTS_DIR / "logs"

# Team metadata
PROJECT_METADATA: Dict[str, object] = {
    "title": "Scalable District-Scale Crop Monitoring Pipeline on a Hybrid Cluster",
    "course": "Parallel & Distributed Computing (Complex Computing Problem - CCP)",
    "institution": "Muhammad Nawaz Sharif University of Agriculture, Multan (MNSUAM)",
    "group": "Group 11",
    "members": [
        "Syed Yasir Shahbaz",
        "Syed Ghulam Moiudin",
        "Muhammad Junaid Khan",
        "Muhammad Abdullah",
        "Asadullah",
    ],
    "instructor": "Ms. Mehak Rehman",
    "logo_path": "assets/mnsuam_logo.png",
}

# Element84 Earth Search STAC API (free, no API key required)
STAC_API_URL: str = "https://earth-search.aws.element84.com/v1"
SENTINEL2_COLLECTION: str = "sentinel-2-l2a"

# Canonical band names -> Earth Search v1 asset key candidates (checked in order)
BAND_ASSET_MAP: Dict[str, Tuple[str, ...]] = {
    "B04": ("red", "B04"),
    "B08": ("nir", "B08"),
    "SCL": ("scl", "SCL"),
}

# Sentinel-2 L2A acquisition defaults
DEFAULT_PIXEL_SIZE_M: float = 10.0
DEFAULT_TILE_SIZE_PX: int = 1024  # 10.24 km x 10.24 km window per district
DEFAULT_MAX_CLOUD_COVER: float = 20.0
DEFAULT_MAX_WINDOW_CLOUD_FRAC: float = 0.45
DEFAULT_MAX_NODATA_FRAC: float = 0.15
DEFAULT_MAX_TILE_MB: float = 50.0  # per-district safety cap for local testing
DEFAULT_HTTP_TIMEOUT_S: int = 45
DEFAULT_FALLBACK_UTM_EPSG: int = 32642  # UTM Zone 42N covers all 5 districts

# ESA Sentinel-2 Scene Classification Layer (SCL) codes
SCL_CLASSES: Dict[int, str] = {
    0: "no_data",
    1: "saturated_or_defective",
    2: "dark_area_pixels",
    3: "cloud_shadows",
    4: "vegetation",
    5: "not_vegetated",
    6: "water",
    7: "unclassified",
    8: "cloud_medium_probability",
    9: "cloud_high_probability",
    10: "thin_cirrus",
    11: "snow_or_ice",
}
SCL_CLOUD_CODES: Tuple[int, ...] = (3, 8, 9, 10)
SCL_INVALID_CODES: Tuple[int, ...] = (0, 1, 3, 8, 9, 10, 11)

# Phase 2 — Processing, Anomaly Detection & Output Paths
DEFAULT_PROCESSING_TILE_PX: int = 256  # 16 tiles per 1024x1024 district -> 80 tiles total
DEFAULT_STRESS_NDVI_THRESHOLD: float = 0.25
DEFAULT_CRITICAL_NDVI_THRESHOLD: float = 0.15
DEFAULT_WATCH_NDVI_THRESHOLD: float = 0.35
DEFAULT_VERIFY_TOL: float = 1e-5

SERIAL_OUTPUT_PATH: Path = RESULTS_DIR / "serial_output.json"
PARALLEL_OUTPUT_PATH: Path = RESULTS_DIR / "parallel_output.json"
FT_OUTPUT_PATH: Path = RESULTS_DIR / "ft_recovered_output.json"
DEFAULT_CHECKPOINT_DIR: Path = CHECKPOINTS_DIR / "default"
FT_CHECKPOINT_DIR: Path = CHECKPOINTS_DIR / "ft_demo"


@dataclass(frozen=True)
class DistrictSpec:
    """Geographic and agronomic profile for a target South Punjab district."""

    name: str
    slug: str
    code: str
    center_lat: float
    center_lon: float
    utm_epsg: int
    tehsils: Tuple[str, ...]
    dominant_crops: Tuple[str, ...]
    soil_zones: Tuple[str, ...]
    veg_vigor_bias: float  # slight regional baseline variation for fallback tiles


# Centers selected inside verified irrigated canal-command agricultural belts
# (avoiding Cholistan desert and dense urban cores while staying in UTM Zone 42N).
DISTRICTS: List[DistrictSpec] = [
    DistrictSpec(
        name="Multan",
        slug="multan",
        code="MLT",
        center_lat=30.08,
        center_lon=71.38,
        utm_epsg=32642,
        tehsils=("Multan Sadar", "Shujabad", "Jalalpur Pirwala"),
        dominant_crops=("Wheat", "Cotton", "Mango Orchard", "Fodder"),
        soil_zones=("Alluvial Silt Loam", "Clay Loam"),
        veg_vigor_bias=0.04,
    ),
    DistrictSpec(
        name="Bahawalpur",
        slug="bahawalpur",
        code="BWP",
        center_lat=29.36,
        center_lon=71.56,
        utm_epsg=32642,
        tehsils=("Bahawalpur Sadar", "Ahmadpur East", "Khairpur Tamewali"),
        dominant_crops=("Cotton", "Wheat", "Sugarcane", "Maize"),
        soil_zones=("Sandy Loam", "Alluvial Loam"),
        veg_vigor_bias=0.00,
    ),
    DistrictSpec(
        name="Rahim Yar Khan",
        slug="rahim_yar_khan",
        code="RYK",
        center_lat=28.45,
        center_lon=70.26,
        utm_epsg=32642,
        tehsils=("Rahim Yar Khan", "Sadiqabad", "Khanpur"),
        dominant_crops=("Sugarcane", "Cotton", "Wheat", "Orchard"),
        soil_zones=("Alluvial Loam", "Silty Clay Loam"),
        veg_vigor_bias=0.03,
    ),
    DistrictSpec(
        name="Dera Ghazi Khan",
        slug="dera_ghazi_khan",
        code="DGK",
        center_lat=30.08,
        center_lon=70.72,
        utm_epsg=32642,
        tehsils=("Dera Ghazi Khan", "Kot Chutta", "Taunsa"),
        dominant_crops=("Wheat", "Cotton", "Rice", "Fodder"),
        soil_zones=("Silty Loam", "Sandy Clay Loam"),
        veg_vigor_bias=-0.02,
    ),
    DistrictSpec(
        name="Muzaffargarh",
        slug="muzaffargarh",
        code="MZG",
        center_lat=30.12,
        center_lon=71.12,
        utm_epsg=32642,
        tehsils=("Muzaffargarh", "Kot Addu", "Alipur"),
        dominant_crops=("Wheat", "Cotton", "Rice", "Sugarcane"),
        soil_zones=("Riverine Alluvial Loam", "Clay Loam"),
        veg_vigor_bias=0.02,
    ),
]

DISTRICT_BY_SLUG: Dict[str, DistrictSpec] = {d.slug: d for d in DISTRICTS}
