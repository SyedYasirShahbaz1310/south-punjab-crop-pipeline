<p align="center">
  <img src="../assets/mnsuam_logo.png" alt="Muhammad Nawaz Sharif University of Agriculture, Multan (MNSUAM)" width="110" />
</p>

<h2 align="center">Muhammad Nawaz Sharif University of Agriculture, Multan (MNSUAM)</h2>
<h3 align="center">Week 3 — Complex Computing Problem (CCP) Project Proposal</h3>

| Metadata | Detail |
| :--- | :--- |
| **Project Title** | Scalable District-Scale Crop Monitoring Pipeline on a Hybrid Cluster |
| **Course** | Parallel & Distributed Computing (Complex Computing Problem - CCP) |
| **University** | Muhammad Nawaz Sharif University of Agriculture, Multan (MNSUAM) |
| **Group** | Group 11 |
| **Instructor** | Ms. Mehak Rehman |
| **Document Stage** | Week 3 Proposal |

### Team Members (Group 11)
1. **Syed Yasir Shahbaz**
2. **Syed Ghulam Moiudin**
3. **Muhammad Junaid Khan**
4. **Muhammad Abdullah**
5. **Asadullah**

---

## 1. Executive Summary & Problem Statement

South Punjab forms the core cotton–wheat–sugarcane–rice belt of Pakistan, spanning approximately **99,580 km²** across 11 traditional districts in the Multan, Bahawalpur, and Dera Ghazi Khan divisions (roughly **995.8 million pixels** at Sentinel-2's 10 m spatial resolution per satellite pass). Timely detection of canopy water stress, salinity pockets, fallow anomalies, and irregular irrigation delivery requires transforming raw multi-band optical imagery (`B04` Red, `B08` NIR, and `SCL` Scene Classification Layer) into field-level Normalized Difference Vegetation Index (NDVI) statistics and actionable anomaly alerts every 5–7 days.

Existing single-node GIS scripts suffer from three coupled engineering bottlenecks:

1. **Compute & I/O Scale:** Naive Python/NumPy loops over billions of pixels coupled with per-polygon rasterization quickly exhaust single-core budgets and laptop memory ceilings.
2. **Dynamic Load Imbalance:** Cloud cover, cloud shadows, desert margins (Cholistan), and uneven agricultural parcel density cause processing times to vary significantly across spatial tiles, stalling static block-partitioned parallel workers.
3. **Reliability & Concurrent Serving:** Mid-run node crashes or corrupted disk writes can lose hours of batch progress without atomic checkpointing, while single-process dashboards stall when dozens of district extension officers query weekly alerts concurrently.

**Proposed Solution:** We design, implement, verify, and benchmark a **hybrid parallel crop monitoring pipeline** combining **inter-node dynamic master-worker MPI (`mpi4py`)** scheduling with **intra-node OpenMP-backed Numba (`@njit(parallel=True)`)** pixel kernels, atomic SHA-256-verified per-tile checkpointing, an analytical runtime/cost model extrapolated to all 11 South Punjab districts, and a stateless **3-replica FastAPI web service behind an NGINX round-robin load balancer**.

---

## 2. Stakeholder Analysis

| Stakeholder | Primary Goals | Key Pain Points | Deliverable / Interface | Success Metric |
| :--- | :--- | :--- | :--- | :--- |
| **Crop Reporting Service (CRS), Punjab** | Accurate weekly district-level crop vigor summaries and acreage-contextualized stress trends across South Punjab. | Delayed manual survey compilation; inconsistent cloud masking across scenes. | `GET /api/districts/stats`, JSON/CSV zonal reports, 300-DPI NDVI maps. | Exact, reproducible district aggregates; `cloud_masked_pct` transparency; `< 1e-5` numerical equivalence vs serial reference. |
| **District Agricultural Extension Officers** | Fast, field-level early warning alerts to prioritize 48-hour field inspections in stressed canal commands. | Large raw raster downloads unusable in field offices; slow dashboards during peak morning briefings. | `GET /api/alerts?district=...&level=critical_stress`, actionable recommendations. | Zero-error (`0.00%`) API availability under concurrent load; alerts sorted by lowest `mean_ndvi` (`< 0.25` stressed, `< 0.15` critical). |
| **University IT / HPC Lab Administrators** | Safe resource utilization, reproducible deployments, clean shutdowns, and graceful recovery from node/network interruptions. | Heavy monolithic installs; failed jobs requiring full restarts; fragile local TLS/proxy behavior. | Lean `.venv` + `requirements.txt`, Docker Compose (`Dockerfile` + `nginx.conf`), checkpoint/resume CLI. | Bounded local disk footprint (`< 20 MB` raw dataset), non-root containers, zero corrupt final outputs on crash. |
| **Remote Sensing & Agronomy Researchers** | Methodological transparency, radiometric correctness, open reproducible data pipelines, and realistic scaling models. | Unharmonized Sentinel-2 baseline offsets saturating NDVI; unverified speedup claims; black-box APIs. | Open STAC downloader (`src/data_downloader.py`), `download_manifest.json`, analytical model & IEEE report. | Automated Earth Search harmonization check (`offset=0.0`), $R^2$ / RMSE / MAPE model reporting, verified references. |

---

## 3. Functional & Non-Functional Requirements

### 3.1 Functional Requirements
- **FR-1 (Automated Dataset Acquisition):** Retrieve real Sentinel-2 L2A bands (`B04`, `B08`, `SCL`) for 5 representative South Punjab districts (Multan, Bahawalpur, Rahim Yar Khan, Dera Ghazi Khan, Muzaffargarh) from the free Element84 Earth Search STAC API with zero API key, plus automatic synthetic fallback generation if network/size/quality checks fail.
- **FR-2 (Vector Field Parcels):** Provide 300 realistic EPSG:4326 agricultural field polygons (60/district) aligned strictly inside each downloaded raster tile, enriched with tehsil, crop type, irrigation type, soil zone, and UTM area (ha).
- **FR-3 (5-Stage Serial Reference):** Execute (1) Tiling, (2) SCL Cloud/Shadow Masking, (3) NDVI Computation `(NIR - Red) / (NIR + Red + 1e-8)`, (4) Per-Field & Per-District Zonal Statistics (`mean`, `min`, `max`, `std`), and (5) Anomaly Alert Flagging (`mean_ndvi < 0.25`) sequentially into `results/serial_output.json`.
- **FR-4 (Hybrid Parallel Execution):** Execute identical stages using dynamic master-worker `mpi4py` inter-node scheduling (with explicit local `ProcessPoolExecutor` fallback when MPI is absent) and Numba `@njit(parallel=True)` OpenMP intra-node kernels, saving `results/parallel_output.json`.
- **FR-5 (Numerical Verification Harness):** Automatically verify pixel counts, float NDVI statistics, and anomaly alert sets between serial and parallel outputs within `1e-5` tolerance.
- **FR-6 (Fault-Tolerant Checkpointing):** Persist each completed tile atomically (`tmp` → `fsync` → `os.replace`) with SHA-256 integrity checks and run-config fingerprinting, cleaning stale `.tmp` files and quarantining corrupt `.json` files on `--resume`.
- **FR-7 (Performance Modelling & Plots):** Fit an analytical runtime model (`compute + I/O + comm + serial`), execute strong and weak scaling benchmarks (`1, 2, 4` cores), project all 11 districts (cost + runtime), and save 300-DPI figures.
- **FR-8 (Replicated Web Service & Load Testing):** Expose `/health`, `/api/districts/stats`, and `/api/alerts` via 3 stateless FastAPI replicas behind NGINX round-robin load balancing (`Dockerfile`, `nginx.conf`, `docker-compose.yml`), stress-tested via async `httpx`.

### 3.2 Non-Functional Requirements
- **NFR-1 (Numerical Accuracy):** Absolute error $\le 1.0 \times 10^{-5}$ across all floating-point zonal metrics; zero mismatches on integer counts and alert flags.
- **NFR-2 (Portability & Graceful Degradation):** Runs end-to-end on both multi-node Linux/Windows MPI clusters (`mpiexec -n P`) and a 4-core student laptop without MS-MPI or Docker daemon running.
- **NFR-3 (Storage Efficiency):** Windowed COG reads keep the 5-district raw dataset under 25 MB on constrained student drives (~4 GB free).
- **NFR-4 (Radiometric Fidelity):** Handle Sentinel-2 Collection 1 / PB ≥ 04.00 radiometric offsets accurately without silently saturating NDVI to 1.0.
- **NFR-5 (Fault Resilience):** Simulated mid-run crashes never corrupt final output JSON and never lose already-committed valid tile checkpoints.
- **NFR-6 (Service Availability & Balance):** `0%` HTTP error rate under moderate-to-high concurrency with balanced round-robin dispatch (~33.3% per replica).
- **NFR-7 (Reproducibility):** Deterministic RNG seeds for polygons/fallbacks, pinned/documented `requirements.txt`, and complete execution logs saved in `results/logs/`.

---

## 4. NCEAC Complex Computing Problem (CP-1 to CP-9) Mapping

| Attribute | NCEAC CCP Definition | How This Project Addresses It |
| :--- | :--- | :--- |
| **CP-1** | *Depth of Knowledge Required* | Synthesizes remote sensing radiometry (Sentinel-2 L2A bands, SCL masking, offset harmonization), parallel computing (MPI + OpenMP/Numba, LPT scheduling, Amdahl/Gustafson laws), numerically stable streaming statistics (Chan–Welford merge), and distributed systems (atomic checkpointing, stateless replication, reverse-proxy LB). |
| **CP-2** | *Range of Conflicting Requirements* | Balances competing goals: high numerical fidelity (`float64`, `< 1e-5`) vs. throughput; strong fault durability (`os.fsync()` per tile) vs. coordinator I/O latency; windowed local storage limits (< 20 MB) vs. regional 11-district realism (~996M px); full TLS verification vs. Windows GDAL Schannel constraints. |
| **CP-3** | *Depth of Analysis Required* | Requires empirical benchmarking across both memory-bound OpenMP threads and I/O-bound multi-process pools, isolating cold LLVM compile overhead vs. warm steady-state runtime, diagnosing Python proxy contention vs. C-based NGINX, and calibrating an analytical cost/time model ($R^2$, RMSE, MAPE). |
| **CP-4** | *Familiarity of Issues* | Encountered non-obvious real-world issues absent from toy assignments: Element84 Earth Search harmonized DN vs. stale STAC `offset=-0.1` metadata, Windows Schannel `CERT_TRUST_IS_PARTIAL_CHAIN`, Numba `parfor` reduction cycle bug, and `__mp_main__` cache pickling across spawned workers. |
| **CP-5** | *Extent of Applicable Codes & Standards* | Conforms to OGC GeoJSON (CRS84), GeoTIFF/COG RFC specs, ESA Sentinel-2 L2A SCL classification codes, IEEE-754 double-precision stability standards, MPI 3.x message-passing semantics, OpenMP threading abstractions, REST/OpenAPI HTTP conventions, and IEEE citation/reporting style. |
| **CP-6** | *Extent of Stakeholder Involvement* | Serves four distinct stakeholder groups with divergent interfaces (CRS Punjab aggregate stats, extension officers' urgent field alerts, IT admins' containerized non-root service, and researchers' reproducible manifests/models). |
| **CP-7** | *Interdependence of Components* | Tight multi-layer system: radiometry tags flow from STAC downloader → tiling → Numba kernels → Chan-Welford tile accumulators → SHA-256 checkpoints → verification harness → analytical model → FastAPI replicas → NGINX LB → async load test. |
| **CP-8** | *Consequences & Ethical/Societal Impact* | False negatives miss drought/pest stress and threaten smallholder livelihoods; false positives waste limited extension fuel and inspections. Requires transparent uncertainty (`cloud_masked_pct`, `no_valid_data` state) and clear disclaimers against automated subsidy/insurance penalties. |
| **CP-9** | *Judgment & Unbounded Design Choices* | Demands defensible engineering trade-offs without a single textbook answer: tile size (`256×256` vs. `1024×1024`), LPT heuristic ordering, hybrid thread-vs-process ratio (`2×2` vs. `1×4` vs. `4×1`), checkpoint granularity, and network/instance selection (`1×` vs. `2×` vs. `16× c6i.xlarge`). |

---

## 5. Data & Resource Plan

| Resource Category | Specification | Justification / Budget |
| :--- | :--- | :--- |
| **Satellite Imagery** | Sentinel-2 L2A (`B04` 10 m, `B08` 10 m, `SCL` 20 m→10 m) via Element84 Earth Search STAC API (`https://earth-search.aws.element84.com/v1`) | Free, public, no API key required; COG HTTP Range reads pull only `1024×1024 px` (~3.05 MB/district, **15.26 MB total** for 5 districts). |
| **Vector Data** | `data/polygons/south_punjab_fields.geojson` (300 EPSG:4326 agricultural parcels, 60/district) | Strictly inside real GeoTIFF bounds; enriched with South Punjab tehsils, crops, irrigation types, and UTM areas. |
| **Fallback Data** | Built-in synthetic Sentinel-2 generator (`--fallback-only`) | Guarantees offline/size-capped end-to-end execution with simulated clouds, shadows, canals, and stressed fields. |
| **Local Compute** | Windows 10 workstation, 4 logical CPUs, 7.88 GB RAM, ~4 GB free disk | Sufficient for serial reference, 2×2 hybrid verification, OpenMP/MP scaling (`1, 2, 4` cores), and 3-replica local load testing. |
| **Software Stack** | Python 3.11 (`.venv`), `rasterio`, `pystac-client`, `pyproj`, `shapely`, `numpy`, `numba` (OpenMP), optional `mpi4py`, `matplotlib`, `fastapi`, `uvicorn`, `httpx`, `python-docx`, Docker + NGINX | Lean footprint (~300 MB total packages installed via `uv`). |
| **Target Cluster (Projected)** | AWS EC2 `c6i.xlarge` (4 vCPU, 8 GiB, illustrative `$0.17/hr`) or university Linux OpenMPI lab | Used in analytical scaling & annual 52-week cost projection for all 11 South Punjab districts (~996M px). |

---

## 6. Team Charter & Milestone Plan

### 6.1 Roles & Responsibilities (Group 11)

| # | Team Member | Primary Role | Core Deliverables |
| :---: | :--- | :--- | :--- |
| 1 | **Syed Yasir Shahbaz** | Project Lead & Parallel Architecture | Hybrid MPI + Numba design (`pipeline_hybrid.py`, `kernels.py`), integration, final report synthesis. |
| 2 | **Syed Ghulam Moiudin** | Geospatial Data & Serial Reference | STAC COG downloader (`data_downloader.py`), GeoJSON parcels, serial pipeline (`pipeline_serial.py`), NDVI maps. |
| 3 | **Muhammad Junaid Khan** | Fault Tolerance & Verification | Atomic checkpoint manager (`checkpoint.py`), crash-recovery test (`test_fault_tolerance.py`), verifier (`verify.py`). |
| 4 | **Muhammad Abdullah** | Performance Modelling & Benchmarks | Strong/weak scaling (`scaling_analysis.py`), analytical model, 11-district cost projection, 300-DPI plots. |
| 5 | **Asadullah** | Web Service, DevOps & Documentation | FastAPI app (`app.py`), `Dockerfile`, `nginx.conf`, `docker-compose.yml`, load testing (`load_test.py`), slides/docs. |

### 6.2 Working Norms & Schedule
- **Weekly Sync:** Two 45-minute coordination checkpoints per week plus asynchronous review on Git pull requests.
- **Definition of Done:** Code passes `py_compile`, generates reproducible outputs under `results/`, matches the serial baseline within `1e-5`, and documents assumptions honestly.
- **Conflict Resolution & Integrity:** Decisions rely on benchmark evidence reviewed by the group; persistent blockers are escalated to **Ms. Mehak Rehman**. Every team member understands and signs off on shared code and results.

| Week | Milestone | Key Output |
| :--- | :--- | :--- |
| 1–3 | Problem Framing & Proposal | `docs/Week3_Proposal.md`, repo scaffolding, STAC dataset downloader |
| 4–6 | Architecture & Design Review | `docs/Week6_Design_Review.md`, serial reference, PCAM decomposition |
| 7–10 | Hybrid Parallelism & Fault Tolerance | `pipeline_hybrid.py`, `kernels.py`, `checkpoint.py`, `verify.py`, crash test |
| 11–13 | Scaling Model, Service & Load Tests | `scaling_analysis.py`, FastAPI × 3 + NGINX, `load_test.py`, 300-DPI plots |
| 14–15 | IEEE Report & Final Demo | `IEEE_Final_Report.tex/.docx`, `Presentation_Outline.md`, live demo |
