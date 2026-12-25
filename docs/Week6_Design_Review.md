<p align="center">
  <img src="../assets/mnsuam_logo.png" alt="Muhammad Nawaz Sharif University of Agriculture, Multan (MNSUAM)" width="110" />
</p>

<h2 align="center">Muhammad Nawaz Sharif University of Agriculture, Multan (MNSUAM)</h2>
<h3 align="center">Week 6 — System Architecture & Design Review</h3>

| Metadata | Detail |
| :--- | :--- |
| **Project Title** | Scalable District-Scale Crop Monitoring Pipeline on a Hybrid Cluster |
| **Course** | Parallel & Distributed Computing (Complex Computing Problem - CCP) |
| **University** | Muhammad Nawaz Sharif University of Agriculture, Multan (MNSUAM) |
| **Group** | Group 11 |
| **Instructor** | Ms. Mehak Rehman |
| **Document Stage** | Week 6 Design Review |

### Team Members (Group 11)
1. **Syed Yasir Shahbaz**
2. **Syed Ghulam Moiudin**
3. **Muhammad Junaid Khan**
4. **Muhammad Abdullah**
5. **Asadullah**

---

## 1. Architecture Overview

The pipeline follows a **decoupled batch-compute + stateless-serving architecture**: a fault-tolerant hybrid parallel batch engine turns multi-band Sentinel-2 L2A GeoTIFFs and agricultural field polygons into validated JSON zonal statistics and stress alerts, while three replicated FastAPI containers serve those precomputed results behind an NGINX round-robin load balancer.

### 1.1 End-to-End Architecture Diagram (Mermaid)

```mermaid
flowchart TD
    STAC["Element84 Earth Search STAC API<br/>(Sentinel-2 L2A COGs: B04, B08, SCL)"] --> DL["src/data_downloader.py<br/>Windowed Range Reader + Synthetic Fallback"]
    DL --> RAW["data/raw/&lt;district&gt;/<br/>B04, B08, SCL GeoTIFFs + Manifest"]
    DL --> POLY["data/polygons/<br/>south_punjab_fields.geojson (300 parcels)"]

    RAW --> PLAN["Stage 1: Tiling &amp; LPT Planner<br/>(256x256 px -&gt; 80 tasks, field-overlap sorted)"]
    POLY --> PLAN

    PLAN --> COORD["Rank 0 Coordinator<br/>(Dynamic Master-Worker: mpi4py / ProcessPool)"]
    CKPT["data/checkpoints/&lt;run_id&gt;/<br/>Atomic tmp-&gt;fsync-&gt;replace + SHA-256"] <--> COORD

    COORD --> W1["Worker 1 (Rank 1 / PID)<br/>Numba @njit(parallel=True) OpenMP"]
    COORD --> W2["Worker 2 (Rank 2 / PID)<br/>Numba @njit(parallel=True) OpenMP"]
    COORD --> WN["Worker P-1 (Rank P-1)<br/>Numba @njit(parallel=True) OpenMP"]

    W1 -->|"Chan-Welford tile stats"| COORD
    W2 -->|"Chan-Welford tile stats"| COORD
    WN -->|"Chan-Welford tile stats"| COORD

    COORD --> MERGE["Stage 5: Global Reduction &amp; Anomaly Alerts<br/>(NDVI &lt; 0.25 stressed, &lt; 0.15 critical)"]
    MERGE --> OUT["results/parallel_output.json"]
    OUT --> VERIFY["src/benchmarks/verify.py<br/>(&lt;= 1e-5 vs serial_output.json)"]

    OUT --> API1["FastAPI Replica 1<br/>(api-replica-1:8000)"]
    OUT --> API2["FastAPI Replica 2<br/>(api-replica-2:8000)"]
    OUT --> API3["FastAPI Replica 3<br/>(api-replica-3:8000)"]

    LB["NGINX Round-Robin LB<br/>(Port 8080 -&gt; 80)"] --> API1
    LB --> API2
    LB --> API3
    EXT["Extension Officers / CRS Punjab /<br/>Load Tester (httpx)"] --> LB
```

### 1.2 Dynamic Master-Worker Interaction (ASCII)

```text
  [Rank 0 Coordinator]                           [Worker Ranks 1..P-1]
   1. Build tile plan (LPT order)                (Each runs Numba OpenMP threads)
   2. Scan/recover checkpoints (SHA-256)
   3. Dispatch initial tile  --- TAG_TASK --->   4. Read B04/B08/SCL window
                                                 5. Rasterize overlapping fields
                                                 6. OpenMP cloud mask + NDVI
                                                 7. OpenMP per-field zonal stats
   8. Receive tile stats     <-- TAG_RESULT --   (returns Chan-Welford tuple)
   9. Atomic save: tmp -> fsync -> os.replace
  10. Update run_state.json
  11. Send next pending tile --- TAG_TASK --->   (or TAG_STOP when queue empty)
  12. Merge all tiles & emit alerts JSON
```

---

## 2. Parallel Decomposition Strategy (Foster's PCAM)

| PCAM Phase | Design Choice | Engineering Rationale |
| :--- | :--- | :--- |
| **Partitioning** | **Spatial 2D domain decomposition** into `256×256 px` processing tiles (80 tiles for 5× `1024×1024` districts; `1024×1024` tiles for 11-district projection). Inside each worker, **fine-grained row/field decomposition** via Numba `prange`. | Exposes massive pixel-level and tile-level concurrency across irregular district shapes and variable cloud/polygon density. |
| **Communication** | **Master-worker point-to-point** (`TAG_TASK`, `TAG_RESULT`, `TAG_STOP`) using compact Chan-Welford summary tuples `(~24–28 KB/tile)` rather than transferring full float64 rasters. Intra-node threads share tile arrays in RAM with zero MPI copies. | Minimizes network serialization overhead: 954 tiles × 28 KB × 2 = ~53 MB total cluster traffic for an entire 11-district pass (~0.52 s on GigE, ~8 ms on InfiniBand). |
| **Agglomeration** | Coarse enough tiles (`256×256` local / `1024×1024` cluster) to amortize GeoTIFF header/seek overhead and atomic `os.fsync()` commits; **Longest Processing Time (LPT)** ordering schedules polygon-dense tiles first. | Prevents straggler tails where heavy farm-parcel tiles start late while cloud-covered/empty tiles finish early. |
| **Mapping** | **Two-level hybrid mapping:** (1) `mpi4py` ranks (or `ProcessPoolExecutor` workers on single-host workstations without MS-MPI) mapped across sockets/nodes; (2) OpenMP threads (`NUMBA_NUM_THREADS`) pinned within each worker. | Matches modern multi-core cluster nodes without MPI oversubscription, and prevents Python GIL contention. |

### 2.1 Key Kernel & Numerical Stability Choices
- **Shared Library Module (`src/parallel/kernels.py`):** Placing `@njit(parallel=True, cache=True)` kernels in a dedicated module avoids Windows Numba `__mp_main__` cache-unpickling failures when kernels are imported by `scaling_analysis.py` or spawned workers.
- **Race-Free Reductions:** `cloud_mask_and_ndvi_numba` and `district_stats_numba` write thread-local counts/sums/min/max/M2 into 1D per-row buffers (length `H`), avoiding Numba `parfor` scalar reduction cycles and ensuring deterministic IEEE-754 summation.
- **Field Bounding-Box Scoping:** `fields_zonal_stats_numba` executes `prange(n_fields)` where each thread scans strictly its own tight pixel bounding box `(r0..r1, c0..c1)` — $O(\sum \text{bbox area})$ with zero locks or atomics.
- **Chan–Welford Parallel Merge:** Associative merging of `(count, mean, M2, min, max)` avoids catastrophic cancellation in `E[X²] - E[X]²` and reproduces serial statistics within **`1.776e-15`** (far tighter than `1e-5`).

---

## 3. Radiometric Handling & Fault Tolerance Design

### 3.1 Sentinel-2 Harmonization Guard
Element84 Earth Search v1 COGs for ESA Processing Baseline `05.13` report `offset = -0.1` in STAC `raster:bands` metadata even though pixel DNs are already harmonized (`B04` 5th percentile is `376–474 DN`, well below `1000`). Applying `-0.1` would clip vegetation Red reflectance to `0.0` and saturate NDVI to `1.0`. The downloader auto-detects harmonized DNs, applies `REFLECTANCE_OFFSET = 0.0`, records `STAC_REPORTED_OFFSET = -0.1`, and stores `HARMONIZED_OFFSET_DETECTED = true` in GeoTIFF tags and `download_manifest.json`.

### 3.2 Atomic Per-Tile Checkpointing (`src/parallel/checkpoint.py`)
1. **Envelope:** Each completed tile JSON wraps `schema_version`, `run_fingerprint` (SHA-256 of tile size, threshold, mask codes, district metadata), `sha256` payload digest, and `payload`.
2. **Durability Protocol:** Write to `<tile_id>.json.tmp.<pid>` → `flush()` → `os.fsync()` → atomic `os.replace()` into `tiles/<tile_id>.json`.
3. **Recovery Scan (`--resume`):** Removes leftover `*.tmp*` partial writes, checks JSON syntax / schema / fingerprint / SHA-256 / filename match on every committed tile, quarantines corrupted files under `quarantine/`, logs all recovery events, and dispatches only missing/quarantined tiles.

---

## 4. Analytical Performance Model

$$T_{\text{model}}(P, N_{\text{px}}) = T_{\text{serial}}(N_{\text{tiles}}) + \frac{T_{\text{compute,1}}(N_{\text{px}}) \cdot \left(1 + \alpha_{\text{bw}}(P-1)\right)}{P} + T_{\text{IO}}(P, N_{\text{px}}) + T_{\text{comm}}(P, N_{\text{tiles}})$$

- **Amdahl Serial Ceiling:** $s = (T_{\text{tiling}} + T_{\text{merge+alerts}}) / T_1 \approx 0.0364$ (measured from Phase 2 serial output).
- **MPI Communication Term:** $T_{\text{comm}} = 2 N_{\text{tiles}} \left(\alpha + \frac{M_{\text{payload}}}{B}\right) + 10 \alpha \log_2 P$ (GigE: $\alpha = 50\ \mu\text{s}, B = 125\ \text{MB/s}$; InfiniBand HDR: $\alpha = 2\ \mu\text{s}, B = 12.5\ \text{GB/s}$).
- **Checkpoint Durability Cost:** Serial coordinator `fsync` time (`~6.39 ms/tile`, `~6.10 s` for 954 tiles across all 11 South Punjab districts).

---

## 5. Risk Register

| ID | Risk Description | Likelihood | Impact | Mitigation | Contingency | Owner |
| :---: | :--- | :---: | :---: | :--- | :--- | :--- |
| **R-1** | STAC API downtime, slow S3 throughput, or TLS proxy issues (Windows Schannel partial chain). | High | High | Windowed COG range reads (~3 MB/district) via `requests` (`verify=True`) + transient `502/503/504` retries. | Automatic synthetic Sentinel-2 fallback generator (`--fallback-only`) with clouds/canals/stress zones. | S.G. Moiudin |
| **R-2** | Silent NDVI distortion from Sentinel-2 PB ≥ 04.00 radiometric offset metadata mismatch. | High | High | Auto-detect harmonized DNs (`p5(B04) < 900`), log dual offset tags in GeoTIFF & manifest. | Sanity check median vegetation NDVI (`0.60–0.80`) on every acquisition run. | S.G. Moiudin |
| **R-3** | Worker crash or partial disk write corrupts checkpoint or final output. | Medium | High | `tmp → fsync → os.replace` atomic writes, SHA-256 checksums, `run_fingerprint` guard, atomic final output. | Quarantine corrupt JSON, clean `.tmp`, recompute only affected tiles via `--resume`. | M.J. Khan |
| **R-4** | No MS-MPI installed on student Windows laptops blocks `mpi4py` demos. | High | Medium | Dual-backend coordinator: true `mpi4py` when `world_size >= 2`; identical local `ProcessPoolExecutor` fallback otherwise. | Explicitly log backend name in JSON/reports; run `mpiexec -n 4` on Linux/MS-MPI lab node. | S.Y. Shahbaz |
| **R-5** | Numba cold-start LLVM compile or Windows `__mp_main__` cache collision skews timings / crashes imports. | Medium | Medium | Isolate `@njit` kernels in `src/parallel/kernels.py`; separate cold compile from warm repeated benchmarks (`repeats=5`). | Report median ± std across warm runs; document cold-start overhead transparently. | M. Abdullah |
| **R-6** | Memory-bandwidth / HyperThreading saturation limits 4-core laptop speedup. | High | Low | Measure both in-memory OpenMP and multi-process + disk I/O scaling; include $\alpha_{\text{bw}}$ term in model. | Extrapolate honestly to multi-node `c6i.xlarge` cluster; highlight I/O & `fsync` bottleneck. | M. Abdullah |
| **R-7** | Local disk exhaustion (< 4.5 GB free) from full Sentinel-2 scenes or heavy Docker layers. | Medium | High | Windowed `1024×1024` reads (15.26 MB total); slim `python:3.11-slim` API image without GDAL/Numba. | `.gitignore` raw/processed outputs; avoid downloading unused ML dependencies. | Asadullah |
| **R-8** | Python reverse-proxy bottleneck distorts API load-test results when Docker daemon is stopped. | Medium | Medium | Ship production C-based `nginx.conf` + `docker-compose.yml`; use `trust_env=False` for loopback `httpx` tests. | Report local proxy saturation honestly and validate Compose syntax with `docker compose config -q`. | Asadullah |

---

## 6. Test & Verification Plan

| Test ID | Scope | Method / Command | Acceptance Criteria | Result |
| :---: | :--- | :--- | :--- | :---: |
| **T-1** | Data Acquisition & Alignment | `python src/data_downloader.py` | 5/5 districts readable, CRS/shape aligned (`1024×1024`, `EPSG:32642`), 300/300 polygons strictly inside tiles. | **PASS** (5/5 real, 15.26 MB) |
| **T-2** | Fallback Generator Smoke Test | `generate_synthetic_district_tile()` in temp dir | Valid uint16/uint8 GeoTIFFs with clouds, shadows, water, and realistic vegetation NDVI. | **PASS** (`NDVI=0.4863`) |
| **T-3** | Serial Reference Baseline | `python src/serial/pipeline_serial.py` | All 5 stages complete single-threaded; outputs `results/serial_output.json`. | **PASS** (`4.635 s`, 300 fields) |
| **T-4** | Hybrid Parallel Execution | `python src/parallel/pipeline_hybrid.py --workers 2 --numba-threads 2 --fresh` | Numba `omp` active, dynamic LPT balance logged, outputs `results/parallel_output.json`. | **PASS** (39/41 tiles, `14.129 s`) |
| **T-5** | Numerical Equivalence | `python src/benchmarks/verify.py --tol 1e-5` | Max abs error `<= 1e-5`, zero integer mismatches, exact alert set match. | **PASS** (`1.776e-15`, 76/76 alerts) |
| **T-6** | Fault Tolerance & Corruption | `python src/benchmarks/test_fault_tolerance.py` | Crash exits non-zero, no premature output, resume cleans `.tmp`, quarantines corrupt JSON, skips intact tiles, matches serial `<= 1e-5`. | **PASS** (31 skipped, 49 computed, `1.776e-15`) |
| **T-7** | Scaling & Analytical Model | `python src/benchmarks/scaling_analysis.py --repeats 5` | Produces CSV tables, JSON, 11-district projection, and 4 legible 300-DPI PNG plots. | **PASS** ($R^2 = 0.8453$, 4 plots verified) |
| **T-8** | Compose & Load Testing | `docker compose config -q` + `load_test.py --spawn-local-cluster` | Valid Compose YAML; 0% errors across 1,900 mixed requests; balanced ~33.3% per replica. | **PASS** (`0.00%` err, `633/634/633`) |
