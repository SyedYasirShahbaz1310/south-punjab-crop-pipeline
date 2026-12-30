<p align="center">
  <img src="assets/mnsuam_logo.png" alt="Muhammad Nawaz Sharif University of Agriculture, Multan (MNSUAM)" width="115" />
</p>

<h1 align="center">Scalable District-Scale Crop Monitoring Pipeline on a Hybrid Cluster</h1>

<p align="center">
  <strong>Muhammad Nawaz Sharif University of Agriculture, Multan (MNSUAM)</strong><br />
  Parallel &amp; Distributed Computing (Complex Computing Problem - CCP)
</p>

| Field | Detail |
| :--- | :--- |
| **University** | Muhammad Nawaz Sharif University of Agriculture, Multan (MNSUAM) |
| **Course** | Parallel & Distributed Computing (Complex Computing Problem - CCP) |
| **Group** | Group 11 |
| **Team Members** | 1. Syed Yasir Shahbaz<br>2. Syed Ghulam Moiudin<br>3. Muhammad Junaid Khan<br>4. Muhammad Abdullah<br>5. Asadullah<br>6. Muhammad Hasnain |
| **Instructor** | Ms. Mehak Rehman |
| **Target Region** | South Punjab, Pakistan (5 active Sentinel-2 districts; 11-district model projection) |
| **Data Source** | Sentinel-2 L2A (`B04` Red, `B08` NIR, `SCL`) via Element84 Earth Search STAC API |

---

## Project Structure

```text
south-punjab-crop-pipeline/
├── assets/mnsuam_logo.png               # MNSUAM institutional logo
├── data/
│   ├── raw/<district>/                  # Real Sentinel-2 L2A B04, B08, SCL GeoTIFFs + manifest
│   ├── polygons/south_punjab_fields.geojson  # 300 EPSG:4326 agricultural field parcels
│   ├── checkpoints/                     # Atomic per-tile SHA-256 checkpoints & quarantine/
│   └── processed/                       # Reserved for derived rasters
├── src/
│   ├── config.py                        # Shared paths, team metadata, district bounds & constants
│   ├── data_downloader.py               # Phase 1: STAC COG downloader + synthetic fallback
│   ├── pipeline_common.py               # Shared tiling, SCL LUT, Chan-Welford stats, alert schema
│   ├── serial/pipeline_serial.py        # Phase 2: 5-stage single-threaded NumPy reference
│   ├── parallel/
│   │   ├── kernels.py                   # Numba @njit(parallel=True) OpenMP kernels
│   │   ├── checkpoint.py                # Atomic tmp -> fsync -> replace + SHA-256 manager
│   │   └── pipeline_hybrid.py           # Hybrid mpi4py / ProcessPool + Numba OpenMP pipeline
│   ├── service/
│   │   ├── app.py                       # Stateless FastAPI service (/health, /stats, /alerts)
│   │   ├── Dockerfile                   # Slim non-root container image
│   │   ├── nginx.conf                   # Round-robin LB across 3 FastAPI replicas
│   │   └── docker-compose.yml           # 3-replica API + NGINX deployment
│   └── benchmarks/
│       ├── verify.py                    # Serial vs parallel equivalence harness (tol=1e-5)
│       ├── test_fault_tolerance.py      # Mid-run crash, corrupt-file quarantine & resume demo
│       ├── scaling_analysis.py          # Strong/weak scaling, analytical model & 300-DPI plots
│       └── load_test.py                 # Async httpx load test (Docker LB or local 3-replica cluster)
├── docs/
│   ├── Week3_Proposal.md                # Proposal, stakeholders, NCEAC CP-1..CP-9, team charter
│   ├── Week6_Design_Review.md           # Architecture, PCAM, risk register, test plan
│   ├── IEEE_Final_Report.tex            # Full IEEE-format LaTeX manuscript
│   ├── IEEE_Final_Report.docx           # Formatted Word report with MNSUAM logo & embedded plots
│   └── Presentation_Outline.md          # Week 15 slide-by-slide final demo script
├── results/
│   ├── serial_output.json               # Ground-truth serial results
│   ├── parallel_output.json             # Hybrid parallel results
│   ├── ft_recovered_output.json         # Crash-recovered output
│   ├── scaling_analysis.json            # Full benchmark & 11-district projection payload
│   ├── load_test_results.json           # Load test metrics payload
│   ├── plots/                           # 5 publication-quality 300-DPI PNG figures
│   ├── tables/                          # CSV & Markdown summary tables
│   └── logs/                            # Verification, FT, scaling & load-test logs
└── requirements.txt
```

---

## Quickstart Setup (Windows PowerShell)

```powershell
# 1. Create and activate Python 3.11 virtual environment (using uv or stdlib venv)
uv venv .venv --python 3.11
.\.venv\Scripts\Activate.ps1

# 2. Install core dependencies (rasterio, pystac-client, numba, matplotlib, fastapi, httpx, python-docx)
pip install -r requirements.txt
```

> **Note on Multi-Node MPI (`mpi4py`):** On Linux clusters, load OpenMPI/MPICH first (`module load openmpi`) then run `pip install mpi4py`. On Windows, install the Microsoft MPI (MS-MPI) Runtime + SDK before `pip install mpi4py`. Without MPI, `pipeline_hybrid.py` runs an explicit, identical local `ProcessPoolExecutor` dynamic master-worker coordinator alongside Numba OpenMP threads.

---

## End-to-End Run Commands

### Phase 1 — Automated Sentinel-2 Dataset Acquisition
```powershell
# Download real Sentinel-2 L2A windowed tiles (1024x1024 px, 10 m) + 300 GeoJSON polygons
.\.venv\Scripts\python.exe src\data_downloader.py

# Offline smoke test using physically realistic synthetic Sentinel-2 tiles
.\.venv\Scripts\python.exe src\data_downloader.py --fallback-only --force
```

### Phase 2 — Serial Reference, Hybrid Parallel, Verification & Fault Tolerance
```powershell
# 1. Serial single-threaded reference baseline
.\.venv\Scripts\python.exe src\serial\pipeline_serial.py --log-file results\logs\serial_run.log

# 2. Hybrid parallel — Single workstation (ProcessPool dynamic master-worker + Numba OpenMP)
.\.venv\Scripts\python.exe src\parallel\pipeline_hybrid.py --workers 2 --numba-threads 2 --fresh --log-file results\logs\parallel_run.log

# 3. Hybrid parallel — Multi-node / MPI cluster (true mpi4py dynamic master-worker + OpenMP)
mpiexec -n 4 python src/parallel/pipeline_hybrid.py --numba-threads 2 --fresh --log-file results/logs/parallel_mpi.log

# 4. Numerical equivalence verification (tolerance = 1e-5)
.\.venv\Scripts\python.exe src\benchmarks\verify.py --tol 1e-5 --report-out results\logs\verify_report.log

# 5. Fault-tolerance crash injection, corruption quarantine & resume demonstration
.\.venv\Scripts\python.exe src\benchmarks\test_fault_tolerance.py --log-file results\logs\fault_tolerance_demo.log
```

### Phase 3 — Scaling Benchmarks, 11-District Model, Docker/NGINX & Load Testing
```powershell
# 1. Strong/weak scaling benchmarks, analytical model, 11-district projection & 4 300-DPI plots
.\.venv\Scripts\python.exe src\benchmarks\scaling_analysis.py --repeats 5

# 2. Deploy 3 FastAPI replicas + NGINX round-robin LB (requires Docker daemon running)
docker compose -f src/service/docker-compose.yml up --build -d
curl http://localhost:8080/health
curl http://localhost:8080/api/districts/stats
curl "http://localhost:8080/api/alerts?level=critical_stress"

# 3a. Async httpx load test against Docker/NGINX deployment
.\.venv\Scripts\python.exe src\benchmarks\load_test.py --url http://localhost:8080 --requests-per-tier 300

# 3b. Async httpx load test spawning 3 local uvicorn replicas + async round-robin LB (no Docker required)
.\.venv\Scripts\python.exe src\benchmarks\load_test.py --spawn-local-cluster --requests-per-tier 300
```

---

## Verified Key Results Snapshot

| Benchmark / Check | Verified Result |
| :--- | :--- |
| **Dataset Acquisition** | 5/5 **real** Sentinel-2 L2A tiles (`0.00%–0.02%` cloud, `15.26 MB`, harmonized `offset=0.0`), 300/300 aligned field polygons |
| **Numerical Equivalence (`verify.py`)** | **PASSED** (`tol=1e-5`): district error `5.55e-17 – 1.11e-16`, field `mean_ndvi` max error `1.776e-15`, `0` int/alert mismatches (`76/76` flagged) |
| **Fault Tolerance Demo** | **PASSED**: crashed at tile `#32`, cleaned stale `.tmp`, quarantined corrupt `RYK_r0768_c0512.json`, skipped `31`, recomputed `49`, matched serial (`1.776e-15`) |
| **Strong Scaling (`MP+IO`, 21.0M px)** | `1 core: 4.250s` → `2 cores: 2.241s` (**`1.90×`, `94.8%` eff.**) → `4 logical cores: 2.079s` (**`2.04×`, `51.1%` eff.**) |
| **Analytical Model Fit** | $R^2 = 0.8453$, `RMSE = 0.4292 s`, `MAPE = 22.02%` (calibrated against 12 measured runs) |
| **11-District Projection (~996M px)** | `2× c6i.xlarge (8 vCPU)`: **`23.6 s`** GigE / **`23.0 s`** IB (`$0.0057/week`, **`$0.29/year`** illustrative EC2 compute) |
| **3-Replica Load Test (1,900 reqs)** | **`0.00%` error rate**, exact round-robin **`633 / 634 / 633`**, peak **`83.3 RPS`** (`c=5`, `P95 = 67.98 ms`) |

## Academic Deliverables (`docs/`)
- [Week3_Proposal.md](docs/Week3_Proposal.md) — Problem statement, stakeholders, requirements, NCEAC CP-1..CP-9 mapping, team charter
- [Week6_Design_Review.md](docs/Week6_Design_Review.md) — Mermaid & ASCII architecture, PCAM decomposition, risk register, test plan
- [IEEE_Final_Report.tex](docs/IEEE_Final_Report.tex) & [IEEE_Final_Report.docx](docs/IEEE_Final_Report.docx) — Full IEEE report with MNSUAM logo, embedded 300-DPI plots, tables, and references
- [Presentation_Outline.md](docs/Presentation_Outline.md) — Week 15 slide-by-slide deck & live demo script LEADER
