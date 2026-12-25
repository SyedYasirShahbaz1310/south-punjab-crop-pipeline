<p align="center">
  <img src="../assets/mnsuam_logo.png" alt="Muhammad Nawaz Sharif University of Agriculture, Multan (MNSUAM)" width="110" />
</p>

<h2 align="center">Muhammad Nawaz Sharif University of Agriculture, Multan (MNSUAM)</h2>
<h3 align="center">Week 15 Final Demo — Presentation Outline (16 Slides, ~18 min + Q&amp;A)</h3>

| Metadata | Detail |
| :--- | :--- |
| **Project Title** | Scalable District-Scale Crop Monitoring Pipeline on a Hybrid Cluster |
| **Course** | Parallel & Distributed Computing (Complex Computing Problem - CCP) |
| **Group** | Group 11 |
| **Instructor** | Ms. Mehak Rehman |
| **Target Duration** | 15–18 minutes presentation + 5 minutes live demo & Q&A |

### Team Members (Group 11)
1. **Syed Yasir Shahbaz** (Slides 1, 5, 16)
2. **Syed Ghulam Moiudin** (Slides 2, 3, 4, 12)
3. **Muhammad Junaid Khan** (Slides 6, 7, 8)
4. **Muhammad Abdullah** (Slides 9, 10, 11)
5. **Asadullah** (Slides 13, 14, 15)

---

### Slide 1 — Title Slide *(Syed Yasir Shahbaz, 0:45)*
- **Title:** Scalable District-Scale Crop Monitoring Pipeline on a Hybrid Cluster
- **Visual:** `assets/mnsuam_logo.png` centered top header; subtle South Punjab Sentinel-2 NDVI background strip.
- **Content:** MNSUAM, Parallel & Distributed Computing (CCP), Group 11, all 5 team members, Instructor: Ms. Mehak Rehman.

### Slide 2 — Agricultural Context & Problem Statement *(Syed Ghulam Moiudin, 1:00)*
- **Key Points:**
  - South Punjab spans **~99,580 km²** across 11 districts → **~995.8M pixels** at 10 m resolution per weekly Sentinel-2 pass.
  - Crop Reporting Service & extension officers need timely, field-level stress alerts (`NDVI < 0.25`) instead of slow manual surveys.
  - Three technical challenges: scale/I/O cost, dynamic cloud & polygon load imbalance, crash resilience & concurrent API serving.

### Slide 3 — Stakeholders & Requirements *(Syed Ghulam Moiudin, 1:00)*
- **Visual:** 4-quadrant stakeholder matrix (CRS Punjab, Extension Officers, University IT, Researchers).
- **Content:** Highlights key functional/non-functional goals (`<= 1e-5` accuracy, atomic checkpointing, `< 20 MB` local dev data, replicated REST API, CP-1 to CP-9 coverage).

### Slide 4 — Automated Sentinel-2 Acquisition & Radiometry Catch *(Syed Ghulam Moiudin, 1:30)*
- **Visual:** Compact table of all 5 real districts (`Multan`, `Bahawalpur`, `Rahim Yar Khan`, `Dera Ghazi Khan`, `Muzaffargarh`) — `0.00%–0.02%` cloud cover, **15.26 MB total**, **300 aligned EPSG:4326 parcels**.
- **Highlight Callout (Engineering Insight):**
  - Element84 Earth Search v1 reported `offset = -0.1` for Baseline `05.13`, yet stored harmonized DNs (`B04` p5 = `376–474`).
  - Auto-detection corrected `REFLECTANCE_OFFSET = 0.0`, rescuing vegetation median NDVI from saturated `1.000` to realistic **`0.664–0.749`**.
  - Mention TLS-verified HTTP Range COG reader (`~3 MB/district` vs `~134 MB` full scenes) + offline synthetic fallback.

### Slide 5 — System Architecture & Hybrid Decomposition *(Syed Yasir Shahbaz, 1:30)*
- **Visual:** Architecture diagram from `docs/Week6_Design_Review.md` (STAC → Tiling → Dynamic Master-Worker → Numba OpenMP → Atomic Checkpoints → FastAPI × 3 + NGINX LB).
- **Key Points:** Two-level parallelism: inter-node `mpi4py` dynamic master-worker (LPT ordering) + intra-node Numba `@njit(parallel=True)` OpenMP (`omp`). Transparent `ProcessPoolExecutor` fallback on workstations without MS-MPI.

### Slide 6 — Five-Stage Pipeline & Numerical Stability *(Muhammad Junaid Khan, 1:00)*
- **Stages:** (1) Tiling (`256×256`, 80 tiles) → (2) SCL Cloud Masking → (3) NDVI `(NIR - Red)/(NIR + Red + 1e-8)` → (4) Chan–Welford Zonal Stats → (5) Anomaly Alerts (`< 0.25` stressed, `< 0.15` critical).
- **Why Chan–Welford + Per-Row Buffers?** Eliminates catastrophic cancellation, removes Numba `parfor` reduction cycles, and guarantees race-free deterministic floating-point results.

### Slide 7 — Numerical Equivalence Verification *(Muhammad Junaid Khan, 1:00)*
- **Visual:** Screenshot/excerpt of `results/logs/verify_report.log`.
- **Headline Numbers:** `STATUS: PASSED (tol = 1.0e-05)`
  - District `mean_ndvi` max error: **`5.551e-17` – `1.110e-16`**
  - Field `mean_ndvi` max error: **`1.776e-15`** (`rmse = 4.363e-16`)
  - Field `min` / `max` error: **`0.000e+00`**
  - Integer mismatches: **`0`** | Alert mismatches: **`0`** (`76 / 76` flagged fields exact match!)

### Slide 8 — Fault Tolerance & Atomic Checkpointing *(Muhammad Junaid Khan, 1:15)*
- **Visual:** Diagram of `tmp → flush → os.fsync → os.replace` + SHA-256 envelope + `quarantine/`.
- **Demo Result (`test_fault_tolerance.py`):**
  - Crash injected at tile `#32` + partial `.tmp` file + corrupted `RYK_r0768_c0512.json`.
  - Resume cleaned `SIM_CRASH_PARTIAL.json.tmp.99999`, quarantined the corrupt JSON, **skipped 31 intact tiles**, recomputed **49**, reached `80/80 completed`, and matched serial within **`1.776e-15`**.

### Slide 9 — Strong & Weak Scaling Results *(Muhammad Abdullah, 1:30)*
- **Visual:** Side-by-side `results/plots/strong_scaling.png` and `results/plots/weak_scaling.png`.
- **Key Numbers (4-core host, warm cache, 5 repeats):**
  - Strong `MP+IO` (`21.0M px`): `4.25 s → 2.24 s` (**`1.90×`, `94.8%` eff.** at 2 cores) → `2.08 s` (**`2.04×`, `51.1%` eff.** at 4 logical threads).
  - Strong `OMP` (`41.9M px`): `0.85 s → 0.72 s` (`1.18×` — memory-bandwidth bound).
  - Weak `MP+IO`: `107.3%` at 2 cores → `38.1%` at 4 logical threads (HyperThreading + shared disk contention).

### Slide 10 — Analytical Model Validation *(Muhammad Abdullah, 1:00)*
- **Visual:** `results/plots/model_vs_actual.png` (Panel 1: Predicted vs Measured).
- **Equation:** $T = T_{\text{serial}} + T_{\text{compute}}(P, \alpha_{\text{bw}}) + T_{\text{IO}}(P) + T_{\text{comm}}(P)$.
- **Fit Metrics:** **$R^2 = 0.8453$**, `RMSE = 0.429 s`, `MAPE = 22.0%`. Honest note on residual variance across small-N laptop disk timings.

### Slide 11 — Scaling to All 11 South Punjab Districts & Cloud Cost *(Muhammad Abdullah, 1:00)*
- **Visual:** `results/plots/model_vs_actual.png` (Panel 2) + concise cost table (`c6i.xlarge`, `$0.17/hr`).
- **Key Insight:** **~995.8M px (954 tiles of `1024×1024`)**:
  - `1 node (4 vCPU)`: `40.4 s` GigE (`$0.0028/wk`, `$0.15/yr`)
  - `2 nodes (8 vCPU)`: `23.6 s` GigE (`$0.0057/wk`, `$0.29/yr`)
  - `16 nodes (64 vCPU)`: `21.3 s` GigE (`20.8 s` IB) — **I/O + serial `fsync` (6.1 s) dominate past 2–4 nodes!**

### Slide 12 — Real Sentinel-2 NDVI & Extension Alert Map *(Syed Ghulam Moiudin, 1:00)*
- **Visual:** Full-bleed `results/plots/ndvi_sample_map.png` (Multan `S2A_42RYU_20261117_0_L2A` & Rahim Yar Khan `S2B_42RXS_20261223_0_L2A`).
- **Takeaways:** `300` fields analyzed: **105 healthy, 119 watch, 62 stressed, 14 critical (`76` flagged alerts)**; canals, urban edges, and bare-soil parcels align visually with orange/crimson alerts.

### Slide 13 — Replicated Web Service & Deployment *(Asadullah, 1:00)*
- **Visual:** Diagram of `docker-compose.yml` (NGINX LB port `8080` → `api-1`, `api-2`, `api-3` slim non-root containers reading read-only `results/parallel_output.json`).
- **Endpoints:** `GET /health` (`X-Replica-Instance`), `GET /api/districts/stats`, `GET /api/alerts?district=&level=critical_stress`.

### Slide 14 — Load Test Results *(Asadullah, 1:15)*
- **Visual:** `results/plots/load_test_results.png`.
- **Headline Numbers (`1,900` total requests, local 3-replica async RR proxy):**
  - **`0.00%` error rate** across concurrency `1, 5, 10, 25, 50, 100`.
  - Exact round-robin balance: **`633 (33.3%) / 634 (33.4%) / 633 (33.3%)`**.
  - Peak **`83.3 RPS`** at `c=5` (`P95 = 67.98 ms`); plateaus ~43–50 RPS at high concurrency due to single-process Python proxy — motivating NGINX in C for production.

### Slide 15 — Ethics, Sustainability & Societal Impact *(Asadullah, 0:45)*
- Supports timely irrigation/advisory interventions for smallholder farmers while conserving water and diesel fuel.
- Annual cloud compute for all 11 districts is projected under **`$0.30–$2.36/year`** (compute only, excluding object storage/egress) — minimal carbon footprint.
- Guardrails: human-in-the-loop advisory only, transparent `cloud_masked_pct` & `no_valid_data` states, no automated credit/insurance penalties.

### Slide 16 — Live Demo Script, Conclusions & Q&A *(Syed Yasir Shahbaz, 1:00 + Q&A)*
- **Live Demo Commands (~3 min):**
  1. `.\.venv\Scripts\python.exe src\benchmarks\verify.py --tol 1e-5` (show `1.776e-15` PASS!)
  2. `.\.venv\Scripts\python.exe src\benchmarks\test_fault_tolerance.py` (show crash → quarantine → resume!)
  3. Open `results/plots/ndvi_sample_map.png` & query `GET /health` / `GET /api/alerts?level=critical_stress` (via Docker Compose or local cluster).
- **Backup Q&A Topics:** Why `ProcessPoolExecutor` fell back on Windows (`no MS-MPI`), why cold JIT > serial on tiny 5.24M-px smoke tests, why IB vs GigE differs by only `~0.5 s` (compact Chan-Welford summaries!), and how to deploy on Linux OpenMPI (`mpiexec -n 4`).
