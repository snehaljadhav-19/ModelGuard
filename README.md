# ModelGuard — AI-Powered Model Monitoring & Reliability Platform

ModelGuard is a full-stack, **local-first MLOps platform** for **classification and regression** model versioning, live prediction monitoring, statistical drift detection, reliability & fairness auditing, explainable AI (SHAP), evidence-based diagnosis, controlled retraining with Champion-vs-Challenger gates, and reproducible governance reporting.

> **Release v1.1.2 — final frozen, GitHub-ready local-first portfolio release.** Eight connected modules, publication-grade print-to-PDF HTML reports, clean root docs (`docs/history/`), version-aware workflow, source-specific drift history, tightened evidence freshness, recovery independence, fairness/authentication safeguards, redacted non-local system status metadata, actionable benchmark-download errors, MIT license, and MLflow usage telemetry disabled by default. Docker is optional. See [FINAL_RELEASE_VERIFICATION.md](FINAL_RELEASE_VERIFICATION.md) for verified results and deployment limitations.

---

## Screenshots

Genuine screenshots captured from the live running **ModelGuard v1.1.1** interface (`1280×800`, `0` console/HTTP errors; UI layout is identical in `v1.1.2`, which updates HTML/PDF report print formatting and repository organization). California Housing screenshots reflect a local isolated database seeded from cached public benchmark parquet files because its external Figshare host returned HTTP `403` during live download checks.

| Overview Dashboard | Drift Detection |
| --- | --- |
| ![ModelGuard Overview Dashboard](docs/screenshots/overview-dashboard.png) | ![ModelGuard Drift Detection](docs/screenshots/drift-detection.png) |

| Model Recovery & Retraining | Reports & Deployment History |
| --- | --- |
| ![ModelGuard Model Recovery](docs/screenshots/model-recovery.png) | ![ModelGuard Reports & History](docs/screenshots/reports-history.png) |

---

## Quick Start (Local Development & VS Code)

ModelGuard runs directly on your machine with **Python 3.12** and **Node.js LTS** — no Docker required.

### Prerequisites
- **Python 3.12** (macOS: `/Library/Frameworks/Python.framework/Versions/3.12/bin/python3`)
- **Node.js LTS** (`npm`)

### 1. Setup (One-Time)

```bash
# Optional environment settings (GEMINI_API_KEY and MODELGUARD_ADMIN_TOKEN are optional on localhost)
cp .env.example .env

# Backend virtual environment & locked dependencies
python3.12 -m venv backend/.venv
backend/.venv/bin/pip install -r backend/requirements.lock

# Initialize SQLite database (Alembic 0001 -> 0008)
mkdir -p backend/data
cd backend && .venv/bin/alembic upgrade head && cd ..

# Frontend dependencies
cd frontend && npm ci && cd ..
```

### 2. Run in VS Code (Recommended)

Open the project folder in **VS Code**, then press `Cmd + Shift + P` → **Tasks: Run Task** → **`ModelGuard: Start Full Stack (Backend + Frontend)`**.

Or press **F5** to launch the backend debugger (`ModelGuard Backend (FastAPI)`), and run `npm --prefix frontend run dev` in a terminal.

### 3. Run from Terminal

```bash
# Terminal 1 — FastAPI Backend (http://127.0.0.1:8000)
backend/.venv/bin/uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000 --reload

# Terminal 2 — React / Vite Frontend (http://127.0.0.1:5173)
npm --prefix frontend run dev
```

Open **`http://127.0.0.1:5173`**, go to **02 Model Registry**, and click **Seed 3 Benchmarks** to download the verified public datasets and register baseline champion models. A new extraction contains no runtime databases. If a public data host is temporarily unreachable, retry later or use **Upload CSV** with your own labeled data; no fabricated benchmark is substituted. Then use the Overview guided workflow to collect prediction and label evidence before running drift, reliability, SHAP, diagnosis, controlled recovery and reports.

---

## Verify the Release Before Publishing

Run from the project folder after dependency installation:

```bash
(cd backend && .venv/bin/python -m pytest -q)
(cd backend && .venv/bin/ruff check app alembic tests)
(cd frontend && npm test && npm run build)
```

The archive contains **55 backend test cases** and **2 frontend workflow tests**. On `v1.1.2`, all **55/55 backend tests** passed together in a single unified run, alongside `2/2` frontend tests, `ruff check` (`0` errors), and the TypeScript/Vite production build. See [FINAL_RELEASE_VERIFICATION.md](FINAL_RELEASE_VERIFICATION.md) for exact durations, PDF report inspection results, and warning counts. A manually triggered or pull-request GitHub Actions verification workflow (`.github/workflows/verify.yml`) is included; it publishes nothing. After seeding, use the guided path in Overview: generate benchmark replay with attached labels, run drift, reliability and SHAP, then diagnosis and reports. Use synthetic drift separately. Old pending candidates require a newly validated independent evaluation before approval. Fresh holdout recovery intentionally leaves locked-test metrics unavailable rather than inspecting the locked set. Keep the original ZIP and your local database/MLflow artifacts backed up.

## Eight Connected Modules

1. **Overview Dashboard (`/`)** — Categorical fleet health (`4/4` evidence coverage), active champions, investigation/drift counts, pending/rejected recovery queue, and recent activity timeline.
2. **Model Registry (`/registry`)** — MLflow 3 SQLite-backed registry using safe **`skops`** serialization with audited allowlist + SHA-256 verification before deserialization, immutable version history, centralized deployment eligibility checks (`409` on unapproved promotion/rollback), and safe rollback.
3. **Live Monitoring (`/monitoring`)** — Single-record JSON & CSV batch scoring, delayed ground-truth labels with auditable corrections, explicit 3-way traffic tagging (`production`, `benchmark_replay`, `simulated_drift`), bounded drift replay, and SSE streaming.
4. **Drift Detection (`/drift`)** — Authoritative SciPy engine (`KS`, `Chi²`, exact `Fisher`, 499-draw MC `G-test`, `PSI`, normalized `Wasserstein`, `JS divergence`) with BH-FDR adjustment, version-specific immutable reference baselines, and sandboxed Evidently `0.7.23` reconciliation.
5. **Reliability & Fairness (`/reliability`)** — Classification (ROC/PR/Calibration/Brier/ECE/exploratory threshold slider) & regression (MAE/RMSE/R²/residuals/heteroscedasticity) with Wilson & bootstrap 95% CIs, Fairlearn `MetricFrame` (`n >= 30`), and dynamic SHAP (`TreeExplainer` / `LinearExplainer`, OHE aggregation, `0.0` additivity error).
6. **AI Diagnosis & Recommendations (`/diagnosis`)** — Deterministic cross-module rule engine (works 100% without API keys), optional schema-validated Gemini enrichment (`google-genai`, mock-tested only), recommendation lifecycle (`manual_acknowledged` vs `verified_resolution`), and auth-guarded read-only Q&A.
7. **Model Recovery & Retraining (`/retraining`)** — Dynamic eligibility engine, synthetic-label exclusion, `input_hash` deduplication, explicit multiclass block (`400`), recency/class/fairness reweighting, val-guided tuning, sigmoid calibration (`skops`-safe), fresh holdout + train/eval hash overlap guard, non-independent holdout blocking (`eval #2+`), SSE progress, cancellation, and approval-gated promotion.
8. **Reports & Deployment History (`/reports`)** — Reproducible **JSON**, **formula-injection-safe CSV**, and **HTML-escaped print-to-PDF** reports with SHA-256 checksums, path-traversal protection, chronological timeline, and append-only application audit log.

---

## Historical Benchmark Results (v1.0.0–v1.0.1)

| Benchmark Dataset | License / Source | Champion v1 (`locked_test`) | Controlled Recovery Candidate (`benchmark_recovery`) | Gate Decision |
| --- | --- | --- | --- | --- |
| **Credit Default Risk** | CC BY 4.0 · OpenML `42477` | `random_forest_clf`: AUC `0.7690`, F1 `0.5256` | `hist_gradient_boosting_clf` (`fresh_holdout`, `n=91`): Acc `0.8022 → 0.8242`, AUC `0.8908 → 0.8810`, ECE `0.0733 → 0.2282` | **`retain_champion`** |
| **Adult Census Income** | CC BY 4.0 · OpenML `1590` | `logistic_regression`: AUC `0.9091`, F1 `0.6993` | `hist_gradient_boosting_clf` (`fresh_holdout`, `n=91`): Max DP `0.483 → 0.310`, AUC `0.9422 → 0.9381`, F1 `0.7347 → 0.7200` | **`retain_champion`** |
| **California Housing** | StatLib / BSD-3 loader (`sklearn`) | `random_forest_reg`: R² `0.8025`, RMSE `0.5222` | `hist_gradient_boosting_reg` (`locked_test_set`, `n=2,064`, eval `#1`): **RMSE `0.5222 → 0.4693` (−10.13%)**, **R² `0.8025 → 0.8405`** | **`candidate_eligible`** *(pending approval)* |

> **Honesty Note:** All recovery experiments above are `benchmark_recovery` runs on public datasets — not real production traffic. `GEMINI_API_KEY` is unset; Gemini paths were verified with mocked unit tests only. **External Download Limitation:** `sklearn.datasets.fetch_california_housing` may return **HTTP `403`** from Figshare on certain networks; ModelGuard surfaces an explicit actionable error instead of substituting fabricated data. You can retry later or upload your own labeled regression CSV via **Upload CSV** in Model Registry.

---

## Tech Stack

- **Frontend:** React 18, TypeScript 5.9, Tailwind CSS 3.4, Vite 6.4 (`React.lazy` code-split: `352.19 kB` entry / `107.91 kB` gzip), TanStack Query, Recharts, Zod, Lucide Icons
- **Backend:** FastAPI, SQLAlchemy 2.0, Alembic (`0001`–`0008`), Pydantic v2, SSE (`sse-starlette`), Python `3.12.9`
- **ML & MLOps:** Scikit-learn `1.7.2`, MLflow `3.18.2` (`skops` safe serialization), Evidently `0.7.23`, SHAP `0.54.1`, Fairlearn `0.15.0`, SciPy `1.18.1`
- **Optional AI:** Google Gemini API (`google-genai` `1.75.0`)
- **Database:** SQLite (`WAL` mode, separate `modelguard.db` and `mlflow.db`)

---

## Running Tests & Quality Checks

```bash
backend/.venv/bin/pytest -v backend/tests/
backend/.venv/bin/ruff check backend/app backend/alembic backend/tests
backend/.venv/bin/pip check
npm --prefix frontend audit
npm --prefix frontend run build
```

### Backup & Restore (Local Data)

```bash
# Backup (stop servers first for a clean SQLite WAL snapshot)
tar -czf modelguard-backup-$(date +%Y%m%d).tar.gz backend/data/

# Restore
tar -xzf modelguard-backup-YYYYMMDD.tar.gz
```

---

## Optional Deployment — Docker (Not Required)

Docker is **optional** and is **not** a mandatory requirement to run, evaluate, or demo ModelGuard. Container files (`backend/Dockerfile`, `frontend/Dockerfile`, `frontend/nginx.conf`, and `docker-compose.yml`) are provided for convenience if you choose to self-host:

```bash
export MODELGUARD_ADMIN_TOKEN="$(python3 -c 'import secrets; print(secrets.token_hex(24))')"
docker compose up --build -d
```

- Frontend (Nginx): `http://127.0.0.1:8080`
- Backend API: `http://127.0.0.1:8000/api/v1/health`

*(Note: Container execution is treated as optional; an isolated smoke test ran on macOS Docker Desktop `29.2.1` (`linux/aarch64`) — see [docs/history/FINAL_VERIFICATION_REPORT.md](docs/history/FINAL_VERIFICATION_REPORT.md) — while production TLS/ingress, PostgreSQL, and object storage remain outside this portfolio scope.)*

---

## API Overview (`/api/v1`)

| Group | Key Endpoints |
| --- | --- |
| System & Fleet | `GET /health`, `GET /system/status`, `GET /overview/summary` |
| Datasets & Registry | `POST /datasets/seed-benchmarks`, `POST /datasets/upload`, `POST /models/train`, `GET /models`, `POST /models/{id}/versions/{vid}/promote`, `POST /models/{id}/rollback`, `POST /models/{id}/versions/{vid}/verify` |
| Live Monitoring | `POST /models/{id}/predict`, `POST /models/{id}/batches/upload`, `POST /models/{id}/batches/replay`, `POST /models/{id}/labels`, `GET /models/{id}/monitoring/stream` |
| Drift, Reliability & SHAP | `POST /models/{id}/drift/run`, `GET /drift/runs/{id}/evidently-html`, `POST /models/{id}/reliability/run`, `POST /models/{id}/shap/run`, `POST /models/{id}/predictions/{pid}/shap` |
| Diagnosis & Q&A | `POST /models/{id}/diagnose`, `PATCH /recommendations/{id}`, `POST /diagnoses/{id}/ask` |
| Recovery & Retraining | `GET /models/{id}/recovery/eligibility`, `POST /models/{id}/retraining/jobs`, `POST /retraining/jobs/{id}/{cancel,approve,reject}`, `GET /models/{id}/retraining/stream` |
| Reports & Audit | `POST /models/{id}/reports`, `GET /reports`, `GET /reports/{id}/download`, `GET /deployments/timeline`, `GET /audit-logs` |

---

## Security & Known Limitations

- **Zero unsafe model deserialization:** Uploaded `.pkl`/`.joblib` files are rejected; registered pipelines use `skops` with a 5-class allowlist and SHA-256 verification before loading.
- **Auth enforcement:** `MODELGUARD_ADMIN_TOKEN` (>= 16 chars) is mandatory outside localhost `development` mode. All application data routes, including reads, downloads, mutations and both SSE streams, enforce `require_admin_access`. `/api/v1/health` exposes only service/version/module metadata; `/api/v1/system/status` redacts environment, Python runtime, architecture, and package versions whenever authentication is required and no valid token is supplied. MLflow usage telemetry defaults to disabled; optional Gemini calls only occur when configured.
- **Injection & path defenses:** CSV formula neutralization, strict `html.escape` + CSP `default-src 'none'` on HTML reports, `resolve_safe_path` traversal containment.
- **Known limitations:** Live Gemini API unverified (mock-tested only; deterministic mode active); external California Housing Figshare host can return HTTP `403` (actionable error shown, no fabricated fallback); multiclass SHAP (`400`) & multiclass recovery (`400`) unsupported; Docker runtime was not rerun for `v1.1.2`; single-node SQLite; audit log is application-layer append-only (not cryptographic WORM).

---

## GitHub Description & Resume Bullets

**GitHub Description:**  
*End-to-end MLOps monitoring, drift detection, Fairlearn fairness, SHAP explainability, deterministic AI diagnosis, and Champion-vs-Challenger recovery platform (FastAPI, React/TS, MLflow 3, Evidently, SQLite).*

**Resume Bullets:**
- Built **ModelGuard**, an 8-module full-stack MLOps platform (FastAPI, React/TypeScript, SQLite WAL, MLflow 3) covering leakage-free training, live SSE monitoring, statistical drift detection (KS/Chi²/Fisher/BH-FDR + Evidently), Fairlearn auditing, and SHAP explainability across classification and regression.
- Implemented an evidence-based diagnostic engine (deterministic + schema-validated optional Gemini) and Champion-vs-Challenger recovery pipeline with fresh-holdout gating, `skops` safe serialization, SHA-256 integrity checks, rollback lineage, and formula/XSS-safe reporting.
- Historical v1.0.0–v1.0.1 evaluation across 3 public benchmarks (`Credit Default`, `Adult Income`, `California Housing`), achieving a **10.13% RMSE reduction** (`0.5222 → 0.4693`, R² `0.8025 → 0.8405`) while accurately retaining champions when accuracy conflicted with AUC/F1/calibration.
- Hardened backend & frontend with **55 unified backend tests + 2 frontend workflow tests**, dependency vulnerability audits (`0` `npm audit` vulnerabilities), `0` `ruff` errors, and route-level code-splitting reducing the initial JS bundle by **62.6%** (`941.5 kB → 352.19 kB`).

---

## License & Third-Party Attribution

ModelGuard's source code is licensed under the **[MIT License](LICENSE)** — Copyright (c) 2026 **Snehal Jadhav**.

Third-party libraries and public benchmark datasets remain under their respective compatible licenses:
- **MIT:** FastAPI, React, Tailwind CSS, SQLAlchemy, Fairlearn, SHAP, TanStack Query, Recharts, Lucide
- **BSD-3-Clause:** Scikit-learn, SciPy, NumPy, Pandas (`fetch_california_housing` loader)
- **Apache-2.0:** MLflow, Evidently, `google-genai`
- **Datasets:** Credit Default Risk (`OpenML 42477`, CC BY 4.0), Adult Census Income (`OpenML 1590`, CC BY 4.0), California Housing (StatLib public research dataset, Pace & Barry 1997)

---

## Documentation Index

- [FINAL_RELEASE_VERIFICATION.md](FINAL_RELEASE_VERIFICATION.md) — Current v1.1.2 final UAT, PDF report QA, cleanup summary, and deployment limitations
- [docs/history/](docs/history/) — Archived milestone verification reports (`v1.0.0`, `v1.0.2`, `v1.0.3`), including historical security, bundle, and optional Docker evidence
- [ARCHITECTURE.md](ARCHITECTURE.md) — System design, data leakage rules, statistical matrix & ADR-001 to ADR-018
- [PROJECT_STATUS.md](PROJECT_STATUS.md) — Complete phase-by-phase build log
- [AGENTS.md](AGENTS.md) — Engineering & safety guidelines
- [LICENSE](LICENSE) — MIT License (Snehal Jadhav)
