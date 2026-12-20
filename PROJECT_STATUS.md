# PROJECT_STATUS.md — ModelGuard Development Log

> **v1.1.2 final frozen release:** See [FINAL_RELEASE_VERIFICATION.md](FINAL_RELEASE_VERIFICATION.md) for the final UAT, PDF report layout polish, repository cleanup, and deployment limitations. Earlier phase results, Git checkpoints, database counts and screenshots below are historical evidence from prior milestones.


**Current Phase:** **`v1.1.2`** (Final frozen, GitHub-ready local-first portfolio release; Docker optional)  
**Preserved Checkpoints:** Phase 0 (`36975dd`), Phase 1 (`def9f71`, `55ad4b3`), Phase 2 (`5bd3633`), Phase 3 (`b7efeed`), Phase 4 (`63521b4`), Phase 5 (`9fcf22d`), Phase 6 (`ba0d513`), Phase 7 (`dd97e10`), `v1.0.0-rc1` (`0c95f6c`), `v1.0.0-rc2` (`4e79925`)  
**Last Updated:** 2026-12-20  
**Release Report:** See [FINAL_RELEASE_VERIFICATION.md](FINAL_RELEASE_VERIFICATION.md).

---

## Phase Progress Summary (Incremental Vertical-Slice Roadmap)

| Phase | Vertical Slice (Backend + Frontend Delivered Together) | Status | Notes |
| --- | --- | --- | --- |
| **Phase 0** | Git init, isolated envs, architecture & docs, ML runtime check, live FE↔BE proxy | **Complete** (`36975dd`) | Preserved |
| **Phase 1** | SQLite/Alembic, MLflow 3 `skops` + SHA-256 registry, 3 benchmarks + **App Shell & Model Registry UI** | **Complete** (`def9f71`, `55ad4b3`) | Browser QA verified |
| **Phase 2** | Prediction/CSV/label/controlled drift replay, SSE stream + **Live Monitoring UI** | **Complete** (`5bd3633`) | Browser QA verified |
| **Phase 3** | SciPy+BH-FDR drift engine, Evidently `0.7.23`, refinements + **Drift Detection UI** | **Complete** (`b7efeed` + Phase 3 refinements below) | 120-window empirical matrix recorded |
| **Phase 4** | Reliability (clf + reg), Fairlearn `MetricFrame`, SHAP + **Module 05 3-Tab UI** | **Complete** (`63521b4`) | `26` tests green, `0.0` SHAP additivity error |
| **Phase 5** | Deterministic + optional Gemini diagnosis, Q&A & lifecycle + **AI Diagnosis UI** | **Complete** (`9fcf22d`) | `31` tests green (Gemini mocked; live API not verified) |
| **Phase 6** | Recovery eligibility, controlled retraining, gate & safe promotion + **Module 07 UI** | **Complete** (`ba0d513`) | `36` tests green, 3 real benchmark recovery demos |
| **Phase 7** | Reports (`JSON`/`CSV`/`HTML`), timeline, security guards + **Module 08 & Overview UI** | **Complete** (`dd97e10`) | `39` tests green, **8/8 modules live** |
| **Phase 8** | Final audit, 12 static-review remediations, `pip-audit`, local VS Code + optional Docker verification, workflow/status refinements & final ZIP | **Complete (`v1.0.0`)** | `46/46` unified pytest; `0/145` pip-audit; fresh-ZIP 3-benchmark E2E passed; unmonitored models never labeled `healthy` |

---

## Phase 3 Minor Refinements Completed (Prior to Freezing Phase 3)
1. **Repeated Multi-Seed Empirical Drift Matrix (`120` windows, California Housing actual `train` vs `monitoring_pool`, 10 seeds/cell):**
   - `n=40`: `none` → **`1/10 (10%)` false-positive run rate** (`mean_share=0.025`), `mild` → `6/10 (60%)`, `moderate/severe` → `10/10 (100%)`.
   - `n=80` & `n=150`: `none` → **`0/10 (0%)`** (`mean_share=0.013`), `mild/moderate/severe` → **`10/10 (100%)`**.
   - Demonstrates why we explicitly avoid claiming a general 0% false-positive rate from only 3 windows and enforce `low_sample_warning` below `n=100`.
2. **Sparse Categorical Validity:** Replaced raw smoothed G-test with **exact `fisher_exact`** (`2×2`) and **499-draw Monte Carlo G-test** (`>2` categories) when expected cell counts `< 5`.
3. **Feature-Level Evidently Disagreement:** Parses per-column Evidently `ValueDrift` flags and surfaces `feature_disagreements` inside `reconciliation_note` even when both engines agree on the overall dataset status.
4. **Bootstrap 95% CIs on `performance_delta`:** Degradation now requires the 95% bootstrap CI to exclude baseline (not just a point delta).
5. **Constant-Feature Runtime Warnings Investigated (No Global Suppression):** Excluded zero-variance constant columns before passing DataFrames to Evidently (keeping them as `not_applicable` in ModelGuard's authoritative engine), dropping pytest warnings from **`28` → `16`**.

---

## Phase 4 Deliverables Completed

### Backend
- **Alembic Migration `0004_phase4_reliability`:** Added `reliability_runs`, `fairness_group_metrics`, and `shap_runs`.
- **Reliability & Fairness Engine (`services/reliability.py`):**
  - Strictly evaluates verified non-synthetic matched labels (`production`, `benchmark_replay`; excludes `simulated_drift`).
  - Classification: Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, Confusion Matrix, ROC/PR curves, Brier, 10-bin ECE calibration curve, **Wilson & bootstrap 95% CIs**, single-class undefined AUC guards, plus **exploratory decision-threshold evaluator** (never modifies production threshold or touches `locked_test`).
  - Regression: MAE, RMSE, R², residual mean/std/skew, Actual-vs-Predicted scatter, Residual histogram, Error-by-prediction-range bins, **bootstrap 95% CIs**.
  - **Fairlearn `MetricFrame`:** Evaluated only when protected group attrs exist (`not_applicable` otherwise; never infers attrs) and subgroup `n >= 30` (Wilson CIs, DP / Equal Opportunity / Equalized Odds diffs, regression MAE gap, no universal pass/fail score, explicit non-discrimination caveat).
- **SHAP Explainability Engine (`services/explain.py`):**
  - Dynamic `TreeExplainer` (RF/ET/HistGB) & `LinearExplainer` (LogisticRegression/Ridge).
  - Aggregates one-hot encoded column SHAP values back to original parent feature names.
  - Declares exact `output_scale` (`probability` / `log_odds` / `predicted_value`), verifies additivity, computes `val`-baseline vs current importance + Spearman ρ, and exposes per-prediction local waterfall explanations.
- **REST API (`routers/reliability.py`):** `/reliability/run`, `/reliability/runs`, `/reliability/runs/{id}`, `/reliability/threshold-eval`, `/shap/run`, `/shap/runs`, `/predictions/{pid}/shap`.

### Frontend (`ReliabilityFairnessPage.tsx`)
- Connected `05 Reliability & Fairness` (`P4` badge removed, footer `Phase 4 Active · v0.4.0`).
- **3 connected tabs:** `Model Reliability` (baseline vs current chart, CI table, task-adaptive ROC/Calibration/Confusion+Exploratory Threshold or Scatter/Residuals/Range Errors), `Fairness Analysis` (protected attr pills, `Not Applicable` / `Insufficient Evidence` states, disparity metrics, subgroup table with Wilson CIs, non-discrimination caveat), and `Explainable AI` (output scale & additivity badges, Spearman ρ, global Baseline vs Current bar chart, Local Prediction Waterfall with positive purple / negative navy diverging bars).

---

## Real Verified 3-Benchmark Phase 4 Results

| Model | Reliability (`n`, coverage) | Fairness (`Fairlearn MetricFrame`) | SHAP Explainer / Scale / Additivity / ρ | Top 3 Features |
| --- | --- | --- | --- | --- |
| **Credit Default Risk Baseline** | `n=261` (`100%`), `Acc 0.754`, `F1 0.483` (`n=61` audit before 200-row replay) | `SEX`: DP `0.1159`, EOpp `0.0527`, EOdds `0.0961`; `age_group`: DP `0.1774`, EOpp `0.1323`, EOdds `0.1323` | `TreeExplainer` · `probability` · **`err=0.0`** · `ρ=0.989` | `x6`, `x7`, `x8` |
| **Adult Income Fairness Baseline** | `n=260` (`100%`), `Acc 0.8462 [0.797, 0.885]`, `F1 0.7333 [0.641, 0.804]`, `AUC 0.9397 [0.903, 0.964]` | `sex`: DP `0.3969`, EOpp `0.2126`, EOdds `0.2300`; `race`: **`insufficient_evidence`**; `age_group`: DP `0.4440`, EOpp `0.1786`, EOdds `0.2521` | `LinearExplainer` · `log_odds` · **`err=0.0`** · `ρ=0.961` | `marital-status` (OHE aggregated), `capital-gain`, `education-num` |
| **California Housing Regression** | `n=60` (`100%`), `MAE 0.310 [0.218, 0.406]`, `RMSE 0.463 [0.327, 0.602]`, `R² 0.801 [0.693, 0.889]` | **`not_applicable`** (no protected attrs defined) | `TreeExplainer` · `predicted_value` · **`err=0.0`** · `ρ=0.976` | `MedInc`, `AveOccup`, `Latitude` |

---

## Test & Verification Results (Phase 4)

| Check | Result |
| --- | --- |
| Alembic `0003` → `0004` → `0003` → `0004` | Passed (pytest) + real `modelguard.db` upgraded to `0004_phase4_reliability` |
| Full pytest suite (`test_phase0_*` through `test_phase4_reliability.py`) | **`26 passed, 16 warnings`** in `98.76s` (dropped from `28` → `16` warnings without global suppression) |
| `ruff check backend/app backend/alembic backend/tests` | **`All checks passed!`** (`0` errors) |
| Frontend `npm run build` (`tsc --noEmit && vite build`) | **Passed** in `2.87s` (`882.20 kB` JS / `242.62 kB` gzipped, `25.87 kB` CSS) |
| Browser QA (`127.0.0.1:5173/reliability`) | **Passed (`0` console errors, `0` HTTP 4xx/5xx)** — Adult Income Tabs 1/2/3 (`Threshold Slider`, `sex` vs `race` `Insufficient Evidence`, `Local Waterfall`), California Housing Tabs 1/2/3 (`Actual vs Predicted`, `Not Applicable`, `TreeExplainer`), mobile `390×844` zero page overflow. Post-QA polish applied: `interval={0}` on SHAP Y-axes (every feature labeled) and `flex-wrap` on mobile 3-tab switcher. |

---

## Phase 5 Deliverables Completed

### Backend
- **Alembic Migration `0005_phase5_diagnosis`:** Added `diagnoses` and `recommendations` tables with foreign keys to `models`, `model_versions`, `drift_runs`, `reliability_runs`, and `shap_runs`.
- **Evidence-Linked Deterministic Engine (`services/diagnosis.py`):**
  - Integrates Model Registry, Live Monitoring, Drift Detection, Model Reliability, Fairlearn Fairness, and SHAP outputs.
  - Strictly distinguishes data drift, prediction drift, verified performance degradation / possible concept drift, incoming data quality issues, subgroup disparities, SHAP rank shifts & additivity warnings, insufficient evidence, and healthy baselines.
  - Never recommends retraining solely because data drift is detected; detects contradictory cross-signal nuances and suppresses duplicate recommendation categories.
  - Enforces model-version and traffic-source compatibility (`simulated_drift` diagnoses explicitly exclude non-synthetic reliability/fairness audits and surface a compatibility notice).
- **Privacy-Safe Optional Gemini Enrichment (`google-genai`):**
  - 100% functional without `GEMINI_API_KEY` (`deterministic_only` mode).
  - Transmits only aggregated summary statistics (no raw customer rows, PII, or small-group `n < 30` identifying counts).
  - Validates structured Pydantic outputs (`GeminiFindingSupplement`, `GeminiQAResponse`) and allowlisted `evidence_id` citations; falls back transparently (`gemini_fallback` + `fallback_reason`) on malformed JSON, hallucinated citations, API failures, or timeouts.
- **Persistent Lifecycle & Grounded Read-Only Q&A (`routers/diagnosis.py`):**
  - `POST /models/{id}/diagnose`, `GET /models/{id}/diagnoses`, `GET /diagnoses/{id}`, `PATCH /recommendations/{id}` (requires `verification_note >= 5 chars` when marking `resolved`), and read-only `POST /diagnoses/{id}/ask` separating `facts`, `hypotheses`, and `insufficient_information`.

### Frontend (`AIDiagnosisPage.tsx`)
- Connected **Module 06 AI Diagnosis** (`Phase 5 Active · v0.5.0`, Module `07` labeled `P6`, Module `08` labeled `P7`).
- Model/version/source/window selectors, chronological history pills (`#1` oldest → `#N` newest), `Deterministic mode` / `Gemini assisted` / `Gemini fallback` badge, overall status & cross-signal nuance banners, compatibility/staleness notices, prioritized findings with **View Evidence** deep links (top-right aligned), recommendation lifecycle editor with inline validation, structured **Recovery Handoff** card, and grounded read-only **Contextual Q&A** panel.

---

## Real Verified 3-Benchmark Phase 5 Diagnosis Results (`deterministic_only`)

| Model | Traffic Source | Overall Status | Findings | Recommendations | Retraining Advised? |
| --- | --- | --- | --- | --- | --- |
| **Credit Default Risk Baseline** | `benchmark_replay` | `investigation_required` | `fairness_disparity` (`age_group` DP `0.177`, EOdds `0.132`) | `fairness_review` | **No** |
| **Credit Default Risk Baseline** | `simulated_drift` | `investigation_required` | `data_drift` (mild, `3/25`), `pending_labels` *(non-synthetic fairness excluded)* | `collect_labels`, `investigate_drift` | **No** |
| **Adult Income Fairness Baseline** | `benchmark_replay` | `investigation_required` | `prediction_drift` (`PSI=0.357`), `fairness_disparity` (`sex` DP `0.397`, `age_group` DP `0.444`) + 2 cross-signal nuances | `investigate_prediction_drift`, `fairness_review` | **No** |
| **Adult Income Fairness Baseline** | `simulated_drift` | `investigation_required` | `data_quality` (`9/40` missing), `data_drift` (mild, `3/15`), `prediction_drift` (`PSI=1.788`), `pending_labels` | `collect_labels`, `data_pipeline_fix`, `investigate_drift` | **No** |
| **California Housing Regression** | `benchmark_replay` | `healthy` | None | `continue_monitoring` | **No** |
| **California Housing Regression** | `simulated_drift` | `investigation_required` | `data_drift` (moderate, `3/8`), `prediction_drift` (`PSI=2.134`), `pending_labels` | `collect_labels`, `investigate_drift` | **No** |

---

## Test & Verification Results (Phase 5)

| Check | Result |
| --- | --- |
| Alembic `0004` → `0005` → `0004` → `0005` | Passed (`test_phase5_diagnosis.py`) + real `modelguard.db` upgraded to `0005_phase5_diagnosis` |
| Phase 5 suite (`test_phase5_diagnosis.py`) | **`5 passed, 1 warning`** in `21.61s` (healthy, drift-only, degradation, contradictions, fairness/privacy, stale v0 FK run, SHAP warning, lifecycle verification guard, mocked Gemini valid/malformed/hallucinated/timeout/API-error/Q&A fallback, REST roundtrip) |
| Combined regression suite (`test_phase0_*` through `test_phase5_*`) | **`31 passed, 16 warnings`** (`26` prior passing + `5` Phase 5 passing; `0` new warnings) |
| `ruff check` (Phase 5 backend + tests) | **`All checks passed!`** (`0` errors) |
| Frontend `npm run build` (`tsc --noEmit && vite build`) | **Passed** in `2.87s` (`904.58 kB` JS / `247.77 kB` gzipped, `27.42 kB` CSS) |
| Browser QA (`127.0.0.1:5173/diagnosis`) | **Passed (`0` console errors, `0` HTTP 4xx/5xx across 46 requests)** — All 3 benchmarks & history pills, `View Evidence` navigation to `/drift`, Q&A `"Should we retrain right now?"`, inline `Resolved` note validation, mobile `390×844` zero overflow, post-polish screenshot verified (`final_step_185.png`). |

> **Gemini Verification Note:** `GEMINI_API_KEY` is **not configured** in this environment. All Gemini paths (valid structured JSON, malformed JSON, hallucinated citations, API errors, timeouts, and Q&A fallback) were verified via **mocked unit tests only** — **no live Gemini API call has been performed or claimed**.

---

## Phase 6 Deliverables Completed

### Backend
- **Alembic Migration `0006_phase6_retraining`:** Added `retraining_jobs` and `holdout_evaluations` tables, plus `resolution_type` (`manual_acknowledged` vs `verified_resolution`) and `verification_evidence_json` columns on `recommendations`.
- **Audited `skops` Allowlist (`services/registry.py`):** Added `sklearn.calibration._CalibratedClassifier` and `sklearn.calibration._SigmoidCalibration` for safe Platt sigmoid calibration serialization (no pickle fallback).
- **Recovery, Retraining & Gate Engine (`services/retraining.py`):**
  - Dynamic eligibility engine (`continue_monitoring`, `collect_labels`, `investigate_data_quality`, `review_fairness`, `retraining_recommended`, `retraining_blocked`) joining verified `GroundTruthLabelRecord` rows (`verified=True`, `production`/`benchmark_replay` only; strictly excludes `simulated_drift`).
  - Controlled techniques: recent verified labels, recency weighting, balanced class weighting, val-guided hyperparameter tuning (Mac-safe caps: max `160` trees, `3` tuning candidates, `1` active job/model), alternative algorithms, sigmoid probability calibration, val-only threshold optimization, and Kamiran–Calders `(group, label)` fairness reweighting.
  - Background job runner with SSE progress stream (`/retraining/stream`), duplicate-job guard (`409 JOB_ALREADY_RUNNING`), safe cancellation, and startup restart recovery (`recover_interrupted_jobs_on_startup`).
  - **Fresh Holdout & Reuse Audit:** Carves a fresh held-out window (`>= 80` verified non-synthetic labeled rows) to avoid repeatedly hammering `locked_test_set`, and logs every evaluation in `holdout_evaluations` with explicit reuse warnings.
  - **Champion-vs-Challenger Gate:** Compares active champion and candidate on the exact same held-out dataset (primary/secondary metrics, bootstrap 95% CIs, Brier/ECE calibration, p95 latency/row, Fairlearn subgroup regression, SHA-256 + `skops` integrity, exact `schema_hash` compatibility). Never auto-promotes.
  - **Safe Promotion & Rollback:** Optimistic concurrency check (`409 CONCURRENT_PROMOTION_CONFLICT`), MLflow alias rollback compensation on SQLite commit failure, version-specific monitoring reference check, and `verified_resolution` propagation to linked diagnosis recommendations.
- **REST & SSE Router (`routers/retraining.py`):** `GET /models/{id}/recovery/eligibility`, `POST/GET /models/{id}/retraining/jobs`, `GET /retraining/jobs/{id}`, `POST /retraining/jobs/{id}/{cancel,approve,reject}`, and `GET /models/{id}/retraining/stream`.

### Frontend (`RecoveryRetrainingPage.tsx`)
- Connected **Module 07 Recovery & Retraining** (`Phase 6 Active · v0.6.0`; Module `08` marked `P7`).
- Includes eligibility outcome badge, source diagnosis & benchmark/production history scope selectors, recommended actions checklist, controlled technique toggles, SSE live progress bar, Champion-vs-Challenger Recharts bar chart + CI/calibration/latency table, 6 explicit validation gate checks, `Approve & Promote` / `Reject Candidate` / `Safe Rollback` controls, and resolution-type badges (`Manual acknowledgement` vs `Verified resolution`) surfaced in Module 06.

---

## Real 3-Benchmark Phase 6 Recovery Results (`benchmark_recovery`, Awaiting User Approval)

| Model | Candidate & Config | Eval Split (`n`) | Champion → Candidate Key Metrics | Gate Decision | Notes |
| --- | --- | --- | --- | --- | --- |
| **California Housing Regression** (`7e6ab5b2`) | `hist_gradient_boosting_reg` (val-tuned + `60` verified recent rows) | `locked_test_set` (`n=2,064`, eval `#1`) | RMSE `0.5222 → 0.4693` (`-0.0529`), R² `0.8025 → 0.8405`, MAE `0.3425 → 0.3088`, p95 `0.690 → 0.869 ms/row` | **`candidate_eligible`** (6/6 pass) | `approval_status=pending` — never auto-promoted |
| **Adult Income Fairness** (`429026c5`) | `hist_gradient_boosting_clf` (recency + fairness reweighting + `169` recent rows) | `fresh_holdout` (`n=91`, eval `#1`) | ROC-AUC `0.9422 → 0.9381` (`-0.0041`), F1 `0.7347 → 0.7200`, ECE `0.0837 → 0.0639`, Max DP `0.483 → 0.310` | **`retain_champion`** | Fairness improved markedly, yet AUC/F1 dipped slightly |
| **Credit Default Risk** (`54cdf969`) | `hist_gradient_boosting_clf` (class + fairness reweighting + `170` recent rows) | `fresh_holdout` (`n=91`, eval `#1`) | Accuracy `0.8022 → 0.8242`, ROC-AUC `0.8908 → 0.8810`, F1 `0.6400 → 0.6364`, ECE `0.0733 → 0.2282`, Max EOdds `0.200 → 0.071` | **`retain_champion`** | Refused promotion despite higher Accuracy due to AUC/F1 drop & calibration shift |

---

## Test & Verification Results (Phase 6)

| Check | Result |
| --- | --- |
| Alembic `0005` → `0006` → `0005` → `0006` | Passed (`test_phase6_retraining.py`) + real `modelguard.db` upgraded to `0006_phase6_retraining` |
| Phase 6 suite (`test_phase6_retraining.py`) | **`5 passed, 1 warning`** in `41.35s` (synthetic-only block, duplicate-job guard, cancel, restart recovery, fresh holdout, `skops` Platt calibration, fairness reweighting, MLflow↔SQLite compensation rollback, concurrent approval conflict, verified vs manual resolution, holdout reuse warning, rejection, rollback, REST roundtrip) |
| Full regression suite (`test_phase0_*` through `test_phase6_*`) | **`36 passed, 16 warnings`** in `154.55s` (`0` new warnings) |
| `ruff check` (Phase 6 backend + tests) | **`All checks passed!`** (`0` errors) |
| Frontend `npm run build` (`tsc --noEmit && vite build`) | **Passed** in `3.02s` (`932.10 kB` JS / `252.70 kB` gzipped, `28.33 kB` CSS) |
| Browser QA (`127.0.0.1:5173/retraining`) | **Passed (`0` console errors, `0` HTTP 4xx/5xx across 50 requests)** — Desktop `1280×800` ([final_step_199.png](...)) verified all 3 benchmarks, BarChart, 6 Validation Gate Checks, Approve/Reject gating, and `View Diagnosis` link. Mobile `390×844` overflow defect caught (table + algorithm cell missing `min-w-0`/`break-all`), fixed, rebuilt, and re-verified (`0` horizontal overflow in `final_step_208.png`). |

---

## Phase 7 Deliverables Completed (Including Pre-Freeze Phase 6 Safeguards)

### Pre-Freeze Safeguards Verified
1. **Registry Promotion Bypass Blocked (`routers/models.py`):** `POST /models/{id}/versions/{vid}/promote` rejects any recovery `candidate`/`rejected` version or unapproved linked retraining job with **`409 GATE_APPROVAL_REQUIRED`**.
2. **Repeated Holdout Reuse Limit (`services/retraining.py`):** Blocks silent `locked_test_set` reuse once `holdout_eval_count >= 3` unless `allow_holdout_reuse=true`; explicitly surfaces `insufficient_evidence` when fresh-holdout subgroup counts fall below `n=30`.
3. **Full Isolated Lifecycle Verified (`test_phase7_reports.py`):** Tested `promote v2 → predict on v2 → rollback v1 → predict on v1` while preserving v2 monitoring logs.
4. **California Housing candidate (`7e6ab5b2`) preserved pending user approval** (`approval_status=pending`).

### Backend
- **Alembic Migration `0007_phase7_reports`:** Added `reports` table storing immutable SHA-256 checksums, template/format/detail level, `lineage_json`, `evidence_coverage_json`, and confined `artifact_rel_path`. Real `modelguard.db` upgraded cleanly.
- **Reports, Timeline & Fleet Overview Engine (`services/reports.py`):**
  - 4 templates (`executive_governance`, `model_health`, `drift_analysis`, `fairness_reliability`), 2 detail levels (`executive`, `technical`), 3 formats (`json`, **formula-injection-safe `csv`**, **HTML-escaped print-ready `html`** with `@media print` CSS for PDF export).
  - Security headers on downloads: `X-Content-Type-Options: nosniff`, `X-Report-SHA256`, and `Content-Security-Policy: default-src 'none'; style-src 'unsafe-inline';` on HTML.
  - Strict `resolve_safe_path` traversal containment (`400 INVALID_REPORT_PATH`) and SHA-256 read verification (`409 REPORT_INTEGRITY_FAILED`).
  - Unified chronological timeline (`GET /deployments/timeline`) merging `deployment_events` and `retraining_jobs`.
  - Real categorical **Fleet Overview** (`GET /overview/summary`) with explicit `evidence_coverage` (`4/4`) — zero arbitrary 0–100 scores that missing labels could inflate.

### Frontend (All 8/8 Modules Live — Zero Pending Badges)
- **Finalized Module 01 Overview Dashboard (`OverviewPage.tsx`):** KPI strip (`3` models, `3` champions, `3` investigation/drift, `1` pending candidate / `2` retained), categorical Fleet Health & Recovery Outcomes table with `4/4` coverage, Recent Activity feed, Methodology note, and direct deep links.
- **Module 08 Reports & Deployment History (`ReportsHistoryPage.tsx`):** Report generator (`HTML/Print-to-PDF`, `JSON`, formula-safe `CSV`), persisted reports table with SHA-256 checksums & downloads, chronological Deployment & Recovery Timeline, and Immutable Audit Log.
- Updated `LayoutShell.tsx` to **`Phase 7 Active · v0.7.0`** with no pending badges on any module.

---

## Real Persisted Phase 7 Verification Snapshot (`modelguard.db`)
- **9 real generated reports** (`3 HTML`, `3 JSON`, `3 CSV` across Credit Default, Adult Income, California Housing — all `7/7` module coverage, SHA-256 checksummed on disk).
- **Live Fleet Overview:** `3` registered models, `3` active champions, `3` requiring investigation / drift alerts / awaiting labels, `1` pending candidate (**California Housing `7e6ab5b2`**), `2` retained/rejected (**Adult Income `429026c5`**, **Credit Default `54cdf969`**).

---

## Test & Verification Results (Phase 7)

| Check | Result |
| --- | --- |
| Alembic `0006` → `0007` → `0006` → `0007` | Passed (`test_phase7_reports.py`) + real `modelguard.db` upgraded to `0007_phase7_reports` |
| Phase 7 suite (`test_phase7_reports.py`) | **`3 passed, 1 warning`** in `12.87s` (CSV formula & HTML injection escaping, path traversal `400`, SHA-256 tamper `409`, promotion bypass `409`, 3-eval holdout reuse block, full promote→monitor→rollback lifecycle, JSON/CSV/HTML downloads, overview & timeline) |
| Full regression suite (`test_phase0_*` through `test_phase7_*`) | **`39 passed, 16 warnings`** in `164.49s` (`0` new warnings) |
| `ruff check` (Phase 7 backend + tests) | **`All checks passed!`** (`0` errors) |
| Frontend `npm run build` (`tsc --noEmit && vite build`) | **Passed** in `2.86s` (`941.54 kB` JS / `254.20 kB` gzipped) |
| Full 8-module Browser QA (`127.0.0.1:5173`) | **Passed (`0` console errors, `0` HTTP 4xx/5xx)** — Verified `/` (`1280×800`, `final_step_233.png`), Modules `02–07` smoke check, `/reports` both tabs (`9` reports + CSV download + timeline + `40` audit rows), and mobile `390×844` zero overflow. Fixed literal `@media print` backticks and tight Format/Generate spacing in `ReportsHistoryPage.tsx`. |

---

## Known Limitations
1. **Live Gemini API unverified:** `GEMINI_API_KEY` is unset; deterministic mode active.
2. **Remaining `16` pytest warnings:** `11` upstream (`evidently`/`litestar`/`starlette.testclient`) + `5` synthetic `const_feat`/sparse runtime warnings.
3. **Multiclass SHAP unsupported:** Returns explicit `400 SHAP_MULTICLASS_UNSUPPORTED`.
4. **Bundle size (`941.5 kB` minified):** Dynamic import code-splitting scheduled for Phase 8.
5. **Minor `/monitoring` KPI sub-line clip:** `p95 0.38 · p99 0.38 · batch 19.5 ms` clips trailing `ms` on `1280×800` — queued for Phase 8 polish.

---

## Proposed Phase 8 (Final Hardening, Packaging & Verification)
1. **Frontend polish & performance:** Route-level `React.lazy` code-splitting to shrink main bundle below `500 kB`, plus minor `/monitoring` KPI sub-line wrap fix.
2. **Security & quality audit:** Full `npm audit`, `pip check`, `ruff check`, `.env` & git-history secret scan, and final verification of `locked_test_set` isolation & auth guard.
3. **Deployment & portfolio polish:** Optional clean `Dockerfile` / `docker-compose.yml` (local SQLite/MLflow volumes, non-root user, explicit `MODELGUARD_ADMIN_TOKEN`), plus final polished `README.md` with architecture diagram, setup guide, verified metrics table, and resume-ready highlights.
4. **Final full-stack E2E smoke check** across all 8 modules & clean release tag (`v1.0.0`).
