# ARCHITECTURE.md — ModelGuard System Architecture

> **Architecture baseline (`v1.1.2`):** Eight connected modules, SQLite WAL + MLflow 3 registry, immutable version history, and canonical evidence scoping. Current release verification evidence is in [FINAL_RELEASE_VERIFICATION.md](FINAL_RELEASE_VERIFICATION.md). Application routes and SSE require configured authentication; the health/system status bootstrap remains public (sensitive fields redacted when unauthenticated outside localhost dev mode). MLflow telemetry is disabled by default.


## 1. Overview

ModelGuard is a local-first, full-stack **AI-Powered Model Monitoring and Reliability Platform** designed for real-world MLOps workflows. It supports both **classification** and **regression** tasks end-to-end across eight interconnected modules backed by persistent SQLite state and an MLflow Model Registry.

```mermaid
flowchart TB
    subgraph Client["Frontend (React + TypeScript + Tailwind CSS + Vite)"]
        UI["8 Connected Views (Navy / Purple / White)"]
        TQ["TanStack Query + Zod Validation"]
        SSE_C["SSE Live Event Consumer"]
        UI --> TQ
        UI --> SSE_C
    end

    subgraph API["FastAPI Control Plane (/api/v1)"]
        SEC["Security Layer (CORS, Env-Aware Auth, Rate Limit, Pydantic v2)"]
        RTR["REST Routers + SSE Streams"]
        BG["Background Job Runner (Training, Retraining, Drift, SHAP)"]
        SEC --> RTR
        RTR --> BG
    end

    subgraph Engines["ML & Reliability Engines (Real Calculations Only)"]
        PIPE["Leakage-Free ML Pipeline (Sklearn)"]
        INF["Inference, Schema Check & Controlled Replay"]
        DRF["Drift Engine (Evidently 0.7 + SciPy + BH-FDR)"]
        REL["Reliability & Fairness (Calibration, Residuals, Fairlearn)"]
        XAI["Explainability (SHAP Global, Local & Rank Drift)"]
        DIA["Diagnosis Engine (Deterministic Rules + Optional Gemini 2.5)"]
        REC["Recovery & Retraining (Champion vs Challenger Gate)"]
        RPT["Reports & Export Engine (JSON / Safe CSV / HTML)"]
    end

    subgraph Storage["Persistence & Artifact Layer"]
        APPDB[("modelguard.db (SQLite WAL)\nApp Metadata, Predictions, Labels,\nDrift, Reliability, Fairness, SHAP,\nDiagnoses, Jobs, Deployments, Alerts")]
        MLFDB[("mlflow.db (SQLite)\nExperiments, Runs, Params, Metrics,\nModel Registry & Aliases")]
        ART["Artifact Store\n(MLflow models, SHA-256 manifests,\nbaseline parquet, Evidently HTML, reports)"]
    end

    GEM["Google Gemini API\n(Optional — Aggregated Stats Only)"]

    TQ <-->|JSON REST| SEC
    SSE_C <--|SSE| RTR
    RTR --> Engines
    BG --> Engines
    Engines --> APPDB
    PIPE & REC & INF <--> MLFDB
    MLFDB --> ART
    Engines --> ART
    DIA -.->|Optional — Zero PII| GEM
```

---

## 2. Responsibility Separation: SQLite vs MLflow

| Store | Location (gitignored) | Responsibilities |
| --- | --- | --- |
| **Application SQLite (`modelguard.db`)** | `backend/data/modelguard.db` | Models metadata, task types (`binary_classification`, `multiclass_classification`, `regression`), feature schemas, prediction logs (`production` vs `simulated_replay`), delayed ground-truth labels, drift runs & per-feature stats, reliability/fairness/SHAP runs, diagnoses, retraining job progress, deployment approvals & rollback events, alerts, generated reports, audit logs. Managed via **SQLAlchemy 2.0 + Alembic** (`WAL`, `foreign_keys=ON`). |
| **MLflow Backend SQLite (`mlflow.db`)** | `backend/data/mlflow.db` | Experiment tracking, run params/metrics/tags, Registered Model entities, immutable numeric version artifacts, and **active deployment pointers only** (`@champion`, `@challenger`). Does **not** rely on a single `@archived` alias for rollback history. |
| **Artifact Store** | `backend/data/mlruns/` & `backend/data/artifacts/` | Logged Scikit-learn pipelines with SHA-256 checksum manifests, immutable reference baseline distributions, sandboxed Evidently HTML reports, exported JSON/CSV/HTML audit reports. |

---

## 3. Benchmark Datasets (Verified Sources & Licensing)

| # | Dataset | Task Type | Source & Reproducibility | License | Fairness / Protected Attributes | Role in ModelGuard |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | **Default of Credit Card Clients** | Binary classification (`default` 0/1) | UCI ML Repository / OpenML ID `42477` (I. C. Yeh, 30,000 rows, 23 features). Pinned download + SHA-256 verification. | Creative Commons Attribution 4.0 International (**CC BY 4.0**) | `SEX`, `AGE` (derived `age_group` bucket) | Primary classification & financial risk monitoring benchmark |
| 2 | **Adult Census Income** | Binary classification (`income >50K`) | UCI ML Repository / OpenML ID `1590` (Barry Becker / 1994 Census, ~48,842 rows). Pinned download + SHA-256 verification. | Creative Commons Attribution 4.0 International (**CC BY 4.0**) | `sex`, `race`, `age_group` (intersectional slicing supported) | Secondary classification & **Fairlearn** fairness audit benchmark |
| 3 | **California Housing** | Regression (`MedHouseVal` in $100k) | `sklearn.datasets.fetch_california_housing` (Pace & Barry, 1997; StatLib / 1990 US Census, 20,640 rows, 8 numeric features). Pinned seed & snapshot. | StatLib public research data; scikit-learn loader under **BSD-3-Clause** | None by default (explicitly marks fairness as *Not Applicable — no protected attributes*) | End-to-end **regression** monitoring, residual drift, heteroscedasticity & recovery benchmark |

> Users can also onboard custom labeled CSV datasets for classification or regression via the Model Registry.

---

## 4. Eight Connected Modules & End-to-End Lineage

All modules read and write the same persistent entity graph:
`model_id → model_version_id → batch_id / prediction_id → drift_run_id / reliability_run_id / shap_run_id → diagnosis_id → retraining_job_id → deployment_event_id → report_id`

1. **Overview Dashboard** — Aggregated fleet health score (transparent weighted formula with pending-label re-normalization), active `@champion` versions, open alerts, traffic split (`production` vs `simulated_replay`), SLA latency, and deep links.
2. **Model Registry** — Train & register Scikit-learn pipelines (`LogisticRegression`, `RandomForest`, `HistGradientBoosting`, `Ridge`, `ExtraTrees`), inspect MLflow run ID, artifact SHA-256, schema hash, task type, split sizes, version diff, threshold controls (classification), approval-gated promotion, and rollback.
3. **Live Monitoring** — Single JSON prediction, CSV batch upload, delayed ground-truth label ingestion, and clearly flagged **Controlled Drift Replay** (configurable severity & reproducible seed from held-out `monitoring_pool`). Streams live events and p50/p95/p99 latency via SSE.
4. **Drift Detection** — Evidently `0.7+` `DataDriftPreset` + SciPy statistical tests (`KS`, `Chi-square`/`G-test`, `PSI`, normalized `Wasserstein`, `Jensen–Shannon`), BH-FDR `q-value` correction, minimum sample guardrails, unseen-category & missing-rate tracking. Explicitly separates **Data Drift**, **Prediction Drift**, **Performance Degradation**, and **Evidence of Concept Drift**.
5. **Model Reliability & Fairness** —
   - *Classification:* ROC-AUC, PR-AUC, F1, Precision/Recall, MCC, Brier, ECE calibration diagram, Confusion Matrix, interactive decision-threshold evaluator, worst-group slices, Wilson 95% CIs.
   - *Regression:* MAE, RMSE, R², MAPE/sMAPE (with zero-target guard), residual mean/std/skew, residual-vs-predicted heteroscedasticity bins, error quantile slices, bootstrap 95% CIs.
   - *Fairness (Fairlearn):* Evaluated **only** when suitable protected group attributes exist and subgroup `n >= 30` (otherwise flagged `NOT_APPLICABLE` or `LOW_SAMPLE_WARNING`).
   - *Explainability (SHAP):* Exact `TreeExplainer`/`LinearExplainer` global importances, local per-prediction waterfall explanations, additivity verification (`< 1e-4`), and SHAP importance rank drift (Spearman ρ).
6. **AI Diagnosis & Recommendations** — Always runs a deterministic evidence-linked rule engine (zero external dependency). When `GEMINI_API_KEY` is configured, enriches findings via `google-genai` (`gemini-2.5-flash`) using structured Pydantic `response_schema` and strictly aggregated, PII-free evidence packets. Supports one-click handoff to pre-fill Retraining parameters.
7. **Model Recovery & Retraining** — Background job runner with SSE stage progress (`Validate → Split → Train/CV → Calibrate/Check → Fairness Audit → Gate Check`). Evaluates **Champion vs Challenger** on the **exact same independent `locked_test_set`**. Supports drift-aware recency weighting, class weighting, calibration, and Fairlearn mitigation options (classification). Requires passing the promotion gate and explicit approval to move `@challenger → @champion`.
8. **Reports & Deployment History** — Downloadable JSON, formula-injection-safe CSV, and print-ready HTML reports (Model Health, Drift, Fairness, Executive Governance), chronological deployment/alias/rollback history with diff snapshots, and immutable audit trail.

---

## 5. Statistical Distinction Matrix

| Signal | What It Measures | Labels Required? | Interpretation Rule |
| --- | --- | --- | --- |
| **Data Drift** | Shift in input feature distribution `P(X)` vs frozen baseline | No | Warning only — **never** proof of model degradation by itself |
| **Prediction Drift** | Shift in predicted probabilities `P(p)` / classes or regression outputs `P(ŷ)` | No | Signals downstream decision impact; correlate with top SHAP features |
| **Performance Degradation** | Statistically meaningful drop in verified evaluation metrics vs baseline (with CIs) | **Yes** | Confirmed reliability impact; **possible evidence** (not proof) of concept drift — inspect slice mix, feature pipeline health, and label quality |
| **Possible Evidence of Concept Drift** | Persistent shift in input–target relationship `P(y\|X)` (e.g., rising residuals / error rate within stable slices or changing feature-error correlation) | **Yes** | Treated as **possible evidence**, never conclusive proof alone. Label noise, missingness spikes, upstream schema bugs, or under-sampled regions can produce similar shifts |

---

## 6. Security & Deployment Policy

- **Model Artifact Integrity:** Zero acceptance of uploaded `.pkl`/`.joblib` files. Only pipelines built inside ModelGuard and registered in MLflow are loaded, verified via SHA-256 checksum prior to deserialization.
- **Auth & Authorization:** `MODELGUARD_ADMIN_TOKEN` may be empty **only** when `MODELGUARD_ENV=development` and bound to localhost (`127.0.0.1` / `localhost` / `::1`). Startup fails fast if a non-development environment or non-loopback host lacks a configured strong token.
- **Privacy:** Only aggregated numeric summaries are sent to Gemini API; individual rows and PII never leave the machine.
- **Input/Export Hardening:** Bounded CSV upload sizes/rows, strict Pydantic v2 validation, formula-injection neutralization (`=`, `+`, `-`, `@`) on CSV exports, `Path.resolve()` containment checks on artifact downloads, sandboxed iframe + CSP for Evidently HTML reports, immutable `audit_logs`.

---

## 7. Data Leakage Prevention & Split Guarantees

1. **Pre-Split Deduplication:** Canonicalized row hashes detect and remove exact duplicate records **before** partitioning so identical rows cannot straddle splits.
2. **Entity-Level & Temporal Awareness:**
   - When a dataset provides an **entity/group identifier** (e.g., customer ID), split using `GroupShuffleSplit` / `StratifiedGroupKFold` so the same entity never appears in both training and evaluation sets.
   - When a dataset provides a **timestamp**, split strictly chronologically (older → train, newer → val/locked test/monitoring) so future data never leaks backward.
   - Stratified (classification) or quantile-binned (regression) seeded splits are used only when neither entity nor temporal structure applies.
3. **Strict Role Separation:**
   - `train_set` (60%) — fitting pipelines and models only.
   - `val_set` (15%) — model selection, hyperparameter tuning, calibration, and classification decision-threshold selection.
   - `locked_test_set` (10%) — **strictly reserved for final independent evaluation** and Champion-vs-Challenger gate checks; never used for tuning or model picking.
   - `monitoring_pool` (15%) — held-out unseen records exclusively for Live Monitoring ingestion and controlled drift replay.
4. **Pipeline Encapsulation:** All preprocessing (`SimpleImputer`, `StandardScaler`, `OneHotEncoder(handle_unknown="ignore")`) lives inside a single `sklearn.pipeline.Pipeline` fit strictly on training folds.
5. **No Post-Split Leakage in Retraining:** Retraining appends newly labeled monitoring data strictly with temporal ordering and never mixes `locked_test_set` into training.
6. **Immutable Rollback Lineage:** Full model version metadata and rollback records are persisted in append-only `model_versions` + `deployment_events` rows in `modelguard.db` (pointing to immutable numeric `mlflow_version` + verified SHA-256 checksum). Rollback never depends on a single mutable `@archived` alias.

---

## 8. Incremental Vertical-Slice Roadmap (Full-Stack Per Module)

Each phase delivers and verifies **both backend APIs and the corresponding React UI** together (end-to-end integration), avoiding deferred frontend integration:

| Phase | Vertical Slice (Backend + Frontend Delivered Together) |
| --- | --- |
| **Phase 0** | Repo, isolated Python 3.12 & Vite/TS envs, docs, ML runtime check, live FE↔BE connectivity verification |
| **Phase 1** | DB/Alembic + MLflow registry + 3 benchmarks + leakage-free splits + **App Shell & Model Registry UI** |
| **Phase 2** | Prediction/CSV/label/replay APIs + SSE stream + **Live Monitoring UI** |
| **Phase 3** | Evidently 0.7 + SciPy + BH-FDR drift engine + **Drift Detection UI** |
| **Phase 4** | Classification/regression reliability, Fairlearn, SHAP + **Model Reliability & Fairness UI** |
| **Phase 5** | Deterministic/Gemini diagnosis + async retraining/gate + **AI Diagnosis UI** & **Recovery/Retraining UI** |
| **Phase 6** | Reports/history/audit + security hardening + **Reports & Deployment History UI** + **Overview Dashboard UI** |
| **Phase 7** | Full E2E QA, visual verification, performance checks, docs polish & optional Docker |

---

## 9. Key Architectural Decision Log (ADR)

| ID | Decision | Rationale |
| --- | --- | --- |
| **ADR-001** | Isolate backend in `backend/.venv` using Python **3.12.9** | System default `python3` is 3.13.9 (`pandas 3.0` / `sklearn 1.9`), which risks breaking `evidently`, `mlflow`, `fairlearn`, and `shap`. |
| **ADR-002** | Separate `modelguard.db` and `mlflow.db` (SQLite WAL) | Keeps operational Alembic migrations cleanly isolated from MLflow internal schema migrations while supporting MLflow 3 Model Registry. |
| **ADR-003** | Active MLflow pointers (`@champion`, `@challenger`) + immutable history in `modelguard.db` | Stages are deprecated in MLflow 3, and a single `@archived` alias cannot hold multi-version history. Append-only `model_versions` + `deployment_events` provide reliable rollback to any verified `mlflow_version`. |
| **ADR-004** | Use Evidently `0.7+` modern API (`Report`, `Dataset`, `DataDefinition`) | Avoids removed legacy `ColumnMapping` / `metric_preset` APIs. |
| **ADR-005** | Use official `google-genai` SDK (optional) + deterministic engine | Replaces deprecated `google-generativeai`; guarantees full functionality without external API credentials or fabricated LLM text. |
| **ADR-006** | First-class Classification + Regression support | Verified via Credit Default, Adult Income (fairness), and California Housing (regression) benchmarks. |
| **ADR-007** | Keep global Node `v26.3.0` untouched | Verified Vite 6.4.6 / TypeScript 5.9.3 / Tailwind 3.4.19 compatibility with zero vulnerabilities after patching `zod`. |
| **ADR-008** | Vertical-slice (FE + BE per module) delivery | Catches API/UX contract mismatches early and keeps every phase end-to-end verifiable. |
| **ADR-009** | Strict split hygiene: dedup + entity/temporal splits + locked test isolation | Prevents data leakage and ensures Champion vs Challenger comparisons remain unbiased. |
| **ADR-010** | MLflow 3.18+ `skops` safe serialization with explicit trusted-type allowlist | Verified across all 8 ModelGuard algorithms (`numpy.dtype`, `sklearn.tree._tree.Tree`, `sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor`), paired with SHA-256 directory manifests verified **before** deserialization. Zero pickle fallback. |
| **ADR-011** | `certifi` CA bundle for macOS Framework Python OpenML downloads | Ensures strict TLS verification remains enabled when downloading verified benchmark datasets on macOS without modifying global system certificates. |
| **ADR-012** | 3-way traffic tagging (`production`, `benchmark_replay`, `simulated_drift`) & synthetic-label blocking | Unmodified `monitoring_pool` replays preserve real-world feature/label pairing; synthetic drift transforms are physically bounded and strictly prohibited from attaching unchanged historical labels as verified outcomes. |
| **ADR-013** | Authoritative SciPy + BH-FDR + Effect-Size drift engine with Evidently 0.7 reconciliation | Prevents p-value-only false positives and multi-testing storms; Evidently HTML runs as a sandboxed diagnostic cross-check (`sandbox="allow-scripts"`, no `allow-same-origin`) with explicit `reconciliation_note` (incl. feature-level disagreements). Constant columns are excluded from Evidently to avoid internal divide-by-zero warnings while retained as `not_applicable` in our engine. |
| **ADR-014** | Dynamic SHAP with one-hot feature aggregation & explicit output scale | Selects `TreeExplainer` (RF/ET/HistGB) or `LinearExplainer` (Logistic/Ridge) dynamically, maps transformed OHE columns back to parent feature names, reports exact `output_scale` (`probability`/`log_odds`/`predicted_value`), and verifies additivity. |
| **ADR-015** | Deterministic-first AI diagnosis with strict evidence-citation & privacy guardrails | `services/diagnosis.py` synthesizes cross-module findings deterministically (never recommending retraining from drift alone; excluding non-synthetic fairness audits from `simulated_drift` diagnoses). Optional Gemini enrichment sends only aggregated, PII-free summaries (omitting `n < 30` small-group counts), enforces Pydantic schema & allowlisted `evidence_id` validation, and falls back transparently (`gemini_fallback`) on invalid/timed-out/hallucinated responses. |
| **ADR-016** | Fresh holdout guarding, safe `skops` Platt calibration, MLflow↔SQLite compensation & verified resolution | Recovery jobs strictly exclude `simulated_drift` labels, prefer a fresh held-out window (`>= 80` verified rows) and audit `locked_test_set` reuse in `holdout_evaluations`. Adds `sklearn.calibration.{_CalibratedClassifier,_SigmoidCalibration}` to `AUDITED_SKOPS_TRUSTED_TYPES`. Promotion enforces optimistic concurrency (`409`), compensates MLflow alias changes if SQLite commit fails, and distinguishes `verified_resolution` from `manual_acknowledged`. |
| **ADR-017** | Hardened promotion gating, categorical fleet health & immutable sanitized reports | Registry `promote` blocks bypassing Recovery gates (`409 GATE_APPROVAL_REQUIRED`). Holdout reuse beyond 3 evaluations on `locked_test_set` is blocked unless explicitly overridden. Overview uses categorical statuses with explicit evidence coverage rather than opaque numeric scores. Reports store SHA-256 checksums, neutralize CSV formulas and HTML XSS (`html.escape` + CSP `default-src 'none'`), and enforce `resolve_safe_path` containment. |
| **ADR-018** | Strict non-independent holdout flagging, Q&A auth guard, route code-splitting & honest audit wording | Any repeated `locked_test_set` evaluation (`eval #2+`) fails the `independent_evaluation` gate check so reused holdouts cannot pass as independent evidence. `POST /diagnoses/{id}/ask` enforces `require_admin_access`. UI accurately labels `audit_logs` as append-only (not cryptographic WORM). Route-level `React.lazy` cuts initial JS entry bundle by 62.7% (`941.5 → 350.9 kB`). |
| **ADR-019** | Static-review hardening: centralized deployment guard, hash-tracked holdouts, immutable drift parquets & sensitive-read auth | `enforce_deployment_eligibility` governs both promotion & rollback (blocks unapproved/rejected/never-deployed candidates). `0008_phase8_audit_fixes` tracks exact `train_hashes_json` & `member_hashes_json` preventing overlap/reuse; `_verified_monitoring_df` deduplicates by `input_hash`. Multiclass recovery blocked explicitly (`400`). Version-specific reference parquets saved for Drift Detection. `insufficient_evidence` fails fairness gates; promotion resolves only `evaluate_retraining`. Sensitive reads, downloads, audit logs, and Evidently HTML enforce `require_admin_access` (frontend uses header-authenticated `fetch` + Blob/`srcDoc`). Nginx sets `client_max_body_size 25m` & `SAMEORIGIN`. |
