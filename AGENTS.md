# AGENTS.md — ModelGuard Engineering Rules & Context

This document governs AI agents and contributors working in `the ModelGuard project root`.

## Core Principles

1. **Real ML Only — Zero Fabricated Metrics**
   - Every KPI, chart value, p-value, drift score, fairness ratio, SHAP value, and health score MUST be computed from real stored data and real model inference.
   - Never hardcode, mock, or simulate metrics and present them as real production results.
   - Never compute supervised performance metrics (Accuracy, F1, ROC-AUC, PR-AUC, RMSE, MAE, R², Equalized Odds) when verified ground-truth labels are missing. Display `Pending Labels` instead.
   - Clearly label simulated traffic (`source_type = "simulated_replay"`) separately from actual traffic (`source_type = "production"`).

2. **Statistical & ML Rigor**
   - Support **both classification and regression** across ingestion, monitoring, drift detection, reliability, SHAP, diagnosis, retraining, evaluation gates, and reports.
   - Never treat data drift alone as proof of model degradation.
   - Always distinguish four separate signals:
     1. **Data drift** (input covariate shift `P(X)`)
     2. **Prediction drift** (output shift `P(ŷ)` or `P(p)`)
     3. **Performance degradation** (verified metric drop against baseline using ground-truth labels)
     4. **Possible evidence of concept drift** (persistent shift in `P(y|X)` or residual/error structure once labels arrive — treated as *possible evidence* requiring investigation, never conclusive proof on its own, as label noise, pipeline bugs, or under-trained regions can produce similar signals)
   - Report both **statistical significance** (with Benjamini–Hochberg FDR adjustment across features) and **effect size** (PSI, normalized Wasserstein, JS divergence).
   - Enforce minimum sample guardrails (`n < 30` → `INSUFFICIENT_SAMPLE`, warning at `n < 100`).
   - Evaluate fairness **only** when suitable protected group attributes exist, the task supports the metric, and subgroup sample sizes meet minimum thresholds.

3. **Data Leakage Prevention**
   - Deduplicate exact/canonicalized records **before** splitting; support entity-level grouping (`GroupShuffleSplit` / `StratifiedGroupKFold`) when an entity key exists and strict chronological splits when a timestamp column exists.
   - Partition datasets immediately into immutable `train_set`, `val_set`, `locked_test_set`, and `monitoring_pool`.
   - Use **`train_set` and `val_set` exclusively** for model selection, hyperparameter tuning, calibration, and threshold selection. Reserve `locked_test_set` strictly for **final independent evaluation** and Champion-vs-Challenger gate checks.
   - Fit all imputers, scalers, encoders, and feature selectors strictly inside `sklearn.pipeline.Pipeline` / `ColumnTransformer` on training folds only.
   - Never silently feed `locked_test_set` back into training or retraining.

4. **Immutable Model Version History & Rollback**
   - Never rely on a single mutable `@archived` MLflow alias for history or rollback. Use MLflow `@champion` and `@challenger` strictly as active deployment pointers, while maintaining **complete immutable version history and append-only rollback lineage** in `modelguard.db` (`model_versions` + `deployment_events` keyed by exact `mlflow_version` and verified SHA-256 artifact checksum).

5. **Vertical-Slice Full-Stack Delivery**
   - Build and verify **both backend and frontend** of each module together with incremental end-to-end integration. Do not postpone frontend implementation until a final standalone phase.

4. **Security & Environment Boundaries**
   - **Never** modify files outside `the ModelGuard project root` or install global system packages without explicit user approval.
   - **Never** accept or deserialize untrusted uploaded `.pkl`, `.joblib`, or arbitrary executable model artifacts. Load models exclusively from ModelGuard's controlled MLflow registry after SHA-256 checksum verification.
   - Keep `GEMINI_API_KEY` and `MODELGUARD_ADMIN_TOKEN` strictly in `.env` (gitignored). Never expose secrets to the frontend, logs, or commits.
   - Transmit **only aggregated summary statistics** (never raw customer rows or PII) to the Gemini API.
   - `MODELGUARD_ADMIN_TOKEN` may be left unset **only** when `MODELGUARD_ENV=development` and bound to localhost (`127.0.0.1` / `localhost`). Non-local or non-development deployments **must** enforce authentication and authorization.

5. **Environment Conventions**
   - Backend Python venv: `backend/.venv` built from **Python 3.12.9** (`/Library/Frameworks/Python.framework/Versions/3.12/bin/python3`). Do **not** use system default Python 3.13 (`pandas 3.0` / `scikit-learn 1.9`).
   - Maintain reproducible lock files: `backend/requirements.lock` and `frontend/package-lock.json`.
   - API conventions: Evidently `0.7+` (`Report`, `Dataset`, `DataDefinition`, `DataDriftPreset`), MLflow `3.x` (SQLite backend store + active aliases `@champion`/`@challenger` + immutable version history in `modelguard.db`), Gemini (`google-genai` SDK, never deprecated `google-generativeai`).

6. **Documentation Maintenance**
   - Keep `PROJECT_STATUS.md`, `ARCHITECTURE.md`, and `README.md` updated at the end of every phase with completed work, architectural decisions, exact test results, known limitations, and pending tasks.
   - Follow phase-gate approvals strictly — do not begin the next phase until approved by the user.

## Architecture Quick Map

- `backend/app/core/` — Settings, security, auth guard, rate limiting, health scoring, error handling
- `backend/app/db/` — SQLAlchemy 2.0 WAL engine, ORM models, session management
- `backend/app/schemas/` — Strict Pydantic v2 request/response contracts
- `backend/app/services/` — Real ML, MLflow, drift, reliability, fairness, SHAP, diagnosis, retraining, reporting engines
- `backend/app/routers/` — FastAPI REST & SSE endpoints (`/api/v1`)
- `backend/tests/` — Unit, statistical correctness, leakage, security, and E2E integration tests
- `frontend/src/` — React + TypeScript + Tailwind CSS UI (Navy, Purple & White theme)
