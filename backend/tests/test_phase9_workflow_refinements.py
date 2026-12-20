"""Dedicated regression tests for post-v1.0.0 workflow, status & guidance refinements."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy.orm import sessionmaker

from app.core.config import Settings
from app.db.session import Base, build_engine
from app.services.datasets import ingest_dataframe_as_dataset
from app.services.diagnosis import run_diagnosis
from app.services.drift import run_drift_check
from app.services.ml_pipeline import train_and_register_model
from app.services.monitoring import run_controlled_replay
from app.services.reliability import run_reliability_and_fairness
from app.services.reports import (
    build_fleet_overview,
    build_report_snapshot,
    render_report_csv,
    render_report_html,
)
from app.services.retraining import assess_recovery_eligibility, create_retraining_job


def _setup_fresh_model(tmp_path: Path):
    cfg = Settings(
        _env_file=None,
        modelguard_env="development",
        modelguard_host="127.0.0.1",
        modelguard_db_url=f"sqlite:///{(tmp_path / 'mg_refinements.db').as_posix()}",
        modelguard_mlflow_tracking_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
        modelguard_mlflow_artifact_root=str(tmp_path / "mlruns"),
        modelguard_artifacts_dir=str(tmp_path / "artifacts"),
        modelguard_raw_data_dir=str(tmp_path / "raw"),
        gemini_api_key="",
        gemini_model="gemini-2.5-flash",
    )
    engine = build_engine(cfg.modelguard_db_url)
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine)

    rng = np.random.default_rng(77)
    n = 420
    x1 = rng.normal(0.0, 1.0, n)
    x2 = rng.normal(5.0, 2.0, n)
    logits = 1.6 * x1 - 0.5 * (x2 - 5.0)
    y = (1.0 / (1.0 + np.exp(-logits)) > 0.5).astype(int)
    df = pd.DataFrame({"x1": x1, "x2": x2, "target": y})

    with SessionLocal() as db:
        ds = ingest_dataframe_as_dataset(
            db,
            df=df,
            name="Refinement Binary Dataset",
            source_type="uploaded_csv",
            source_reference="unit-test",
            license_name="MIT",
            task_type="binary_classification",
            target_column="target",
            sensitive_columns=[],
            settings=cfg,
        )
        model, ver = train_and_register_model(
            db,
            dataset_id=ds.id,
            model_name="Refinement Baseline",
            algorithm="logistic_regression",
            random_seed=42,
            auto_promote_first=True,
            settings=cfg,
        )
        return cfg, engine, SessionLocal, model.id, ver.id


def test_unmonitored_model_is_never_healthy_across_modules(tmp_path: Path) -> None:
    cfg, engine, SessionLocal, model_id, version_id = _setup_fresh_model(tmp_path)
    try:
        with SessionLocal() as db:
            # 1. Overview immediately after registration -> insufficient_evidence + Start Monitoring
            ov_empty = build_fleet_overview(db)
            assert ov_empty["insufficient_evidence_count"] == 1
            card = ov_empty["models"][0]
            assert card["fleet_status"] == "insufficient_evidence"
            assert card["evidence_coverage"] == "0/4"
            assert card["next_action"] == {"label": "Start Monitoring", "route": "/monitoring"}
            assert {"monitoring", "drift", "labels", "reliability", "diagnosis"}.issubset(
                set(card["missing_prerequisites"])
            )

            # 2. Diagnosis on zero-monitoring model -> Insufficient Evidence — Monitoring Required
            diag = run_diagnosis(db, model_id=model_id, source_type="all", settings=cfg)
            assert diag.overall_status == "insufficient_evidence"
            assert "Insufficient Evidence — Monitoring Required" in diag.summary
            kinds = {f["kind"] for f in json.loads(diag.findings_json)}
            assert {
                "insufficient_monitoring",
                "missing_drift_analysis",
                "pending_labels",
                "missing_reliability_audit",
            }.issubset(kinds)

            # 3. Overview propagates insufficient_evidence status from diagnosis
            ov_after = build_fleet_overview(db)
            assert ov_after["models"][0]["fleet_status"] == "insufficient_evidence"
            assert ov_after["insufficient_evidence_count"] == 1

            # 4. Reports clearly identify unavailable evidence & never confirm healthy
            snap = build_report_snapshot(db, model_id=model_id, model_version_id=version_id)
            assert snap["health_determination"] == "unverified_insufficient_evidence"
            assert "monitoring" in snap["evidence_coverage"]["unavailable_modules"]
            assert "drift" in snap["evidence_coverage"]["unavailable_modules"]
            html_doc = render_report_html(snap)
            assert "Incomplete Report" in html_doc
            assert "Unverified insufficient evidence" in html_doc
            csv_doc = render_report_csv(snap)
            assert "health_determination,unverified_insufficient_evidence" in csv_doc
            assert "unavailable_modules" in csv_doc

            # 5. Recovery clearly distinguishes production block vs experimental benchmark
            prod_elig = assess_recovery_eligibility(
                db, model_id=model_id, diagnosis_id=diag.id, run_source="production_recovery"
            )
            assert prod_elig["recovery_mode"] == "blocked"
            assert prod_elig["evidence_sufficient_for_recovery"] is False
            assert prod_elig["retraining_allowed"] is False

            blocked_job = create_retraining_job(
                db,
                model_id=model_id,
                config={"algorithm": "logistic_regression"},
                source_diagnosis_id=diag.id,
                run_source="production_recovery",
                settings=cfg,
            )
            assert blocked_job.status == "blocked"
            assert blocked_job.blocked_reason

            bench_elig = assess_recovery_eligibility(
                db, model_id=model_id, diagnosis_id=diag.id, run_source="benchmark_recovery"
            )
            assert bench_elig["recovery_mode"] == "experimental_benchmark"
            assert bench_elig["evidence_sufficient_for_recovery"] is False
            assert "experimental" in bench_elig["retraining_rationale"].lower()

            # 6. Stepping through monitoring -> drift -> reliability -> diagnosis advances guidance
            run_controlled_replay(
                db,
                model_id=model_id,
                sample_size=60,
                severity="none",
                shift_types=[],
                attach_benchmark_labels=True,
                random_seed=19,
                settings=cfg,
            )
            ov_mon = build_fleet_overview(db)
            assert ov_mon["models"][0]["next_action"] == {
                "label": "Run Drift Check",
                "route": "/drift",
            }

            run_drift_check(
                db,
                model_id=model_id,
                model_version_id=version_id,
                source_type="benchmark_replay",
                settings=cfg,
            )
            ov_dr = build_fleet_overview(db)
            assert ov_dr["models"][0]["next_action"] == {
                "label": "Run Reliability",
                "route": "/reliability",
            }

            run_reliability_and_fairness(
                db,
                model_id=model_id,
                model_version_id=version_id,
                source_type="benchmark_replay",
                settings=cfg,
            )
            diag_complete = run_diagnosis(
                db, model_id=model_id, source_type="benchmark_replay", settings=cfg
            )
            assert diag_complete.overall_status != "insufficient_evidence"
    finally:
        engine.dispose()
