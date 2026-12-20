"""Phase 6 tests: Recovery eligibility, retraining, skops calibration, gates & concurrency."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import inspect
from sqlalchemy.orm import sessionmaker

from alembic import command
from app.core.config import Settings, get_settings
from app.core.errors import AppError
from app.db.models import (
    DiagnosisRecord,
    HoldoutEvaluationRecord,
    ModelRecord,
    ModelVersionRecord,
    RecommendationRecord,
    RetrainingJobRecord,
    _utc_now_iso,
)
from app.db.session import Base, build_engine, get_db
from app.main import app
from app.services.datasets import ingest_dataframe_as_dataset
from app.services.diagnosis import update_recommendation_status
from app.services.ml_pipeline import promote_or_rollback_version, train_and_register_model
from app.services.monitoring import run_controlled_replay
from app.services.registry import MLflowRegistryService
from app.services.retraining import (
    approve_and_promote_job,
    assess_recovery_eligibility,
    cancel_retraining_job,
    create_retraining_job,
    execute_retraining_job,
    recover_interrupted_jobs_on_startup,
    reject_candidate_job,
)


def _cfg(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        modelguard_env="development",
        modelguard_host="127.0.0.1",
        modelguard_db_url=f"sqlite:///{(tmp_path / 'modelguard.db').as_posix()}",
        modelguard_mlflow_tracking_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
        modelguard_mlflow_artifact_root=str(tmp_path / "mlruns"),
        modelguard_artifacts_dir=str(tmp_path / "artifacts"),
        modelguard_raw_data_dir=str(tmp_path / "raw"),
    )


def _cls_df(n: int = 800) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    x1 = rng.normal(0, 1, size=n)
    x2 = rng.normal(0, 1, size=n)
    g = rng.choice(["A", "B"], size=n, p=[0.5, 0.5])
    logit = 1.6 * x1 - 1.1 * x2 + (g == "A") * 0.4 + 0.8 * x1 * x2
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return pd.DataFrame({"x1": x1, "x2": x2, "group": g, "target": y})


def _reg_df(n: int = 600) -> pd.DataFrame:
    rng = np.random.default_rng(19)
    x1 = rng.normal(0, 1, size=n)
    x2 = rng.normal(0, 1, size=n)
    y = 3.0 * np.sin(x1) + 2.0 * (x2**2) + rng.normal(0, 0.35, size=n)
    return pd.DataFrame({"x1": x1, "x2": x2, "target": y})


def test_alembic_phase6_migration_cycle(tmp_path: Path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'mig6.db').as_posix()}"
    backend_root = Path(__file__).resolve().parents[1]
    alembic_cfg = Config(str(backend_root / "alembic.ini"))
    alembic_cfg.set_main_option("script_location", str(backend_root / "alembic"))
    alembic_cfg.set_main_option("sqlalchemy.url", db_url)

    command.upgrade(alembic_cfg, "head")
    eng = build_engine(db_url)
    tables = set(inspect(eng).get_table_names())
    assert {"retraining_jobs", "holdout_evaluations"}.issubset(tables)
    rec_cols = {c["name"] for c in inspect(eng).get_columns("recommendations")}
    assert {"resolution_type", "verification_evidence_json"}.issubset(rec_cols)
    eng.dispose()

    command.downgrade(alembic_cfg, "0005_phase5_diagnosis")
    eng2 = build_engine(db_url)
    assert "retraining_jobs" not in set(inspect(eng2).get_table_names())
    assert "diagnoses" in set(inspect(eng2).get_table_names())
    eng2.dispose()

    command.upgrade(alembic_cfg, "head")


def test_eligibility_blocks_synthetic_only_and_handles_duplicate_cancel_restart(
    tmp_path: Path,
) -> None:
    cfg = _cfg(tmp_path)
    eng = build_engine(cfg.modelguard_db_url)
    Base.metadata.create_all(bind=eng)
    SessionLocal = sessionmaker(bind=eng)
    try:
        with SessionLocal() as db:
            ds = ingest_dataframe_as_dataset(
                db,
                df=_cls_df(500),
                name="Elig Cls",
                source_type="uploaded_csv",
                source_reference="test",
                license_name="MIT",
                task_type="binary_classification",
                target_column="target",
                sensitive_columns=["group"],
                settings=cfg,
            )
            model, v1 = train_and_register_model(
                db,
                dataset_id=ds.id,
                model_name="Elig Model",
                algorithm="logistic_regression",
                settings=cfg,
            )
            # Only simulated_drift traffic (no verified labels!)
            run_controlled_replay(
                db,
                model_id=model.id,
                sample_size=40,
                severity="moderate",
                shift_types=["numeric_shift"],
                attach_benchmark_labels=False,
                random_seed=7,
                settings=cfg,
            )
            elig = assess_recovery_eligibility(db, model_id=model.id)
            assert elig["verified_recent_labels_count"] == 0
            assert elig["synthetic_rows_excluded_count"] == 40
            assert elig["fresh_holdout_available"] is False

            # Explicit require_recent_labels -> blocked!
            blocked = create_retraining_job(
                db,
                model_id=model.id,
                config={"use_recent_verified_labels": True, "require_recent_labels": True},
                actor="pytest",
                settings=cfg,
            )
            assert blocked.status == "blocked"
            assert blocked.gate_decision == "blocked"
            assert "simulated_drift excluded" in (blocked.blocked_reason or "") or (
                "simulated_drift rows excluded" in (blocked.blocked_reason or "")
            )

            # Duplicate active job prevention + queued cancel
            queued = create_retraining_job(
                db,
                model_id=model.id,
                config={"use_recent_verified_labels": False},
                actor="pytest",
                settings=cfg,
            )
            assert queued.status == "queued"
            with pytest.raises(AppError) as exc:
                create_retraining_job(
                    db,
                    model_id=model.id,
                    config={"use_recent_verified_labels": False},
                    actor="pytest",
                    settings=cfg,
                )
            assert exc.value.code == "JOB_ALREADY_RUNNING"

            cancelled = cancel_retraining_job(db, job_id=queued.id, actor="pytest")
            assert cancelled.status == "cancelled"

            # Simulated orphaned running job -> startup restart recovery marks failed
            orphan = create_retraining_job(
                db,
                model_id=model.id,
                config={"use_recent_verified_labels": False},
                actor="pytest",
                settings=cfg,
            )
            orphan.status = "running"
            db.commit()
            recovered_n = recover_interrupted_jobs_on_startup(db)
            assert recovered_n == 1
            db.refresh(orphan)
            assert orphan.status == "failed"
            assert "restart" in (orphan.error_message or "").lower()
            assert model.active_version_id == v1.id
    finally:
        eng.dispose()


def test_classification_recovery_fresh_holdout_calibration_approval_concurrency_and_rollback(
    tmp_path: Path,
) -> None:
    cfg = _cfg(tmp_path)
    eng = build_engine(cfg.modelguard_db_url)
    Base.metadata.create_all(bind=eng)
    SessionLocal = sessionmaker(bind=eng)
    try:
        with SessionLocal() as db:
            ds = ingest_dataframe_as_dataset(
                db,
                df=_cls_df(1600),
                name="Cls Recovery",
                source_type="uploaded_csv",
                source_reference="test",
                license_name="MIT",
                task_type="binary_classification",
                target_column="target",
                sensitive_columns=["group"],
                settings=cfg,
            )
            model, v1 = train_and_register_model(
                db,
                dataset_id=ds.id,
                model_name="Cls Recovery Model",
                algorithm="logistic_regression",
                settings=cfg,
            )
            # Replay 240 verified benchmark rows so fresh_holdout (n=84) has >=30/subgroup!
            run_controlled_replay(
                db,
                model_id=model.id,
                sample_size=240,
                severity="none",
                shift_types=[],
                attach_benchmark_labels=True,
                random_seed=21,
                settings=cfg,
            )

            # Seed diagnosis + recommendation to verify verified_resolution vs manual_acknowledged
            diag = DiagnosisRecord(
                model_id=model.id,
                model_version_id=v1.id,
                version_number=v1.version_number,
                source_type="benchmark_replay",
                window_label="all",
                source_mode="deterministic_only",
                overall_status="action_required",
                summary="Test degradation",
                findings_json="[]",
                contradictions_json="[]",
                stale_warnings_json="[]",
                evidence_packet_json="{}",
                recovery_handoff_json=json.dumps({"retraining_recommended": True}),
                actor="pytest",
                created_at=_utc_now_iso(),
            )
            db.add(diag)
            db.flush()
            rec_tech = RecommendationRecord(
                diagnosis_id=diag.id,
                model_id=model.id,
                priority=1,
                category="evaluate_retraining",
                action_title="Evaluate candidate retraining",
                purpose="Recover performance",
                evidence_strength="strong",
                evidence_ids_json="[]",
                target_route="/retraining",
                status="ready_for_action",
            )
            rec_manual = RecommendationRecord(
                diagnosis_id=diag.id,
                model_id=model.id,
                priority=2,
                category="continue_monitoring",
                action_title="Manual check",
                purpose="Human review",
                evidence_strength="low",
                evidence_ids_json="[]",
                target_route="/monitoring",
                status="new",
            )
            db.add_all([rec_tech, rec_manual])
            db.commit()

            # Manual resolution must be tagged manual_acknowledged
            updated_manual = update_recommendation_status(
                db,
                recommendation_id=rec_manual.id,
                new_status="resolved",
                verification_note="Checked manually on dashboard.",
                actor="pytest",
            )
            assert updated_manual.resolution_type == "manual_acknowledged"

            # Stronger nonlinear model + sigmoid calibration + fairness reweighting!
            job = create_retraining_job(
                db,
                model_id=model.id,
                source_diagnosis_id=diag.id,
                run_source="benchmark_recovery",
                config={
                    "algorithm": "random_forest_clf",
                    "use_recent_verified_labels": True,
                    "recency_weighting": True,
                    "class_weighting": True,
                    "probability_calibration": True,
                    "threshold_optimization": True,
                    "fairness_mitigation": True,
                    "eval_window_mode": "auto",
                    "min_improvement_delta": 0.002,
                    "random_seed": 42,
                },
                actor="pytest",
                settings=cfg,
            )
            job = execute_retraining_job(db, job.id, settings=cfg)
            assert job.status == "completed", job.error_message
            assert job.evaluation_split_name == "fresh_holdout"
            assert job.verified_labels_used_count > 0
            assert job.candidate_version_id is not None

            # Verify skops calibrated artifact integrity + reference baseline exist
            cand = (
                db.query(ModelVersionRecord)
                .filter(ModelVersionRecord.id == job.candidate_version_id)
                .first()
            )
            assert cand is not None
            assert Path(cand.reference_stats_path).is_file()
            reg = MLflowRegistryService(cfg)
            verified = reg.verify_and_load_model(
                artifact_path=cand.artifact_path,
                expected_sha256=cand.artifact_sha256,
                trusted_types=json.loads(cand.skops_trusted_types_json),
            )
            assert verified["valid"] is True

            # Verify never auto-promoted
            db.refresh(model)
            assert model.active_version_id == v1.id
            assert job.gate_decision == "candidate_eligible"

            # Simulate MLflow alias compensation when SQLite commit throws
            orig_commit = db.commit
            with patch.object(db, "commit", side_effect=RuntimeError("db fail")):
                with pytest.raises(RuntimeError, match="db fail"):
                    approve_and_promote_job(
                        db,
                        job_id=job.id,
                        note="should rollback alias",
                        actor="pytest",
                        settings=cfg,
                    )
            assert reg.get_champion_alias_version(v1.mlflow_model_name) == v1.mlflow_version
            assert orig_commit is not None

            # Real promotion succeeds & resolves technical rec as verified_resolution
            promoted_job, event = approve_and_promote_job(
                db, job_id=job.id, note="Approved after gate pass.", actor="pytest", settings=cfg
            )
            assert promoted_job.approval_status == "approved"
            assert event.event_type == "recovery_promote"
            db.refresh(model)
            assert model.active_version_id == cand.id
            db.refresh(rec_tech)
            assert rec_tech.status == "resolved"
            assert rec_tech.resolution_type == "verified_resolution"
            assert "retraining_gate" in rec_tech.verification_evidence_json

            # Safe rollback back to v1
            _m, rb_ver, rb_evt = promote_or_rollback_version(
                db,
                model_id=model.id,
                target_version_id=v1.id,
                event_type="rollback",
                reason="Verified rollback test",
                actor="pytest",
                settings=cfg,
            )
            assert rb_ver.id == v1.id
            assert rb_evt.event_type == "rollback"
            assert db.query(HoldoutEvaluationRecord).count() == 1
    finally:
        eng.dispose()


def test_regression_recovery_rejection_and_concurrency_guard(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    eng = build_engine(cfg.modelguard_db_url)
    Base.metadata.create_all(bind=eng)
    SessionLocal = sessionmaker(bind=eng)
    try:
        with SessionLocal() as db:
            ds = ingest_dataframe_as_dataset(
                db,
                df=_reg_df(600),
                name="Reg Recovery",
                source_type="uploaded_csv",
                source_reference="test",
                license_name="MIT",
                task_type="regression",
                target_column="target",
                settings=cfg,
            )
            model, v1 = train_and_register_model(
                db,
                dataset_id=ds.id,
                model_name="Reg Recovery Model",
                algorithm="ridge",
                settings=cfg,
            )

            # 1. Strong nonlinear HistGB beats linear Ridge on locked_test_set
            j1 = create_retraining_job(
                db,
                model_id=model.id,
                run_source="benchmark_recovery",
                config={
                    "algorithm": "hist_gradient_boosting_reg",
                    "use_recent_verified_labels": False,
                    "hyperparam_tuning": True,
                    "eval_window_mode": "locked_test_only",
                    "random_seed": 42,
                },
                actor="pytest",
                settings=cfg,
            )
            j1 = execute_retraining_job(db, j1.id, settings=cfg)
            assert j1.status == "completed"
            assert j1.gate_decision == "candidate_eligible"
            assert j1.holdout_eval_count == 1

            # 2. Second locked_test_set eval triggers holdout_reuse_warning & worse model retained
            j2 = create_retraining_job(
                db,
                model_id=model.id,
                run_source="benchmark_recovery",
                config={
                    "algorithm": "ridge",
                    "use_recent_verified_labels": False,
                    "eval_window_mode": "locked_test_only",
                    "random_seed": 99,
                },
                actor="pytest",
                settings=cfg,
            )
            j2 = execute_retraining_job(db, j2.id, settings=cfg)
            assert j2.status == "completed"
            assert j2.gate_decision == "retain_champion"
            assert j2.holdout_eval_count == 2
            assert json.loads(j2.comparison_json)["holdout_reuse_warning"] is True

            # Reject j2 explicitly
            j2_rej = reject_candidate_job(
                db, job_id=j2.id, note="Did not beat champion.", actor="pytest"
            )
            assert j2_rej.approval_status == "rejected"

            # 3. Concurrent promotion conflict when champion moved before approving j1
            cand_alt = (
                db.query(ModelVersionRecord)
                .filter(ModelVersionRecord.id == j1.candidate_version_id)
                .first()
            )
            assert cand_alt is not None
            promote_or_rollback_version(
                db,
                model_id=model.id,
                target_version_id=cand_alt.id,
                event_type="promote",
                reason="Concurrent admin promoted first",
                actor="other-admin",
                settings=cfg,
                approved_via_gate=True,
            )
            with pytest.raises(AppError) as exc:
                approve_and_promote_job(
                    db, job_id=j1.id, note="stale approval", actor="pytest", settings=cfg
                )
            assert exc.value.code == "CONCURRENT_PROMOTION_CONFLICT"
            assert db.query(RetrainingJobRecord).filter(RetrainingJobRecord.id == j1.id).first()
            active_after = (
                db.query(ModelRecord).filter(ModelRecord.id == model.id).first().active_version_id
            )
            assert active_after == cand_alt.id
    finally:
        eng.dispose()


def test_retraining_rest_api_roundtrip(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    eng = build_engine(cfg.modelguard_db_url)
    Base.metadata.create_all(bind=eng)
    SessionLocal = sessionmaker(bind=eng)
    with SessionLocal() as db:
        ds = ingest_dataframe_as_dataset(
            db,
            df=_reg_df(400),
            name="API Reg",
            source_type="uploaded_csv",
            source_reference="test",
            license_name="MIT",
            task_type="regression",
            target_column="target",
            settings=cfg,
        )
        model, _v1 = train_and_register_model(
            db,
            dataset_id=ds.id,
            model_name="API Reg Model",
            algorithm="ridge",
            settings=cfg,
        )
        model_id = model.id

    app.dependency_overrides[get_settings] = lambda: cfg

    def _override_db():
        with SessionLocal() as s:
            yield s

    app.dependency_overrides[get_db] = _override_db
    try:
        client = TestClient(app)
        elig = client.get(f"/api/v1/models/{model_id}/recovery/eligibility")
        assert elig.status_code == 200
        assert elig.json()["outcome"] == "continue_monitoring"

        created = client.post(
            f"/api/v1/models/{model_id}/retraining/jobs",
            json={
                "run_source": "benchmark_recovery",
                "algorithm": "hist_gradient_boosting_reg",
                "use_recent_verified_labels": False,
                "run_async": False,
            },
        )
        assert created.status_code == 201, created.text
        job = created.json()
        assert job["status"] == "completed"
        assert job["gate_decision"] == "candidate_eligible"

        listed = client.get(f"/api/v1/models/{model_id}/retraining/jobs")
        assert listed.status_code == 200
        assert len(listed.json()) == 1

        rej = client.post(
            f"/api/v1/retraining/jobs/{job['id']}/reject",
            json={"note": "API test rejection"},
        )
        assert rej.status_code == 200
        assert rej.json()["approval_status"] == "rejected"
    finally:
        app.dependency_overrides.clear()
        eng.dispose()
