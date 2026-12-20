"""Dedicated regression tests for all 12 independent static-review audit remediations."""

from __future__ import annotations

import json
import secrets
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import inspect
from sqlalchemy.orm import sessionmaker

from alembic import command
from app import __version__ as backend_version
from app.core.config import Settings, get_settings
from app.core.errors import AppError
from app.db.models import (
    DiagnosisRecord,
    HoldoutEvaluationRecord,
    RecommendationRecord,
    RetrainingJobRecord,
    _utc_now_iso,
)
from app.db.session import Base, build_engine, get_db
from app.main import app
from app.services.datasets import ingest_dataframe_as_dataset
from app.services.drift import run_drift_check
from app.services.ml_pipeline import promote_or_rollback_version, train_and_register_model
from app.services.monitoring import run_controlled_replay
from app.services.retraining import (
    _verified_monitoring_df,
    approve_and_promote_job,
    assess_recovery_eligibility,
    create_retraining_job,
    execute_retraining_job,
)


def _cfg(tmp_path: Path, *, token: str = "") -> Settings:
    return Settings(
        _env_file=None,
        modelguard_env="development",
        modelguard_host="127.0.0.1",
        modelguard_admin_token=token,
        modelguard_db_url=f"sqlite:///{(tmp_path / 'modelguard.db').as_posix()}",
        modelguard_mlflow_tracking_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
        modelguard_mlflow_artifact_root=str(tmp_path / "mlruns"),
        modelguard_artifacts_dir=str(tmp_path / "artifacts"),
        modelguard_raw_data_dir=str(tmp_path / "raw"),
    )


def _cls_df(n: int = 800) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    x1 = rng.normal(0, 1, size=n)
    x2 = rng.normal(0, 1, size=n)
    grp = rng.choice(["A", "B"], size=n, p=[0.5, 0.5])
    logit = 2.6 * (x1 * x2) + 0.4 * x1
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return pd.DataFrame({"x1": x1, "x2": x2, "grp": grp, "target": y})


def _multiclass_df(n: int = 360) -> pd.DataFrame:
    rng = np.random.default_rng(5)
    x1 = rng.normal(0, 1, size=n)
    x2 = rng.normal(0, 1, size=n)
    y = rng.choice(["low", "medium", "high"], size=n)
    return pd.DataFrame({"x1": x1, "x2": x2, "target": y})


def test_alembic_0008_migration_cycle(tmp_path: Path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'mig8.db').as_posix()}"
    backend_root = Path(__file__).resolve().parents[1]
    alembic_cfg = Config(str(backend_root / "alembic.ini"))
    alembic_cfg.set_main_option("script_location", str(backend_root / "alembic"))
    alembic_cfg.set_main_option("sqlalchemy.url", db_url)

    command.upgrade(alembic_cfg, "head")
    eng = build_engine(db_url)
    assert "train_hashes_json" in {c["name"] for c in inspect(eng).get_columns("retraining_jobs")}
    assert "member_hashes_json" in {
        c["name"] for c in inspect(eng).get_columns("holdout_evaluations")
    }
    eng.dispose()

    command.downgrade(alembic_cfg, "0007_phase7_reports")
    command.upgrade(alembic_cfg, "head")


def test_rollback_blocks_unapproved_candidate_and_multiclass_blocked(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    eng = build_engine(cfg.modelguard_db_url)
    Base.metadata.create_all(bind=eng)
    SessionLocal = sessionmaker(bind=eng)
    try:
        with SessionLocal() as db:
            # 1. Multiclass recovery MUST be blocked — never coerced to binary!
            mc_ds = ingest_dataframe_as_dataset(
                db,
                df=_multiclass_df(),
                name="MC DS",
                source_type="uploaded_csv",
                source_reference="test",
                license_name="MIT",
                task_type="multiclass_classification",
                target_column="target",
                settings=cfg,
            )
            mc_model, _mc_v1 = train_and_register_model(
                db,
                dataset_id=mc_ds.id,
                model_name="MC Model",
                algorithm="random_forest_clf",
                settings=cfg,
            )
            mc_elig = assess_recovery_eligibility(db, model_id=mc_model.id)
            assert mc_elig["outcome"] == "retraining_blocked"
            assert mc_elig["retraining_allowed"] is False
            with pytest.raises(AppError) as exc_mc:
                create_retraining_job(
                    db,
                    model_id=mc_model.id,
                    config={"use_recent_verified_labels": False},
                    settings=cfg,
                )
            assert exc_mc.value.code == "MULTICLASS_RECOVERY_UNSUPPORTED"

            # 2. Rollback MUST reject unapproved/never-deployed recovery candidate!
            ds = ingest_dataframe_as_dataset(
                db,
                df=_cls_df(700),
                name="RB Guard DS",
                source_type="uploaded_csv",
                source_reference="test",
                license_name="MIT",
                task_type="binary_classification",
                target_column="target",
                sensitive_columns=["grp"],
                settings=cfg,
            )
            model, v1 = train_and_register_model(
                db,
                dataset_id=ds.id,
                model_name="RB Guard Model",
                algorithm="logistic_regression",
                settings=cfg,
            )
            job = create_retraining_job(
                db,
                model_id=model.id,
                config={
                    "algorithm": "random_forest_clf",
                    "use_recent_verified_labels": False,
                    "eval_window_mode": "locked_test_only",
                },
                settings=cfg,
            )
            job = execute_retraining_job(db, job.id, settings=cfg)
            assert job.candidate_version_id is not None

            with pytest.raises(AppError) as exc_rb:
                promote_or_rollback_version(
                    db,
                    model_id=model.id,
                    target_version_id=job.candidate_version_id,
                    event_type="rollback",
                    reason="try rolling back to unapproved candidate",
                    actor="pytest",
                    settings=cfg,
                )
            assert exc_rb.value.code == "ROLLBACK_TARGET_NOT_DEPLOYED"
            assert model.active_version_id == v1.id
    finally:
        eng.dispose()


def test_dedup_holdout_hashes_drift_ref_insufficient_fairness_and_rec_resolution(
    tmp_path: Path,
) -> None:
    cfg = _cfg(tmp_path)
    eng = build_engine(cfg.modelguard_db_url)
    Base.metadata.create_all(bind=eng)
    SessionLocal = sessionmaker(bind=eng)
    try:
        with SessionLocal() as db:
            # Make group 'B' very small so fresh holdout fairness is insufficient_evidence!
            df = _cls_df(900)
            df["grp"] = "A"
            df.iloc[:40, df.columns.get_loc("grp")] = "B"
            ds = ingest_dataframe_as_dataset(
                db,
                df=df,
                name="Audit Cls",
                source_type="uploaded_csv",
                source_reference="test",
                license_name="MIT",
                task_type="binary_classification",
                target_column="target",
                sensitive_columns=["grp"],
                settings=cfg,
            )
            model, v1 = train_and_register_model(
                db,
                dataset_id=ds.id,
                model_name="Audit Cls Model",
                algorithm="logistic_regression",
                settings=cfg,
            )
            # Replay same seed twice -> duplicate rows must be deduplicated by input_hash!
            run_controlled_replay(
                db,
                model_id=model.id,
                sample_size=100,
                severity="none",
                shift_types=[],
                attach_benchmark_labels=True,
                random_seed=42,
                settings=cfg,
            )
            run_controlled_replay(
                db,
                model_id=model.id,
                sample_size=100,
                severity="none",
                shift_types=[],
                attach_benchmark_labels=True,
                random_seed=42,
                settings=cfg,
            )
            dedup_df = _verified_monitoring_df(
                db,
                model_id=model.id,
                feature_names=["x1", "x2", "grp"],
                target_column="target",
                task_type="binary_classification",
            )
            assert len(dedup_df) <= 100

            # Seed diagnosis with retraining, fairness, and drift recommendations
            diag = DiagnosisRecord(
                model_id=model.id,
                model_version_id=v1.id,
                version_number=1,
                source_type="benchmark_replay",
                window_label="all",
                source_mode="deterministic_only",
                overall_status="action_required",
                summary="Test",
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
            r_ret = RecommendationRecord(
                diagnosis_id=diag.id,
                model_id=model.id,
                priority=1,
                category="evaluate_retraining",
                action_title="Retrain",
                purpose="Recover",
                evidence_strength="strong",
                target_route="/retraining",
                status="ready_for_action",
            )
            r_fair = RecommendationRecord(
                diagnosis_id=diag.id,
                model_id=model.id,
                priority=2,
                category="fairness_review",
                action_title="Fairness review",
                purpose="Verify post-deploy",
                evidence_strength="moderate",
                target_route="/reliability",
                status="needs_investigation",
            )
            r_drift = RecommendationRecord(
                diagnosis_id=diag.id,
                model_id=model.id,
                priority=2,
                category="investigate_drift",
                action_title="Investigate drift",
                purpose="Verify post-deploy",
                evidence_strength="moderate",
                target_route="/drift",
                status="needs_investigation",
            )
            db.add_all([r_ret, r_fair, r_drift])
            db.commit()

            job = create_retraining_job(
                db,
                model_id=model.id,
                source_diagnosis_id=diag.id,
                config={
                    "algorithm": "random_forest_clf",
                    "use_recent_verified_labels": True,
                    "eval_window_mode": "auto",
                },
                settings=cfg,
            )
            job = execute_retraining_job(db, job.id, settings=cfg)
            assert job.evaluation_split_name == "fresh_holdout"

            # Verify exact holdout & train hashes recorded with zero overlap!
            he = (
                db.query(HoldoutEvaluationRecord)
                .filter(HoldoutEvaluationRecord.retraining_job_id == job.id)
                .first()
            )
            holdout_hashes = set(json.loads(he.member_hashes_json))
            train_hashes = set(json.loads(job.train_hashes_json))
            assert len(holdout_hashes) > 0
            assert holdout_hashes.isdisjoint(train_hashes)

            # Verify insufficient fairness evidence FAILS the fairness gate!
            gate_checks = json.loads(job.gate_checks_json)
            fair_chk = next(c for c in gate_checks if c["key"] == "subgroup_fairness")
            assert fair_chk["passed"] is False
            assert "insufficient_evidence" in fair_chk["detail"]

            # Verify Drift Detection loads v1's immutable reference parquet!
            drift_v1 = run_drift_check(
                db,
                model_id=model.id,
                model_version_id=v1.id,
                source_type="benchmark_replay",
                generate_evidently=False,
                settings=cfg,
            )
            assert "version_immutable_ref:" in json.loads(drift_v1.evidently_summary_json)[
                "reference_source"
            ]

            # Confirm candidate promotion resolves ONLY evaluate_retraining, NOT fairness/drift
            job.gate_decision = "candidate_eligible"
            job.approval_status = "pending"
            db.commit()
            approve_and_promote_job(
                db, job_id=job.id, note="test selective rec resolve", actor="pytest", settings=cfg
            )
            db.refresh(r_ret)
            db.refresh(r_fair)
            db.refresh(r_drift)
            assert r_ret.status == "resolved"
            assert r_ret.resolution_type == "verified_resolution"
            assert r_fair.status != "resolved"
            assert r_drift.status != "resolved"
            assert db.query(RetrainingJobRecord).filter(RetrainingJobRecord.id == job.id).first()
    finally:
        eng.dispose()


def test_sensitive_read_auth_version_sync_and_nginx_config(tmp_path: Path) -> None:
    # Version metadata synchronized across backend, pyproject.toml, package.json & lockfile
    root = Path(__file__).resolve().parents[2]
    pkg_ver = json.loads((root / "frontend" / "package.json").read_text("utf-8"))["version"]
    lock_data = json.loads((root / "frontend" / "package-lock.json").read_text("utf-8"))
    assert backend_version == pkg_ver
    assert lock_data["version"] == pkg_ver
    assert lock_data["packages"][""]["version"] == pkg_ver

    # Nginx config allows same-origin framing & aligns upload body limit
    nginx_txt = (
        Path(__file__).resolve().parents[2] / "frontend" / "nginx.conf"
    ).read_text("utf-8")
    assert "client_max_body_size 25m;" in nginx_txt
    assert 'X-Frame-Options "SAMEORIGIN"' in nginx_txt

    # Sensitive read endpoints require token when configured
    cfg = _cfg(tmp_path, token=secrets.token_hex(16))
    eng = build_engine(cfg.modelguard_db_url)
    Base.metadata.create_all(bind=eng)
    SessionLocal = sessionmaker(bind=eng)
    app.dependency_overrides[get_settings] = lambda: cfg

    def _override_db():
        with SessionLocal() as s:
            yield s

    app.dependency_overrides[get_db] = _override_db
    try:
        client = TestClient(app)
        assert client.get("/api/v1/health").status_code == 200
        assert client.get("/api/v1/audit-logs").status_code == 401
        assert client.get("/api/v1/deployments").status_code == 401
        assert client.get("/api/v1/deployments/timeline").status_code == 401
        assert client.get("/api/v1/reports").status_code == 401
        assert client.get("/api/v1/reports/fake/download").status_code == 401
        assert client.get("/api/v1/drift/runs/fake/evidently-html").status_code == 401
        assert client.get("/api/v1/models/fake/monitoring/predictions").status_code == 401
        assert client.get("/api/v1/models/fake/monitoring/batches").status_code == 401
        assert client.get("/api/v1/models/fake/monitoring/label-revisions").status_code == 401
    finally:
        app.dependency_overrides.clear()
        eng.dispose()
