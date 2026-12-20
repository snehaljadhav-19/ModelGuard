"""Phase 7 tests: Reports, security, promotion bypass guard, holdout block & full lifecycle."""

from __future__ import annotations

import json
from pathlib import Path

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
from app.db.models import HoldoutEvaluationRecord, PredictionLogRecord, ReportRecord
from app.db.session import Base, build_engine, get_db
from app.main import app
from app.services.datasets import ingest_dataframe_as_dataset
from app.services.ml_pipeline import promote_or_rollback_version, train_and_register_model
from app.services.reports import (
    build_deployment_timeline,
    build_fleet_overview,
    generate_and_persist_report,
    read_report_file,
    render_report_csv,
    render_report_html,
    sanitize_csv_cell,
)
from app.services.retraining import (
    approve_and_promote_job,
    create_retraining_job,
    execute_retraining_job,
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


def _reg_df(n: int = 500) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    x1 = rng.normal(0, 1, size=n)
    x2 = rng.normal(0, 1, size=n)
    y = 2.5 * np.sin(x1) + 1.8 * (x2**2) + rng.normal(0, 0.3, size=n)
    return pd.DataFrame({"x1": x1, "x2": x2, "target": y})


def test_alembic_phase7_migration_cycle(tmp_path: Path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'mig7.db').as_posix()}"
    backend_root = Path(__file__).resolve().parents[1]
    alembic_cfg = Config(str(backend_root / "alembic.ini"))
    alembic_cfg.set_main_option("script_location", str(backend_root / "alembic"))
    alembic_cfg.set_main_option("sqlalchemy.url", db_url)

    command.upgrade(alembic_cfg, "head")
    eng = build_engine(db_url)
    assert "reports" in set(inspect(eng).get_table_names())
    eng.dispose()

    command.downgrade(alembic_cfg, "0006_phase6_retraining")
    eng2 = build_engine(db_url)
    assert "reports" not in set(inspect(eng2).get_table_names())
    assert "retraining_jobs" in set(inspect(eng2).get_table_names())
    eng2.dispose()

    command.upgrade(alembic_cfg, "head")


def test_csv_formula_and_html_injection_neutralization_and_traversal() -> None:
    assert sanitize_csv_cell("=cmd|' /C calc'!A0").startswith("'=cmd")
    assert sanitize_csv_cell("+1+1").startswith("'+1+1")
    assert sanitize_csv_cell("-2").startswith("'-2")
    assert sanitize_csv_cell("  =SUM(A1)").startswith("'")
    assert sanitize_csv_cell("@SUM(A1)").startswith("'@SUM")
    assert sanitize_csv_cell(42.5) == "42.5"

    xss_snapshot = {
        "title": "<script>alert(1)</script>",
        "template_type": "executive_governance",
        "detail_level": "executive",
        "generated_at": "2026-12-20T00:00:00Z",
        "source_type": "all",
        "window_label": "all",
        "model": {
            "name": "<img src=x onerror=alert(1)>",
            "version_number": 1,
            "mlflow_version": "1",
            "algorithm": "=SUM(1)",
            "dataset_name": "DS",
            "dataset_license": "MIT",
            "task_type": "regression",
            "artifact_sha256": "abc",
            "schema_hash": "def",
            "locked_test_metrics": {"rmse": 0.5},
        },
        "evidence_coverage": {"covered_count": 1, "total_count": 7},
        "monitoring": {
            "total_predictions": 0,
            "prediction_failure_count": 0,
            "label_coverage_pct": 0,
            "live_performance_status": "pending_labels",
            "latency_p95_ms": 0,
        },
        "drift": {"status": "unavailable"},
        "reliability": {"status": "unavailable", "fairness": {"status": "unavailable"}},
        "shap": {"status": "unavailable"},
        "diagnosis": {"status": "unavailable", "recommendations": []},
        "recovery": {"status": "unavailable"},
        "deployments": [
            {
                "created_at": "2026-12-20T00:00:00",
                "event_type": "initial_register",
                "to_mlflow_version": "1",
                "reason": "<script>bad()</script>",
            }
        ],
        "limitations": ["Missing evidence"],
    }
    html_out = render_report_html(xss_snapshot)
    assert "<script>alert(1)</script>" not in html_out
    assert "<script>bad()</script>" not in html_out
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_out
    assert "default-src 'none'" in html_out

    csv_out = render_report_csv(xss_snapshot)
    assert "'=SUM(1)" in csv_out


def test_registry_bypass_blocked_holdout_limit_lifecycle_and_reports(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    eng = build_engine(cfg.modelguard_db_url)
    Base.metadata.create_all(bind=eng)
    SessionLocal = sessionmaker(bind=eng)
    try:
        with SessionLocal() as db:
            ds = ingest_dataframe_as_dataset(
                db,
                df=_reg_df(500),
                name="P7 Reg",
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
                model_name="P7 Reg Model",
                algorithm="ridge",
                settings=cfg,
            )
            model_id = model.id
            v1_id = v1.id

            # Train stronger candidate via Phase 6 retraining
            j1 = create_retraining_job(
                db,
                model_id=model_id,
                config={
                    "algorithm": "hist_gradient_boosting_reg",
                    "use_recent_verified_labels": False,
                    "eval_window_mode": "locked_test_only",
                    "random_seed": 42,
                },
                actor="pytest",
                settings=cfg,
            )
            j1 = execute_retraining_job(db, j1.id, settings=cfg)
            assert j1.gate_decision == "candidate_eligible"
            cand_id = j1.candidate_version_id
            assert cand_id is not None

            # 1. Registry promote endpoint MUST NOT bypass Recovery gate!
            app.dependency_overrides[get_settings] = lambda: cfg

            def _override_db():
                with SessionLocal() as s:
                    yield s

            app.dependency_overrides[get_db] = _override_db
            client = TestClient(app)
            bypass = client.post(
                f"/api/v1/models/{model_id}/versions/{cand_id}/promote",
                json={"reason": "attempt bypass"},
            )
            assert bypass.status_code == 409
            assert bypass.json()["error"]["code"] == "GATE_APPROVAL_REQUIRED"

            # 2. Repeated holdout reuse limit: simulate 3 locked_test_set evals -> 4th blocked!
            for _ in range(2):
                db.add(
                    HoldoutEvaluationRecord(
                        model_id=model_id,
                        evaluation_split_name="locked_test_set",
                        sample_count=50,
                        actor="pytest",
                    )
                )
            db.commit()
            blocked = create_retraining_job(
                db,
                model_id=model_id,
                config={
                    "algorithm": "ridge",
                    "use_recent_verified_labels": False,
                    "eval_window_mode": "locked_test_only",
                },
                actor="pytest",
                settings=cfg,
            )
            assert blocked.status == "blocked"
            assert "already been evaluated 3 times" in (blocked.blocked_reason or "")

            # 3. Full isolated lifecycle: promote v2 -> predict on v2 -> rollback v1 -> predict v1
            approve_and_promote_job(
                db, job_id=j1.id, note="Approved lifecycle test", actor="pytest", settings=cfg
            )
            p_v2_resp = client.post(
                f"/api/v1/models/{model_id}/predict",
                json={"features": {"x1": 0.5, "x2": -0.3}, "source_type": "production"},
            )
            assert p_v2_resp.status_code == 200, p_v2_resp.text
            assert p_v2_resp.json()["prediction"]["version_number"] == 2

            promote_or_rollback_version(
                db,
                model_id=model_id,
                target_version_id=v1_id,
                event_type="rollback",
                reason="Lifecycle rollback to v1",
                actor="pytest",
                settings=cfg,
            )
            p_v1_resp = client.post(
                f"/api/v1/models/{model_id}/predict",
                json={"features": {"x1": 0.5, "x2": -0.3}, "source_type": "production"},
            )
            assert p_v1_resp.status_code == 200, p_v1_resp.text
            assert p_v1_resp.json()["prediction"]["version_number"] == 1
            # Both historical predictions preserved!
            assert (
                db.query(PredictionLogRecord)
                .filter(PredictionLogRecord.model_id == model_id)
                .count()
                == 2
            )

            # 4. Reports (JSON, CSV, HTML) + download headers + integrity tamper + traversal block
            r_json = generate_and_persist_report(
                db,
                model_id=model_id,
                report_format="json",
                template_type="executive_governance",
                settings=cfg,
            )
            r_html = generate_and_persist_report(
                db,
                model_id=model_id,
                report_format="html",
                template_type="model_health",
                detail_level="technical",
                settings=cfg,
            )
            r_csv = generate_and_persist_report(
                db,
                model_id=model_id,
                report_format="csv",
                template_type="drift_analysis",
                settings=cfg,
            )

            dl_html = client.get(f"/api/v1/reports/{r_html.id}/download")
            assert dl_html.status_code == 200
            assert dl_html.headers["x-content-type-options"] == "nosniff"
            assert dl_html.headers["x-report-sha256"] == r_html.artifact_sha256
            assert "default-src 'none'" in dl_html.headers["content-security-policy"]

            dl_json = client.get(f"/api/v1/reports/{r_json.id}/download")
            snap = json.loads(dl_json.text)
            assert snap["drift"]["status"] == "unavailable"
            assert snap["model"]["version_number"] == 1

            # Verify path traversal rejection
            bad_rec = ReportRecord(
                id="bad",
                model_id=model_id,
                model_version_id=v1_id,
                version_number=1,
                template_type="model_health",
                detail_level="executive",
                report_format="json",
                source_type="all",
                window_label="all",
                title="bad",
                artifact_rel_path="../../secret.txt",
                artifact_sha256="0" * 64,
                file_size_bytes=0,
                generated_by="pytest",
            )
            with pytest.raises(AppError):
                read_report_file(bad_rec, settings=cfg)

            # Verify tampered file SHA-256 detection
            raw_path = Path(cfg.modelguard_artifacts_dir) / "reports" / r_csv.artifact_rel_path
            raw_path.write_text("tampered!", encoding="utf-8")
            with pytest.raises(AppError) as exc_tamp:
                read_report_file(r_csv, settings=cfg)
            assert exc_tamp.value.code == "REPORT_INTEGRITY_FAILED"

            # 5. Fleet overview + timeline reflect real persisted state
            overview = build_fleet_overview(db)
            assert overview["models_count"] == 1
            assert overview["active_champions_count"] == 1
            assert overview["reports_count"] == 3
            timeline = build_deployment_timeline(db, model_id=model_id)
            kinds = {e["kind"] for e in timeline}
            assert {"initial_register", "recovery_promote", "rollback"}.issubset(kinds)

            ov_resp = client.get("/api/v1/overview/summary")
            assert ov_resp.status_code == 200
            tl_resp = client.get("/api/v1/deployments/timeline")
            assert tl_resp.status_code == 200
            rep_resp = client.get("/api/v1/reports")
            assert rep_resp.status_code == 200
            assert len(rep_resp.json()) == 3
    finally:
        app.dependency_overrides.clear()
        eng.dispose()
