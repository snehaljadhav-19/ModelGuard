"""Phase 8 E2E audit: Full 8-module chain, auth enforcement & non-independent holdout gate."""

from __future__ import annotations

import json
import secrets
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from app.core.config import Settings, get_settings
from app.db.session import Base, build_engine, get_db
from app.main import app
from app.services.datasets import ingest_dataframe_as_dataset
from app.services.ml_pipeline import train_and_register_model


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


def _cls_df(n: int = 750) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    x1 = rng.normal(0, 1, size=n)
    x2 = rng.normal(0, 1, size=n)
    grp = rng.choice(["A", "B"], size=n, p=[0.5, 0.5])
    # Strongly nonlinear XOR interaction where tree ensemble genuinely beats linear baseline
    logit = 2.6 * (x1 * x2) + 0.4 * x1
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return pd.DataFrame({"x1": x1, "x2": x2, "grp": grp, "target": y})


def test_full_8_module_e2e_workflow_and_non_independent_holdout_gate(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    eng = build_engine(cfg.modelguard_db_url)
    Base.metadata.create_all(bind=eng)
    SessionLocal = sessionmaker(bind=eng)
    with SessionLocal() as db:
        ds = ingest_dataframe_as_dataset(
            db,
            df=_cls_df(),
            name="E2E Cls",
            source_type="uploaded_csv",
            source_reference="e2e-test",
            license_name="MIT",
            task_type="binary_classification",
            target_column="target",
            # Exercise deployment/rollback independently of fairness effects. The
            # protected-group gate is tested in Phase 4, Phase 6 and Phase 10.
            sensitive_columns=[],
            settings=cfg,
        )
        model, v1 = train_and_register_model(
            db,
            dataset_id=ds.id,
            model_name="E2E Audit Model",
            algorithm="logistic_regression",
            settings=cfg,
        )
        model_id = model.id
        v1_id = v1.id

    app.dependency_overrides[get_settings] = lambda: cfg

    def _override_db():
        with SessionLocal() as s:
            yield s

    app.dependency_overrides[get_db] = _override_db
    try:
        client = TestClient(app)

        # Module 03: Verified replay (60) + synthetic drift (40, MUST remain unlabeled/excluded)
        rep_ok = client.post(
            f"/api/v1/models/{model_id}/batches/replay",
            json={
                "sample_size": 60,
                "severity": "none",
                "shift_types": [],
                "attach_benchmark_labels": True,
                "random_seed": 11,
            },
        )
        assert rep_ok.status_code == 200, rep_ok.text
        rep_sim = client.post(
            f"/api/v1/models/{model_id}/batches/replay",
            json={
                "sample_size": 40,
                "severity": "moderate",
                "shift_types": ["numeric_shift"],
                "attach_benchmark_labels": False,
                "random_seed": 12,
            },
        )
        assert rep_sim.status_code == 200, rep_sim.text
        assert rep_sim.json()["labels_attached"] == 0

        # Module 04: Drift check (Evidently disabled for fast test)
        dr = client.post(
            f"/api/v1/models/{model_id}/drift/run",
            json={"source_type": "simulated_drift", "generate_evidently": False},
        )
        assert dr.status_code == 201, dr.text

        # Module 05: Reliability + Fairlearn + SHAP
        rel = client.post(
            f"/api/v1/models/{model_id}/reliability/run",
            json={"source_type": "benchmark_replay", "window_label": "all"},
        )
        assert rel.status_code == 201, rel.text
        # Synthetic drift excluded: evaluated_count strictly equals 60 (NOT 100!)
        assert rel.json()["evaluated_count"] == 60
        shap_r = client.post(
            f"/api/v1/models/{model_id}/shap/run",
            json={"source_type": "benchmark_replay", "max_eval_rows": 30},
        )
        assert shap_r.status_code == 201, shap_r.text
        assert shap_r.json()["additivity_passed"] is True

        # Module 06: AI Diagnosis (deterministic) + Read-only Q&A
        dg = client.post(
            f"/api/v1/models/{model_id}/diagnose",
            json={"source_type": "all", "window_label": "all", "use_gemini": False},
        )
        assert dg.status_code == 201, dg.text
        assert dg.json()["source_mode"] == "deterministic_only"
        qa = client.post(
            f"/api/v1/diagnoses/{dg.json()['id']}/ask",
            json={"question": "Should we retrain right now?"},
        )
        assert qa.status_code == 200, qa.text

        # Module 07: First locked_test_set eval -> candidate eligible
        j1 = client.post(
            f"/api/v1/models/{model_id}/retraining/jobs",
            json={
                "algorithm": "random_forest_clf",
                "use_recent_verified_labels": True,
                "eval_window_mode": "locked_test_only",
                "run_async": False,
            },
        )
        assert j1.status_code == 201, j1.text
        j1_data = j1.json()
        assert j1_data["gate_decision"] == "candidate_eligible", j1_data["gate_checks"]

        # Second locked_test_set eval -> MUST fail independent_evaluation check!
        j2 = client.post(
            f"/api/v1/models/{model_id}/retraining/jobs",
            json={
                "algorithm": "random_forest_clf",
                "use_recent_verified_labels": False,
                "eval_window_mode": "locked_test_only",
                "random_seed": 77,
                "run_async": False,
            },
        )
        assert j2.status_code == 201, j2.text
        j2_data = j2.json()
        assert j2_data["gate_decision"] == "retain_champion"
        indep_chk = next(
            c for c in j2_data["gate_checks"] if c["key"] == "independent_evaluation"
        )
        assert indep_chk["passed"] is False
        assert "Non-independent" in indep_chk["label"]

        # Reject j2, Approve j1, Verify Report, Rollback to v1
        assert (
            client.post(f"/api/v1/retraining/jobs/{j2_data['id']}/reject", json={"note": "Reused"})
            .status_code
            == 200
        )
        app_resp = client.post(
            f"/api/v1/retraining/jobs/{j1_data['id']}/approve",
            json={"note": "Approved E2E candidate"},
        )
        assert app_resp.status_code == 200, app_resp.text

        # Module 08: Generate & download JSON report + check Overview & Timeline
        rep = client.post(
            f"/api/v1/models/{model_id}/reports",
            json={"template_type": "executive_governance", "report_format": "json"},
        )
        assert rep.status_code == 201, rep.text
        dl = client.get(f"/api/v1/reports/{rep.json()['id']}/download")
        assert dl.status_code == 200
        snap = json.loads(dl.text)
        assert snap["model"]["version_number"] == 2

        rb = client.post(
            f"/api/v1/models/{model_id}/rollback",
            json={"target_version_id": v1_id, "reason": "E2E rollback verification"},
        )
        assert rb.status_code == 200, rb.text
        ov = client.get("/api/v1/overview/summary")
        assert ov.status_code == 200
        assert ov.json()["reports_count"] == 1
    finally:
        app.dependency_overrides.clear()
        eng.dispose()


def test_admin_token_guards_ask_and_mutating_endpoints(tmp_path: Path) -> None:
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
        ask_r = client.post("/api/v1/diagnoses/fake/ask", json={"question": "Why?"})
        assert ask_r.status_code == 401
        job_r = client.post("/api/v1/models/fake/retraining/jobs", json={"run_async": False})
        assert job_r.status_code == 401
        assert client.post("/api/v1/models/fake/reports", json={}).status_code == 401
        assert (
            client.post(
                "/api/v1/models/fake/rollback",
                json={"target_version_id": "v1", "reason": "unauth"},
            ).status_code
            == 401
        )
    finally:
        app.dependency_overrides.clear()
        eng.dispose()
