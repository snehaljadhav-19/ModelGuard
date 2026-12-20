"""Regression coverage for current deployment, source boundaries and richer report evidence."""

from pathlib import Path
from types import SimpleNamespace

from test_phase9_workflow_refinements import _setup_fresh_model

from app.db.models import RecommendationRecord
from app.services.diagnosis import run_diagnosis
from app.services.drift import run_drift_check
from app.services.monitoring import run_controlled_replay
from app.services.reliability import run_reliability_and_fairness
from app.services.reports import (
    build_fleet_overview,
    build_report_snapshot,
    generate_and_persist_report,
    recovery_deployment_state,
    render_report_csv,
    render_report_html,
)


def test_historical_approval_is_not_current_deployment() -> None:
    model = SimpleNamespace(active_version_id="v3")
    job = SimpleNamespace(
        candidate_version_id="v3",
        champion_version_id="v1",
        gate_decision="candidate_eligible",
        approval_status="approved",
        status="completed",
    )
    assert recovery_deployment_state(model, job) == "candidate_active"
    model.active_version_id = "v1"
    assert recovery_deployment_state(model, job) == "previously_approved_inactive"
    job.approval_status = "pending"
    assert recovery_deployment_state(model, job) == "approval_pending"
    model.active_version_id = "v2"
    assert recovery_deployment_state(model, job) == "historical_pending"


def test_source_and_reporting_workflow(tmp_path: Path) -> None:
    cfg, engine, factory, model_id, version_id = _setup_fresh_model(tmp_path)
    try:
        with factory() as db:
            assert not build_fleet_overview(db)["models"][0]["current_report"]
            for severity in ("none", "severe"):
                run_controlled_replay(
                    db,
                    model_id=model_id,
                    sample_size=50,
                    severity=severity,
                    shift_types=["numeric_shift"] if severity != "none" else [],
                    attach_benchmark_labels=severity == "none",
                    settings=cfg,
                )
            common = dict(model_id=model_id, model_version_id=version_id, settings=cfg)
            run_drift_check(db, **common, source_type="simulated_drift")
            sim = run_diagnosis(db, **common, source_type="simulated_drift")
            categories = {
                r.category
                for r in db.query(RecommendationRecord)
                .filter(RecommendationRecord.diagnosis_id == sim.id)
                .all()
            }
            assert "collect_labels" not in categories
            assert "synthetic" in sim.summary.lower()
            run_drift_check(db, **common, source_type="all")
            run_reliability_and_fairness(db, **common, source_type="all")
            diag = run_diagnosis(db, **common, source_type="all")
            snap = build_report_snapshot(db, model_id=model_id)
            assert snap["monitoring"]["evaluated_count"] == 50
            assert snap["monitoring"]["eligible_count"] == 50
            assert snap["monitoring"]["total_predictions"] == 100
            assert "50/50" in diag.summary
            assert "50/100" in diag.summary
            assert "50/50" in render_report_html(snap)
            assert "50/100" in render_report_html(snap)
            assert "Simulated drift" in render_report_html(snap)
            assert "label_evidence" in render_report_csv(snap)
            generate_and_persist_report(db, **common)
            if diag.overall_status != "insufficient_evidence":
                assert build_fleet_overview(db)["models"][0]["current_report"]
            run_controlled_replay(
                db,
                model_id=model_id,
                sample_size=50,
                severity="none",
                shift_types=[],
                attach_benchmark_labels=True,
                settings=cfg,
            )
            assert not build_fleet_overview(db)["models"][0]["current_report"]
    finally:
        engine.dispose()


def test_v111_cleanup_health_redaction_fairness_wording_and_mismatch_msg(tmp_path: Path) -> None:
    import json
    import secrets

    from fastapi.testclient import TestClient

    from app import __version__
    from app.core.config import Settings, get_settings
    from app.db.models import DriftRunRecord, ReliabilityRunRecord
    from app.main import app
    from app.services.evidence import select_current_run

    # 1. Health metadata updated & system/status redacted when auth required
    token = secrets.token_hex(16)
    protected_cfg = Settings(_env_file=None, modelguard_admin_token=token)
    app.dependency_overrides[get_settings] = lambda: protected_cfg
    try:
        client = TestClient(app)
        h = client.get("/api/v1/health").json()
        assert h["status"] == "ok"
        assert h["version"] == __version__
        assert h["release"] == __version__
        assert h["modules_count"] == 8
        assert "phase" not in h

        unauth_status = client.get("/api/v1/system/status").json()
        assert unauth_status["python_version"] == "restricted"
        assert unauth_status["architecture"] == "restricted"
        assert unauth_status["package_versions"] == {}

        auth_status = client.get(
            "/api/v1/system/status", headers={"X-ModelGuard-Token": token}
        ).json()
        assert auth_status["python_version"] != "restricted"
        assert "scikit-learn" in auth_status["package_versions"]
    finally:
        app.dependency_overrides.pop(get_settings, None)

    # 2. Fairness limitation wording distinguishes missing attrs, small n, and outcome denominators
    cfg, engine, factory, model_id, version_id = _setup_fresh_model(tmp_path)
    try:
        with factory() as db:
            db.add(
                ReliabilityRunRecord(
                    model_id=model_id,
                    model_version_id=version_id,
                    version_number=1,
                    source_type="all",
                    window_label="all",
                    task_type="binary_classification",
                    status="evaluated",
                    evaluated_count=80,
                    metrics_json="{}",
                    baseline_metrics_json="{}",
                    confidence_intervals_json="{}",
                    diagnostics_json="{}",
                    fairness_status="partially_evaluated",
                    fairness_summary_json=json.dumps(
                        {
                            "attributes": {
                                "race": {
                                    "status": "insufficient_evidence",
                                    "reason": "Protected attribute column missing.",
                                },
                                "age_group": {
                                    "status": "insufficient_evidence",
                                    "reason": "Fewer than 2 subgroups meet n >= 30.",
                                },
                                "sex": {"status": "partially_evaluated"},
                            }
                        }
                    ),
                )
            )
            dr = DriftRunRecord(
                model_id=model_id,
                model_version_id=version_id,
                version_number=1,
                source_type="simulated_drift",
                window_label="all",
                overall_status="drift_detected",
                raw_sample_size=40,
                unique_sample_size=40,
                reference_sample_size=200,
                features_evaluated=2,
                features_drifted=1,
                prediction_drift_json="{}",
                performance_delta_json="{}",
                evidently_summary_json="{}",
            )
            db.add(dr)
            db.commit()

            snap = build_report_snapshot(db, model_id=model_id)
            fair_lim = [x for x in snap["limitations"] if "Fairness audit" in x]
            assert len(fair_lim) == 1
            msg = fair_lim[0]
            assert "unavailable protected attribute(s): race" in msg
            assert "insufficient subgroup sample sizes (< n=30) for: age_group" in msg
            assert "insufficient positive/negative outcome denominators for: sex" in msg

            # 3. Clean incompatible-run message (no awkward 'superseded vX if not active')
            _run, warn = select_current_run(
                db,
                DriftRunRecord,
                model_id=model_id,
                version_id=version_id,
                source="benchmark_replay",
                window="1h",
                state={"fingerprint": "", "latest_change": "", "sources": [], "count": 0},
                explicit_id=dr.id,
            )
            assert warn is not None
            assert "if not active" not in warn
            assert "source (simulated_drift) vs requested (benchmark_replay)" in warn
            assert "window 'all' vs requested '1h'" in warn
    finally:
        engine.dispose()
