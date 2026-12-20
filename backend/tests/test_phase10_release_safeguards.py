"""Regression cases for the v1.0.2 evidence and security review."""

from __future__ import annotations

import json
import secrets
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
from fastapi.testclient import TestClient
from test_phase9_workflow_refinements import _setup_fresh_model

from app.core.config import Settings, get_settings
from app.core.hashing import canonical_feature_hashes, exclude_original_feature_vectors
from app.db.models import PredictionLogRecord
from app.main import app
from app.services.diagnosis import run_diagnosis
from app.services.drift import run_drift_check
from app.services.evidence import run_is_current, scope_state
from app.services.monitoring import compute_monitoring_summary, run_controlled_replay
from app.services.reliability import _compute_fairness_audit, run_reliability_and_fairness
from app.services.reports import build_fleet_overview, build_report_snapshot
from app.services.retraining import _compute_fairness_disparity, assess_recovery_eligibility


def test_canonical_feature_membership_ignores_target_and_numeric_representation() -> None:
    original = pd.DataFrame({"number": [1, 2], "cat": ["A", "B"], "y": [0, 1]})
    replay = pd.DataFrame({"cat": [" A ", "C"], "number": ["1.0", "3"], "y": [1, 0]})
    a = set(canonical_feature_hashes(original, ["number"], ["cat"]))
    b = canonical_feature_hashes(replay, ["number"], ["cat"])
    assert b.iloc[0] in a
    assert b.iloc[1] not in a
    filtered = exclude_original_feature_vectors(
        pd.concat([replay, replay], ignore_index=True), [original], ["number"], ["cat"]
    )
    assert len(filtered) == 1
    assert filtered.iloc[0]["cat"] == "C"


def test_fairness_missing_attribute_and_outcome_denominators() -> None:
    model = SimpleNamespace(
        task_type="binary_classification",
        positive_label="1",
        sensitive_columns_json=json.dumps(["group", "missing_attribute"]),
    )
    pairs = []
    for group in ("a", "b", "c"):
        for i in range(40):
            y = str(int(group != "c" and i < 20))
            pairs.append(
                (
                    SimpleNamespace(
                        sensitive_attrs_json=json.dumps({"group": group}), predicted_label=y
                    ),
                    SimpleNamespace(true_label=y),
                )
            )
    status, summary, rows = _compute_fairness_audit(model, pairs, 30)
    assert status == "partially_evaluated"
    assert summary["attributes"]["group"]["status"] == "partially_evaluated"
    assert summary["attributes"]["missing_attribute"]["status"] == "insufficient_evidence"
    c = next(r for r in rows if r["group_value"] == "c")
    assert c["low_sample_warning"] and c["metrics"]["tpr"] is None
    import numpy as np

    y = np.array([int(lbl.true_label) for _, lbl in pairs])
    frame = pd.DataFrame({"group": [json.loads(p.sensitive_attrs_json)["group"] for p, _ in pairs]})
    assert _compute_fairness_disparity(y, y, frame, ["group"])["status"] == "insufficient_evidence"


def test_fingerprint_rejects_changed_membership_and_legacy_rolling_scope() -> None:
    state = {"fingerprint": "new", "latest_change": "2025-01-02"}
    run = SimpleNamespace(
        evidently_summary_json='{"_scope_fingerprint":"old"}', created_at="2025-01-03"
    )
    assert not run_is_current(run, state, "all")
    run.evidently_summary_json = "{}"
    assert run_is_current(run, state, "all")
    assert not run_is_current(run, state, "24h")


def test_stale_derived_evidence_and_window_scope(tmp_path: Path) -> None:
    cfg, engine, factory, model_id, version_id = _setup_fresh_model(tmp_path)
    try:
        with factory() as db:
            replay = dict(
                model_id=model_id,
                sample_size=50,
                severity="none",
                shift_types=[],
                attach_benchmark_labels=True,
                settings=cfg,
            )
            run_controlled_replay(db, **replay)
            kwargs = dict(
                model_id=model_id,
                model_version_id=version_id,
                source_type="benchmark_replay",
                settings=cfg,
            )
            run_drift_check(db, **kwargs)
            run_reliability_and_fairness(db, **kwargs)
            run_diagnosis(db, **kwargs)
            before = scope_state(db, model_id, version_id, "benchmark_replay", "all")
            run_controlled_replay(db, **replay)
            after = scope_state(db, model_id, version_id, "benchmark_replay", "all")
            assert before["fingerprint"] != after["fingerprint"]
            assert build_fleet_overview(db)["models"][0]["fleet_status"] != "healthy"
            report = build_report_snapshot(db, model_id=model_id, source_type="benchmark_replay")
            assert report["health_determination"] != "healthy"
            production = assess_recovery_eligibility(
                db, model_id=model_id, run_source="production_recovery"
            )
            assert not production["retraining_allowed"]
            assert production["verified_recent_labels_count"] == 0
            db.query(PredictionLogRecord).filter(PredictionLogRecord.model_id == model_id).update(
                {"created_at": (datetime.now(UTC) - timedelta(days=2)).isoformat()}
            )
            db.commit()
            summary = compute_monitoring_summary(
                db, model_id=model_id, model_version_id=version_id, window_label="1h"
            )
            assert summary["total_predictions"] == 0
    finally:
        engine.dispose()


def test_auth_protects_reads_and_streams() -> None:
    cfg = Settings(_env_file=None, modelguard_admin_token=secrets.token_hex(16))
    app.dependency_overrides[get_settings] = lambda: cfg
    try:
        client = TestClient(app)
        assert client.get("/api/v1/health").status_code == 200
        for path in (
            "/models",
            "/datasets",
            "/overview/summary",
            "/models/fake/monitoring/stream",
            "/models/fake/retraining/stream",
        ):
            assert client.get("/api/v1" + path).status_code == 401
    finally:
        app.dependency_overrides.pop(get_settings, None)
