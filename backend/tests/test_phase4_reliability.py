"""Phase 4 tests: Reliability, Fairlearn MetricFrame, SHAP additivity & edge cases."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from alembic.config import Config
from sqlalchemy import inspect
from sqlalchemy.orm import sessionmaker

from alembic import command
from app.core.config import Settings
from app.db.models import PredictionLogRecord, ReliabilityRunRecord, ShapRunRecord
from app.db.session import Base, build_engine, reset_engine
from app.services.datasets import ingest_dataframe_as_dataset
from app.services.explain import explain_single_prediction, run_global_shap
from app.services.ml_pipeline import train_and_register_model
from app.services.monitoring import attach_ground_truth_labels, run_controlled_replay
from app.services.reliability import evaluate_exploratory_threshold, run_reliability_and_fairness


def _isolated_settings(tmp_path: Path) -> Settings:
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


def _cls_fair_df(n: int = 720) -> pd.DataFrame:
    rng = np.random.default_rng(77)
    df = pd.DataFrame(
        {
            "income": rng.normal(60_000, 15_000, size=n).clip(min=5_000),
            "score": rng.normal(670, 55, size=n),
            "tier": rng.choice(["gold", "silver", "bronze"], size=n),
            "group": rng.choice(["A", "B"], size=n, p=[0.55, 0.45]),
        }
    )
    logit = (df["income"] - 60_000) / 14_000 + (df["tier"] == "gold") * 0.7
    df["target"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return df


def _reg_df(n: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(55)
    df = pd.DataFrame(
        {
            "sqft": rng.normal(1800, 350, size=n).clip(min=600),
            "rooms": rng.integers(2, 8, size=n).astype(float),
            "zone": rng.choice(["north", "south", "east"], size=n),
        }
    )
    df["price"] = (
        0.2 * df["sqft"] + 15 * df["rooms"] + (df["zone"] == "north") * 30 + rng.normal(0, 15, n)
    )
    return df


def test_alembic_phase4_migration_cycle(tmp_path: Path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'mig4.db').as_posix()}"
    backend_root = Path(__file__).resolve().parents[1]
    alembic_cfg = Config(str(backend_root / "alembic.ini"))
    alembic_cfg.set_main_option("script_location", str(backend_root / "alembic"))
    alembic_cfg.set_main_option("sqlalchemy.url", db_url)

    command.upgrade(alembic_cfg, "head")
    eng = build_engine(db_url)
    assert {"reliability_runs", "fairness_group_metrics", "shap_runs"}.issubset(
        set(inspect(eng).get_table_names())
    )
    eng.dispose()

    command.downgrade(alembic_cfg, "0003_phase3_drift")
    eng2 = build_engine(db_url)
    assert "reliability_runs" not in set(inspect(eng2).get_table_names())
    assert "drift_runs" in set(inspect(eng2).get_table_names())
    eng2.dispose()

    command.upgrade(alembic_cfg, "head")


def test_classification_reliability_fairlearn_shap_and_threshold(tmp_path: Path) -> None:
    cfg = _isolated_settings(tmp_path)
    eng = build_engine(cfg.modelguard_db_url)
    Base.metadata.create_all(bind=eng)
    SessionLocal = sessionmaker(bind=eng)

    with SessionLocal() as db:
        ds = ingest_dataframe_as_dataset(
            db,
            df=_cls_fair_df(),
            name="Rel Cls",
            source_type="uploaded_csv",
            source_reference="test",
            license_name="test",
            task_type="binary_classification",
            target_column="target",
            sensitive_columns=["group"],
            settings=cfg,
        )
        model, v1 = train_and_register_model(
            db,
            dataset_id=ds.id,
            model_name="Rel Cls Model",
            algorithm="random_forest_clf",
            settings=cfg,
        )
        # Before labels -> pending_labels
        r_empty = run_reliability_and_fairness(db, model_id=model.id, settings=cfg)
        assert r_empty.status == "pending_labels"
        assert r_empty.fairness_status == "pending_labels"

        # Replay 90 verified rows -> evaluated reliability + Fairlearn MetricFrame!
        rep = run_controlled_replay(
            db,
            model_id=model.id,
            sample_size=90,
            severity="none",
            attach_benchmark_labels=True,
            random_seed=42,
            settings=cfg,
        )
        r_ok = run_reliability_and_fairness(db, model_id=model.id, settings=cfg)
        assert r_ok.status == "evaluated"
        assert r_ok.evaluated_count == 90
        assert r_ok.fairness_status == "evaluated"
        fair_sum = json.loads(r_ok.fairness_summary_json)
        assert "demographic_parity_difference" in fair_sum["attributes"]["group"]
        assert "equalized_odds_difference" in fair_sum["attributes"]["group"]

        # Exploratory threshold MUST NOT mutate champion decision_threshold
        orig_thr = v1.decision_threshold
        thr_res = evaluate_exploratory_threshold(db, model_id=model.id, threshold=0.65)
        assert thr_res["status"] == "exploratory_only"
        db.refresh(v1)
        assert v1.decision_threshold == orig_thr

        # SHAP TreeExplainer (RF probability) with one-hot feature mapping & additivity
        s_rf = run_global_shap(db, model_id=model.id, max_eval_rows=40, settings=cfg)
        assert s_rf.explainer_type == "TreeExplainer"
        assert s_rf.output_scale == "probability"
        assert s_rf.additivity_passed is True
        mapped_feats = {item["feature"] for item in json.loads(s_rf.global_importance_json)}
        assert "tier" in mapped_feats  # aggregated from one-hot columns!

        one_pred = (
            db.query(PredictionLogRecord)
            .filter(PredictionLogRecord.batch_id == rep["batch_id"])
            .first()
        )
        assert one_pred is not None
        local = explain_single_prediction(
            db, model_id=model.id, prediction_id=one_pred.id, settings=cfg
        )
        assert local["additivity_passed"] is True
        assert local["output_scale"] == "probability"

        # LogisticRegression -> LinearExplainer (log_odds) additivity check
        _m2, v2 = train_and_register_model(
            db,
            dataset_id=ds.id,
            model_name="Rel Cls Model",
            algorithm="logistic_regression",
            settings=cfg,
        )
        run_controlled_replay(
            db,
            model_id=model.id,
            sample_size=25,
            severity="none",
            model_version_id=v2.id,
            settings=cfg,
        )
        s_lr = run_global_shap(
            db, model_id=model.id, model_version_id=v2.id, max_eval_rows=25, settings=cfg
        )
        assert s_lr.explainer_type == "LinearExplainer"
        assert s_lr.output_scale == "log_odds"
        assert s_lr.additivity_passed is True

    eng.dispose()
    reset_engine()
    eng2 = build_engine(cfg.modelguard_db_url)
    with sessionmaker(bind=eng2)() as db2:
        assert db2.query(ReliabilityRunRecord).count() == 2
        assert db2.query(ShapRunRecord).count() == 2
    eng2.dispose()


def test_regression_reliability_fairness_na_single_class_and_histgb_shap(tmp_path: Path) -> None:
    cfg = _isolated_settings(tmp_path)
    eng = build_engine(cfg.modelguard_db_url)
    Base.metadata.create_all(bind=eng)
    SessionLocal = sessionmaker(bind=eng)

    with SessionLocal() as db:
        # 1. Regression (no protected attrs -> fairness not_applicable!)
        ds_r = ingest_dataframe_as_dataset(
            db,
            df=_reg_df(),
            name="Rel Reg",
            source_type="uploaded_csv",
            source_reference="test",
            license_name="test",
            task_type="regression",
            target_column="price",
            settings=cfg,
        )
        m_r, _vr = train_and_register_model(
            db,
            dataset_id=ds_r.id,
            model_name="Rel Reg Model",
            algorithm="hist_gradient_boosting_reg",
            settings=cfg,
        )
        run_controlled_replay(
            db,
            model_id=m_r.id,
            sample_size=45,
            severity="none",
            attach_benchmark_labels=True,
            random_seed=9,
            settings=cfg,
        )
        rr = run_reliability_and_fairness(db, model_id=m_r.id, settings=cfg)
        assert rr.status == "evaluated"
        assert rr.fairness_status == "not_applicable"
        diag = json.loads(rr.diagnostics_json)
        assert len(diag["actual_vs_predicted"]) > 0
        assert len(diag["error_by_prediction_range"]) > 0

        s_hgb = run_global_shap(db, model_id=m_r.id, max_eval_rows=30, settings=cfg)
        assert s_hgb.explainer_type == "TreeExplainer"
        assert s_hgb.output_scale == "predicted_value"
        assert s_hgb.additivity_passed is True

        # 2. Single-class binary window -> ROC-AUC / PR-AUC undefined (None + warning)
        ds_c = ingest_dataframe_as_dataset(
            db,
            df=_cls_fair_df(n=200),
            name="Single Cls",
            source_type="uploaded_csv",
            source_reference="test",
            license_name="test",
            task_type="binary_classification",
            target_column="target",
            settings=cfg,
        )
        m_c, _vc = train_and_register_model(
            db,
            dataset_id=ds_c.id,
            model_name="Single Cls Model",
            algorithm="logistic_regression",
            settings=cfg,
        )
        rep_c = run_controlled_replay(
            db, model_id=m_c.id, sample_size=20, severity="none", random_seed=3, settings=cfg
        )
        preds = (
            db.query(PredictionLogRecord)
            .filter(PredictionLogRecord.batch_id == rep_c["batch_id"])
            .all()
        )
        # Attach all-zero labels -> single ground-truth class!
        attach_ground_truth_labels(
            db,
            model_id=m_c.id,
            items=[{"prediction_id": p.id, "true_label": "0"} for p in preds],
        )
        rc = run_reliability_and_fairness(db, model_id=m_c.id, settings=cfg)
        cm_metrics = json.loads(rc.metrics_json)
        assert cm_metrics["roc_auc"] is None
        assert cm_metrics["pr_auc"] is None
        assert any(
            "Single ground-truth class" in w for w in json.loads(rc.diagnostics_json)["warnings"]
        )
    eng.dispose()
