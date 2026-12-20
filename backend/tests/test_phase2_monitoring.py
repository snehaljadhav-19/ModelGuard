"""Phase 2 tests: Live Monitoring, target stripping, bounded drift, labels, SSE & persistence."""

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
from app.db.models import LabelRevisionLogRecord, PredictionLogRecord
from app.db.session import Base, build_engine, reset_engine
from app.services.datasets import ingest_dataframe_as_dataset
from app.services.events import MonitoringEventBroker
from app.services.ml_pipeline import train_and_register_model
from app.services.monitoring import (
    attach_ground_truth_labels,
    compute_monitoring_summary,
    run_controlled_replay,
    run_csv_batch_prediction,
    run_predictions,
)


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


def _cls_df(n: int = 240) -> pd.DataFrame:
    rng = np.random.default_rng(11)
    df = pd.DataFrame(
        {
            "age": rng.integers(22, 65, size=n).astype(float),
            "income": rng.normal(60_000, 15_000, size=n).clip(min=5_000),
            "segment": rng.choice(["prime", "near", "sub"], size=n),
        }
    )
    logit = (df["income"] - 60_000) / 14_000 + (df["segment"] == "prime") * 0.6
    df["target"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return df


def _reg_df(n: int = 240) -> pd.DataFrame:
    rng = np.random.default_rng(22)
    df = pd.DataFrame(
        {
            "Latitude": rng.uniform(33.0, 41.0, size=n),
            "MedInc": rng.uniform(1.5, 10.0, size=n),
            "HouseAge": rng.integers(2, 50, size=n).astype(float),
        }
    )
    df["MedHouseVal"] = (0.45 * df["MedInc"] + 0.01 * df["HouseAge"] + rng.normal(0, 0.2, n)).clip(
        lower=0.3
    )
    return df


def test_alembic_phase2_migration_cycle(tmp_path: Path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'mig2.db').as_posix()}"
    backend_root = Path(__file__).resolve().parents[1]
    alembic_cfg = Config(str(backend_root / "alembic.ini"))
    alembic_cfg.set_main_option("script_location", str(backend_root / "alembic"))
    alembic_cfg.set_main_option("sqlalchemy.url", db_url)

    command.upgrade(alembic_cfg, "head")
    eng = build_engine(db_url)
    tables = set(inspect(eng).get_table_names())
    assert {
        "monitoring_batches",
        "prediction_logs",
        "ground_truth_labels",
        "label_revision_logs",
    }.issubset(tables)
    eng.dispose()

    command.downgrade(alembic_cfg, "0001_phase1_registry_core")
    eng2 = build_engine(db_url)
    tables2 = set(inspect(eng2).get_table_names())
    assert "prediction_logs" not in tables2
    assert "models" in tables2
    eng2.dispose()

    command.upgrade(alembic_cfg, "head")


def test_monitoring_classification_labels_replay_and_version_persistence(tmp_path: Path) -> None:
    cfg = _isolated_settings(tmp_path)
    eng = build_engine(cfg.modelguard_db_url)
    Base.metadata.create_all(bind=eng)
    SessionLocal = sessionmaker(bind=eng)

    with SessionLocal() as db:
        ds = ingest_dataframe_as_dataset(
            db,
            df=_cls_df(),
            name="Mon Cls",
            source_type="uploaded_csv",
            source_reference="test",
            license_name="test",
            task_type="binary_classification",
            target_column="target",
            settings=cfg,
        )
        locked_before = (Path(ds.storage_dir) / "locked_test.parquet").read_bytes()
        model, v1 = train_and_register_model(
            db,
            dataset_id=ds.id,
            model_name="Mon Cls Model",
            algorithm="logistic_regression",
            settings=cfg,
        )

        # Single prediction with target accidentally included -> stripped & warned!
        batch, logs = run_predictions(
            db,
            model_id=model.id,
            records=[{"age": 35, "income": 70000, "segment": "prime", "target": 1}],
            source_type="production",
            ingestion_mode="single",
            settings=cfg,
        )
        assert batch.target_column_ignored is True
        assert logs[0].status == "succeeded"
        assert "target" not in json.loads(logs[0].features_json)

        # CSV batch with missing value, unseen category, and 1 malformed numeric row
        csv_bytes = (
            b"age,income,segment\n30,,prime\n40,55000,brand_new_seg\nNOT_A_NUM,50000,near\n"
        )
        batch2, logs2 = run_csv_batch_prediction(
            db,
            model_id=model.id,
            filename="prod.csv",
            raw_bytes=csv_bytes,
            source_type="production",
            settings=cfg,
        )
        assert batch2.succeeded_count == 2
        assert batch2.failed_count == 1
        assert batch2.missing_value_rows == 1
        assert batch2.unseen_category_rows == 1
        assert batch2.batch_processing_ms >= 0.0

        # Without verified labels -> metrics MUST be pending_labels
        sum_unlabeled = compute_monitoring_summary(db, model_id=model.id)
        assert sum_unlabeled["live_performance"]["status"] == "pending_labels"
        assert sum_unlabeled["live_performance"]["metrics"] is None
        assert sum_unlabeled["prediction_failure_count"] == 1

        # Attach label, test duplicate rejection, then auditable correction
        pid = logs[0].id
        r1 = attach_ground_truth_labels(
            db, model_id=model.id, items=[{"prediction_id": pid, "true_label": "1"}]
        )
        assert r1["attached_count"] == 1
        r_dup = attach_ground_truth_labels(
            db, model_id=model.id, items=[{"prediction_id": pid, "true_label": "0"}]
        )
        assert r_dup["rejected_duplicates"] == 1
        r_corr = attach_ground_truth_labels(
            db,
            model_id=model.id,
            items=[{"prediction_id": pid, "true_label": "0"}],
            allow_correction=True,
            reason="Verified chargeback reversal.",
        )
        assert r_corr["corrected_count"] == 1
        revs = (
            db.query(LabelRevisionLogRecord)
            .filter(LabelRevisionLogRecord.prediction_id == pid)
            .all()
        )
        assert [r.action for r in revs] == ["attached", "corrected"]

        # Controlled drift replay (severe) MUST block unchanged historical labels
        rep_drift = run_controlled_replay(
            db,
            model_id=model.id,
            sample_size=25,
            severity="severe",
            shift_types=["numeric_shift", "missingness_spike", "unseen_category"],
            attach_benchmark_labels=True,
            random_seed=42,
            settings=cfg,
        )
        assert rep_drift["source_type"] == "simulated_drift"
        assert rep_drift["labels_attached"] == 0
        assert rep_drift["labels_blocked_reason"] is not None

        # Direct label attach to simulated_drift prediction MUST be rejected
        sim_pred = (
            db.query(PredictionLogRecord)
            .filter(PredictionLogRecord.batch_id == rep_drift["batch_id"])
            .first()
        )
        assert sim_pred is not None
        r_sim = attach_ground_truth_labels(
            db,
            model_id=model.id,
            items=[{"prediction_id": sim_pred.id, "true_label": "1"}],
        )
        assert r_sim["rejected_synthetic"] == 1

        # Reproducible seed check on unmodified benchmark_replay
        rep_clean = run_controlled_replay(
            db,
            model_id=model.id,
            sample_size=20,
            severity="none",
            attach_benchmark_labels=True,
            random_seed=42,
            settings=cfg,
        )
        assert rep_clean["source_type"] == "benchmark_replay"
        assert rep_clean["labels_attached"] == 20

        # Train v2 -> historical v1 logs MUST persist across version changes
        _m, v2 = train_and_register_model(
            db,
            dataset_id=ds.id,
            model_name="Mon Cls Model",
            algorithm="random_forest_clf",
            settings=cfg,
        )
        run_controlled_replay(
            db,
            model_id=model.id,
            sample_size=15,
            severity="none",
            model_version_id=v2.id,
            random_seed=9,
            settings=cfg,
        )
        all_sum = compute_monitoring_summary(db, model_id=model.id)
        v1_sum = compute_monitoring_summary(db, model_id=model.id, model_version_id=v1.id)
        v2_sum = compute_monitoring_summary(db, model_id=model.id, model_version_id=v2.id)
        assert (
            all_sum["total_predictions"]
            == v1_sum["total_predictions"] + v2_sum["total_predictions"]
        )
        assert all_sum["live_performance"]["status"] == "evaluated"
        assert all_sum["source_breakdown"]["simulated_drift"] == 25

        # locked_test parquet MUST be byte-for-byte unmodified
        assert (Path(ds.storage_dir) / "locked_test.parquet").read_bytes() == locked_before

    eng.dispose()
    reset_engine()


def test_monitoring_regression_and_physical_bounds(tmp_path: Path) -> None:
    cfg = _isolated_settings(tmp_path)
    eng = build_engine(cfg.modelguard_db_url)
    Base.metadata.create_all(bind=eng)
    SessionLocal = sessionmaker(bind=eng)

    with SessionLocal() as db:
        ds = ingest_dataframe_as_dataset(
            db,
            df=_reg_df(),
            name="Mon Reg",
            source_type="uploaded_csv",
            source_reference="test",
            license_name="test",
            task_type="regression",
            target_column="MedHouseVal",
            settings=cfg,
        )
        model, _v = train_and_register_model(
            db, dataset_id=ds.id, model_name="Mon Reg Model", algorithm="ridge", settings=cfg
        )
        rep = run_controlled_replay(
            db,
            model_id=model.id,
            sample_size=25,
            severity="severe",
            shift_types=["numeric_shift"],
            random_seed=12,
            settings=cfg,
        )
        # Verify Latitude stays physically bounded within California [32.5, 42.0]
        sim_rows = (
            db.query(PredictionLogRecord)
            .filter(PredictionLogRecord.batch_id == rep["batch_id"])
            .all()
        )
        for row in sim_rows:
            feats = json.loads(row.features_json)
            assert 32.5 <= feats["Latitude"] <= 42.0
            assert feats["MedInc"] >= 0.0
            assert 1.0 <= feats["HouseAge"] <= 52.0

        # Verified unmodified replay computes real MAE / RMSE / R²
        run_controlled_replay(
            db,
            model_id=model.id,
            sample_size=25,
            severity="none",
            attach_benchmark_labels=True,
            random_seed=12,
            settings=cfg,
        )
        summary = compute_monitoring_summary(db, model_id=model.id)
        assert summary["live_performance"]["status"] == "evaluated"
        assert summary["live_performance"]["metrics"]["mae"] >= 0.0
        assert summary["live_performance"]["metrics"]["rmse"] >= 0.0
        assert len(summary["prediction_distribution"]) >= 1
    eng.dispose()


def test_sse_broker_monotonic_replay_no_duplicates() -> None:
    broker = MonitoringEventBroker(history_size=10)
    e1 = broker.publish("m1", "batch_completed", {"n": 1})
    e2 = broker.publish("m1", "batch_completed", {"n": 2})
    e3 = broker.publish("m2", "batch_completed", {"n": 3})
    assert e1.event_id < e2.event_id < e3.event_id
    missed = broker.replay_since(e1.event_id, model_id="m1")
    assert [e.event_id for e in missed] == [e2.event_id]
