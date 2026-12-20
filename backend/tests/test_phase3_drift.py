"""Phase 3 tests: Drift Engine, BH-FDR, edge cases, dedup, prediction drift & Evidently."""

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
from app.db.models import DriftRunRecord, FeatureDriftResultRecord
from app.db.session import Base, build_engine, reset_engine
from app.services.datasets import ingest_dataframe_as_dataset
from app.services.drift import bh_fdr_adjust, run_drift_check
from app.services.ml_pipeline import train_and_register_model
from app.services.monitoring import run_controlled_replay, run_predictions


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


def test_alembic_phase3_migration_cycle(tmp_path: Path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'mig3.db').as_posix()}"
    backend_root = Path(__file__).resolve().parents[1]
    alembic_cfg = Config(str(backend_root / "alembic.ini"))
    alembic_cfg.set_main_option("script_location", str(backend_root / "alembic"))
    alembic_cfg.set_main_option("sqlalchemy.url", db_url)

    command.upgrade(alembic_cfg, "head")
    eng = build_engine(db_url)
    assert {"drift_runs", "feature_drift_results"}.issubset(set(inspect(eng).get_table_names()))
    eng.dispose()

    command.downgrade(alembic_cfg, "0002_phase2_monitoring")
    eng2 = build_engine(db_url)
    assert "drift_runs" not in set(inspect(eng2).get_table_names())
    assert "prediction_logs" in set(inspect(eng2).get_table_names())
    eng2.dispose()

    command.upgrade(alembic_cfg, "head")


def test_bh_fdr_exactness_and_none_handling() -> None:
    adjusted = bh_fdr_adjust([0.001, 0.02, None, 0.04, 0.8])
    assert adjusted[2] is None
    assert adjusted[0] == 0.004
    assert adjusted[1] == 0.04
    assert adjusted[3] == 0.05333333
    assert adjusted[4] == 0.8


def test_drift_scenarios_edge_cases_dedup_and_persistence(tmp_path: Path) -> None:
    cfg = _isolated_settings(tmp_path)
    eng = build_engine(cfg.modelguard_db_url)
    Base.metadata.create_all(bind=eng)
    SessionLocal = sessionmaker(bind=eng)

    rng = np.random.default_rng(7)
    n = 360
    df = pd.DataFrame(
        {
            "income": rng.normal(60_000, 10_000, size=n).clip(min=10_000),
            "age": rng.integers(25, 60, size=n).astype(float),
            "const_feat": np.ones(n),
            "segment": rng.choice(["prime", "near", "sub"], size=n, p=[0.5, 0.35, 0.15]),
        }
    )
    logit = (df["income"] - 60_000) / 10_000 + (df["segment"] == "prime") * 0.5
    df["target"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

    with SessionLocal() as db:
        ds = ingest_dataframe_as_dataset(
            db,
            df=df,
            name="Drift Cls",
            source_type="uploaded_csv",
            source_reference="test",
            license_name="test",
            task_type="binary_classification",
            target_column="target",
            settings=cfg,
        )
        model, v1 = train_and_register_model(
            db,
            dataset_id=ds.id,
            model_name="Drift Cls Model",
            algorithm="logistic_regression",
            settings=cfg,
        )

        # 1. Small sample (n=15 < 30) -> insufficient_evidence
        run_small_batch = run_controlled_replay(
            db,
            model_id=model.id,
            sample_size=15,
            severity="none",
            random_seed=1,
            settings=cfg,
        )
        assert run_small_batch["succeeded_count"] == 15
        d_small = run_drift_check(
            db,
            model_id=model.id,
            source_type="benchmark_replay",
            generate_evidently=False,
            settings=cfg,
        )
        assert d_small.overall_status == "insufficient_evidence"
        assert d_small.features_insufficient == 4

        # 2. Clean unmodified replay (n=50) -> no_significant_drift + constant feature N/A
        run_controlled_replay(
            db,
            model_id=model.id,
            sample_size=50,
            severity="none",
            attach_benchmark_labels=True,
            random_seed=42,
            settings=cfg,
        )
        d_clean = run_drift_check(
            db,
            model_id=model.id,
            source_type="benchmark_replay",
            generate_evidently=True,
            settings=cfg,
        )
        assert d_clean.overall_status == "no_significant_drift"
        const_res = (
            db.query(FeatureDriftResultRecord)
            .filter(
                FeatureDriftResultRecord.drift_run_id == d_clean.id,
                FeatureDriftResultRecord.feature_name == "const_feat",
            )
            .one()
        )
        assert const_res.status == "not_applicable"
        assert d_clean.evidently_report_path is not None
        assert Path(d_clean.evidently_report_path).is_file()
        assert json.loads(d_clean.performance_delta_json)["status"] == "evaluated"

        # 3. Severe simulated drift (numeric + missingness + unseen category) -> drift_detected
        #    AND pending_labels for performance_delta (never uses historical sim labels!)
        run_controlled_replay(
            db,
            model_id=model.id,
            sample_size=50,
            severity="severe",
            shift_types=["numeric_shift", "missingness_spike", "unseen_category"],
            attach_benchmark_labels=True,
            random_seed=99,
            settings=cfg,
        )
        d_sev = run_drift_check(
            db,
            model_id=model.id,
            source_type="simulated_drift",
            generate_evidently=True,
            settings=cfg,
        )
        assert d_sev.overall_status == "drift_detected"
        assert d_sev.features_drifted >= 2
        assert json.loads(d_sev.performance_delta_json)["status"] == "pending_labels"
        assert json.loads(d_sev.concept_drift_assessment_json)["status"] == "pending_labels"
        seg_res = (
            db.query(FeatureDriftResultRecord)
            .filter(
                FeatureDriftResultRecord.drift_run_id == d_sev.id,
                FeatureDriftResultRecord.feature_name == "segment",
            )
            .one()
        )
        assert seg_res.unseen_category_rate > 0.0
        assert seg_res.status == "drift_detected"

        # 4. Duplicate replay protection: 40 identical rows MUST dedup to 1 unique row!
        single_row = {"income": 65000.0, "age": 35.0, "const_feat": 1.0, "segment": "prime"}
        run_predictions(
            db,
            model_id=model.id,
            records=[single_row] * 40,
            source_type="production",
            ingestion_mode="csv_batch",
            settings=cfg,
        )
        d_dup = run_drift_check(
            db,
            model_id=model.id,
            source_type="production",
            generate_evidently=False,
            settings=cfg,
        )
        assert d_dup.raw_sample_size == 40
        assert d_dup.unique_sample_size == 1
        assert d_dup.dedup_removed_count == 39
        assert d_dup.overall_status == "insufficient_evidence"

        # 5. Model-version isolation: train v2 -> v2 has zero drift history yet
        _m, v2 = train_and_register_model(
            db,
            dataset_id=ds.id,
            model_name="Drift Cls Model",
            algorithm="random_forest_clf",
            settings=cfg,
        )
        v1_runs = db.query(DriftRunRecord).filter(DriftRunRecord.model_version_id == v1.id).count()
        v2_runs = db.query(DriftRunRecord).filter(DriftRunRecord.model_version_id == v2.id).count()
        assert v1_runs == 4
        assert v2_runs == 0

    eng.dispose()
    reset_engine()
    eng2 = build_engine(cfg.modelguard_db_url)
    with sessionmaker(bind=eng2)() as db2:
        assert db2.query(DriftRunRecord).count() == 4
    eng2.dispose()
