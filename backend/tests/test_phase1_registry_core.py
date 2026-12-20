"""Phase 1 tests: Alembic migrations, leakage prevention, skops registry, security & API."""

from __future__ import annotations

import json
from pathlib import Path
from urllib.error import URLError

import numpy as np
import pandas as pd
import pytest
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import inspect, text
from sqlalchemy.orm import sessionmaker

from alembic import command
from app.core.config import Settings, get_settings
from app.core.hashing import canonical_row_hashes
from app.db.models import DeploymentEventRecord, ModelVersionRecord
from app.db.session import build_engine, get_db, reset_engine
from app.main import create_app
from app.services.datasets import ingest_csv_upload, ingest_dataframe_as_dataset
from app.services.ml_pipeline import (
    ALGORITHM_CATALOG,
    build_preprocessor,
    promote_or_rollback_version,
    train_and_register_model,
)
from app.services.registry import MLflowRegistryService


def _make_isolated_settings(tmp_path: Path, admin_token: str = "") -> Settings:
    return Settings(
        _env_file=None,
        modelguard_env="development",
        modelguard_host="127.0.0.1",
        modelguard_admin_token=admin_token,
        modelguard_db_url=f"sqlite:///{(tmp_path / 'modelguard.db').as_posix()}",
        modelguard_mlflow_tracking_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
        modelguard_mlflow_artifact_root=str(tmp_path / "mlruns"),
        modelguard_artifacts_dir=str(tmp_path / "artifacts"),
        modelguard_raw_data_dir=str(tmp_path / "raw"),
    )


def _synthetic_cls_df(
    n: int = 240, *, with_dups: bool = False, with_entity: bool = False, with_ts: bool = False
) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    df = pd.DataFrame(
        {
            "income": rng.normal(60_000, 15_000, size=n),
            "age": rng.integers(20, 70, size=n).astype(float),
            "segment": rng.choice(["prime", "near", "sub"], size=n),
            "sex": rng.choice(["F", "M"], size=n),
        }
    )
    # Inject missing values to verify imputer path
    df.loc[[1, 5, 11], "income"] = np.nan
    df.loc[[2, 7], "segment"] = None
    logit = (df["income"].fillna(60_000) - 60_000) / 12_000 + (df["segment"] == "prime") * 0.7
    prob = 1.0 / (1.0 + np.exp(-logit))
    df["target"] = (rng.random(size=n) < prob).astype(int)
    if with_entity:
        df["customer_id"] = [f"C{i % 40}" for i in range(n)]
    if with_ts:
        df["event_time"] = pd.date_range("2025-01-01", periods=n, freq="D").astype(str)
    if with_dups:
        df = pd.concat([df, df.iloc[:15]], ignore_index=True)
    return df


def _synthetic_reg_df(n: int = 220) -> pd.DataFrame:
    rng = np.random.default_rng(99)
    df = pd.DataFrame(
        {
            "sqft": rng.normal(1800, 400, size=n),
            "rooms": rng.integers(2, 8, size=n).astype(float),
            "neighborhood": rng.choice(["north", "south", "west"], size=n),
        }
    )
    df.loc[[3, 9], "sqft"] = np.nan
    df["price"] = 0.25 * df["sqft"].fillna(1800) + 18 * df["rooms"] + rng.normal(0, 15, size=n)
    return df


def test_alembic_upgrade_downgrade_cycle(tmp_path: Path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'mig.db').as_posix()}"
    backend_root = Path(__file__).resolve().parents[1]
    alembic_cfg = Config(str(backend_root / "alembic.ini"))
    alembic_cfg.set_main_option("script_location", str(backend_root / "alembic"))
    alembic_cfg.set_main_option("sqlalchemy.url", db_url)

    command.upgrade(alembic_cfg, "head")
    eng = build_engine(db_url)
    insp = inspect(eng)
    expected = {"datasets", "models", "model_versions", "deployment_events", "audit_logs"}
    assert expected.issubset(set(insp.get_table_names()))
    with eng.connect() as conn:
        mode = conn.execute(text("PRAGMA journal_mode")).scalar_one()
        assert str(mode).lower() == "wal"
    eng.dispose()

    command.downgrade(alembic_cfg, "base")
    eng2 = build_engine(db_url)
    assert not expected.intersection(set(inspect(eng2).get_table_names()))
    eng2.dispose()

    command.upgrade(alembic_cfg, "head")


def test_dedup_entity_and_temporal_leakage_prevention(tmp_path: Path) -> None:
    cfg = _make_isolated_settings(tmp_path)
    eng = build_engine(cfg.modelguard_db_url)
    from app.db.session import Base

    Base.metadata.create_all(bind=eng)
    SessionLocal = sessionmaker(bind=eng)

    with SessionLocal() as db:
        # 1. Exact duplicates removed pre-split
        ds_dup = ingest_dataframe_as_dataset(
            db,
            df=_synthetic_cls_df(with_dups=True),
            name="Dup Check",
            source_type="uploaded_csv",
            source_reference="test",
            license_name="test",
            task_type="binary_classification",
            target_column="target",
            sensitive_columns=["sex"],
            settings=cfg,
        )
        assert ds_dup.duplicates_removed == 15
        assert json.loads(ds_dup.split_summary_json)["row_hash_overlap_verified_zero"] is True

        # 2. Entity-grouped split ensures zero customer_id overlap
        ds_ent = ingest_dataframe_as_dataset(
            db,
            df=_synthetic_cls_df(with_entity=True),
            name="Entity Check",
            source_type="uploaded_csv",
            source_reference="test",
            license_name="test",
            task_type="binary_classification",
            target_column="target",
            entity_column="customer_id",
            settings=cfg,
        )
        assert ds_ent.split_strategy == "entity_grouped"
        assert json.loads(ds_ent.split_summary_json)["entity_overlap_verified_zero"] is True
        seen_entities: list[set[str]] = []
        for sname in ("train", "val", "locked_test", "monitoring_pool"):
            part = pd.read_parquet(Path(ds_ent.storage_dir) / f"{sname}.parquet")
            seen_entities.append(set(part["customer_id"].astype(str)))
        for i in range(4):
            for j in range(i + 1, 4):
                assert seen_entities[i].isdisjoint(seen_entities[j])

        # 3. Temporal split strictly preserves chronological order
        ds_ts = ingest_dataframe_as_dataset(
            db,
            df=_synthetic_cls_df(with_ts=True),
            name="Temporal Check",
            source_type="uploaded_csv",
            source_reference="test",
            license_name="test",
            task_type="binary_classification",
            target_column="target",
            timestamp_column="event_time",
            settings=cfg,
        )
        assert ds_ts.split_strategy == "temporal_chronological"
        tr = pd.read_parquet(Path(ds_ts.storage_dir) / "train.parquet")
        va = pd.read_parquet(Path(ds_ts.storage_dir) / "val.parquet")
        te = pd.read_parquet(Path(ds_ts.storage_dir) / "locked_test.parquet")
        mo = pd.read_parquet(Path(ds_ts.storage_dir) / "monitoring_pool.parquet")
        assert tr["event_time"].max() < va["event_time"].min()
        assert va["event_time"].max() < te["event_time"].min()
        assert te["event_time"].max() < mo["event_time"].min()
        # Verify canonical hashes disjoint
        assert set(canonical_row_hashes(tr)).isdisjoint(set(canonical_row_hashes(te)))
    eng.dispose()


def test_preprocessor_fitted_exclusively_on_train_split() -> None:
    df = _synthetic_reg_df(n=200)
    train_df = df.iloc[:120]
    pre = build_preprocessor(["sqft", "rooms"], ["neighborhood"])
    pre.fit(train_df[["sqft", "rooms", "neighborhood"]])
    num_pipe = pre.named_transformers_["num"]
    scaler = num_pipe.named_steps["scaler"]
    imp_train = train_df["sqft"].fillna(train_df["sqft"].median())
    assert abs(float(scaler.mean_[0]) - float(imp_train.mean())) < 1e-9
    # Full dataset mean differs from train mean
    assert abs(float(scaler.mean_[0]) - float(df["sqft"].fillna(df["sqft"].median()).mean())) > 1e-3


def test_invalid_csv_uploads_rejected(tmp_path: Path) -> None:
    cfg = _make_isolated_settings(tmp_path)
    eng = build_engine(cfg.modelguard_db_url)
    from app.db.session import Base

    Base.metadata.create_all(bind=eng)
    SessionLocal = sessionmaker(bind=eng)

    with SessionLocal() as db:
        with pytest.raises(Exception, match="Only .csv"):
            ingest_csv_upload(
                db,
                filename="bad.exe",
                raw_bytes=b"x,y\n1,2",
                name="Bad",
                task_type="regression",
                target_column="y",
                settings=cfg,
            )
        with pytest.raises(Exception, match="empty"):
            ingest_csv_upload(
                db,
                filename="empty.csv",
                raw_bytes=b"",
                name="Empty",
                task_type="regression",
                target_column="y",
                settings=cfg,
            )
        with pytest.raises(Exception, match="Target column"):
            ingest_csv_upload(
                db,
                filename="notarget.csv",
                raw_bytes=b"a,b\n" + b"1,2\n" * 50,
                name="NoTarget",
                task_type="regression",
                target_column="missing",
                settings=cfg,
            )
        const_csv = ("a,y\n" + "\n".join(f"{i},1" for i in range(60))).encode()
        with pytest.raises(Exception, match="2 distinct classes"):
            ingest_csv_upload(
                db,
                filename="const.csv",
                raw_bytes=const_csv,
                name="Const",
                task_type="binary_classification",
                target_column="y",
                settings=cfg,
            )
        non_num = ("a,y\n" + "\n".join(f"{i},cat_{i % 2}" for i in range(60))).encode()
        with pytest.raises(Exception, match="strictly numeric"):
            ingest_csv_upload(
                db,
                filename="nonnum.csv",
                raw_bytes=non_num,
                name="NonNum",
                task_type="regression",
                target_column="y",
                settings=cfg,
            )
    eng.dispose()


def test_classification_regression_skops_versions_rollback_tamper_and_restart(
    tmp_path: Path,
) -> None:
    cfg = _make_isolated_settings(tmp_path)
    eng = build_engine(cfg.modelguard_db_url)
    from app.db.session import Base

    Base.metadata.create_all(bind=eng)
    SessionLocal = sessionmaker(bind=eng)

    with SessionLocal() as db:
        ds_cls = ingest_dataframe_as_dataset(
            db,
            df=_synthetic_cls_df(n=200),
            name="Test Cls",
            source_type="uploaded_csv",
            source_reference="test",
            license_name="test",
            task_type="binary_classification",
            target_column="target",
            sensitive_columns=["sex"],
            settings=cfg,
        )
        ds_reg = ingest_dataframe_as_dataset(
            db,
            df=_synthetic_reg_df(n=200),
            name="Test Reg",
            source_type="uploaded_csv",
            source_reference="test",
            license_name="test",
            task_type="regression",
            target_column="price",
            settings=cfg,
        )

        # Verify ALL 8 algorithms serialize & verify cleanly with skops allowlist!
        for algo_key, spec in ALGORITHM_CATALOG.items():
            ds = ds_reg if spec["task_family"] == "regression" else ds_cls
            model_name = "Clf Suite" if spec["task_family"] == "classification" else "Reg Suite"
            _m, ver = train_and_register_model(
                db,
                dataset_id=ds.id,
                model_name=model_name,
                algorithm=algo_key,
                settings=cfg,
            )
            check = MLflowRegistryService(cfg).verify_and_load_model(
                artifact_path=ver.artifact_path,
                expected_sha256=ver.artifact_sha256,
                trusted_types=json.loads(ver.skops_trusted_types_json),
            )
            assert check["valid"] is True, f"{algo_key} failed skops verify: {check}"

        # Test immutable promotion & rollback lineage on Clf Suite
        versions = (
            db.query(ModelVersionRecord)
            .filter(ModelVersionRecord.mlflow_model_name == "clf-suite")
            .order_by(ModelVersionRecord.version_number.asc())
            .all()
        )
        assert len(versions) == 4
        v1, v2 = versions[0], versions[1]
        assert v1.is_active_champion is True

        promote_or_rollback_version(
            db,
            model_id=v1.model_id,
            target_version_id=v2.id,
            event_type="promote",
            reason="Candidate v2 check",
            actor="tester",
            settings=cfg,
        )
        promote_or_rollback_version(
            db,
            model_id=v1.model_id,
            target_version_id=v1.id,
            event_type="rollback",
            reason="Rollback test to v1",
            actor="tester",
            settings=cfg,
        )
        events = (
            db.query(DeploymentEventRecord)
            .filter(DeploymentEventRecord.model_id == v1.model_id)
            .all()
        )
        assert [e.event_type for e in events] == ["initial_register", "promote", "rollback"]

        # Tamper detection test on v3 artifact
        v3 = versions[2]
        tamper_file = Path(v3.artifact_path) / "model.skops"
        tamper_file.write_bytes(tamper_file.read_bytes() + b"corrupt")
        tamper_check = MLflowRegistryService(cfg).verify_and_load_model(
            artifact_path=v3.artifact_path,
            expected_sha256=v3.artifact_sha256,
            trusted_types=json.loads(v3.skops_trusted_types_json),
        )
        assert tamper_check["valid"] is False
        assert "checksum mismatch" in tamper_check["reason"].lower()

        clf_model_id = v1.model_id

    # Simulate restart with fresh engine
    eng.dispose()
    reset_engine()
    eng_restart = build_engine(cfg.modelguard_db_url)
    with sessionmaker(bind=eng_restart)() as db2:
        persisted = (
            db2.query(ModelVersionRecord)
            .filter(
                ModelVersionRecord.model_id == clf_model_id,
                ModelVersionRecord.is_active_champion.is_(True),
            )
            .one()
        )
        assert persisted.version_number == 1
        alias_ver = MLflowRegistryService(cfg).get_champion_alias_version("clf-suite")
        assert alias_ver == persisted.mlflow_version
    eng_restart.dispose()


def test_api_auth_guard_when_token_configured(tmp_path: Path) -> None:
    secret_token = "phase1-test-strong-token-123456"  # noqa: S105 - synthetic test token
    cfg = _make_isolated_settings(tmp_path, admin_token=secret_token)
    eng = build_engine(cfg.modelguard_db_url)
    from app.db.session import Base

    Base.metadata.create_all(bind=eng)
    SessionLocal = sessionmaker(bind=eng)

    def _override_db():
        with SessionLocal() as db:
            yield db

    app = create_app()
    app.dependency_overrides[get_settings] = lambda: cfg
    app.dependency_overrides[get_db] = _override_db
    client = TestClient(app)

    # Registry reads now require the same configured token as mutations.
    assert client.get("/api/v1/models").status_code == 401
    assert client.get("/api/v1/models", headers={"X-ModelGuard-Token": "wrong"}).status_code == 403
    assert (
        client.get("/api/v1/models", headers={"X-ModelGuard-Token": secret_token}).status_code
        == 200
    )
    assert client.get("/api/v1/health").status_code == 200

    # Mutating endpoint rejects missing/wrong tokens
    assert client.post("/api/v1/datasets/seed-benchmarks", json={"keys": []}).status_code == 401
    assert (
        client.post(
            "/api/v1/datasets/seed-benchmarks",
            json={"keys": []},
            headers={"X-ModelGuard-Token": "wrong"},
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/api/v1/datasets/seed-benchmarks",
            json={"keys": []},
            headers={"X-ModelGuard-Token": secret_token},
        ).status_code
        == 200
    )
    eng.dispose()


def test_benchmark_source_unavailable_is_actionable(tmp_path: Path, monkeypatch) -> None:
    from app.core.errors import AppError
    from app.services import datasets

    cfg = _make_isolated_settings(tmp_path)
    eng = build_engine(cfg.modelguard_db_url)
    from app.db.session import Base

    Base.metadata.create_all(bind=eng)

    def unavailable(*_args, **_kwargs):
        raise URLError("source offline")

    monkeypatch.setattr(datasets, "load_benchmark_dataframe", unavailable)
    try:
        with sessionmaker(bind=eng)() as db:
            with pytest.raises(AppError) as exc:
                datasets.seed_benchmark_dataset(db, "california_housing", settings=cfg)
            assert exc.value.status_code == 503
            assert exc.value.code == "BENCHMARK_SOURCE_UNAVAILABLE"
            assert "upload a labeled CSV" in exc.value.message
    finally:
        eng.dispose()
