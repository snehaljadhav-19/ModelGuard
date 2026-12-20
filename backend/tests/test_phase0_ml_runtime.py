"""Phase 0 runtime compatibility checks across the Python 3.12 ML/MLOps stack.

Uses small deterministic in-memory arrays and pytest tmp_path only; leaves no
runtime database or artifact files in the repository.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp, wasserstein_distance
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def test_evidently_07_data_drift_report_runtime() -> None:
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    rng = np.random.default_rng(42)
    ref_df = pd.DataFrame(
        {
            "income": rng.normal(50.0, 10.0, size=120),
            "segment": rng.choice(["a", "b", "c"], size=120, p=[0.5, 0.3, 0.2]),
        }
    )
    cur_df = pd.DataFrame(
        {
            "income": rng.normal(75.0, 10.0, size=120),
            "segment": rng.choice(["a", "b", "c"], size=120, p=[0.2, 0.3, 0.5]),
        }
    )
    definition = DataDefinition(numerical_columns=["income"], categorical_columns=["segment"])
    ref_ds = Dataset.from_pandas(ref_df, data_definition=definition)
    cur_ds = Dataset.from_pandas(cur_df, data_definition=definition)

    result = Report(metrics=[DataDriftPreset()]).run(current_data=cur_ds, reference_data=ref_ds)
    payload = result.dict()
    assert isinstance(payload, dict)
    assert len(payload.get("metrics", [])) >= 1


def test_scipy_stats_runtime() -> None:
    rng = np.random.default_rng(7)
    a = rng.normal(0.0, 1.0, size=200)
    b = rng.normal(1.5, 1.0, size=200)
    ks_res = ks_2samp(a, b)
    assert ks_res.pvalue < 1e-10
    assert wasserstein_distance(a, b) > 1.0
    chi2, p_val, _, _ = chi2_contingency([[40, 10], [15, 35]])
    assert chi2 > 0
    assert p_val < 1e-5


def test_sklearn_fairlearn_shap_runtime() -> None:
    import shap
    from fairlearn.metrics import MetricFrame, demographic_parity_difference, selection_rate

    rng = np.random.default_rng(123)
    n = 160
    df = pd.DataFrame(
        {
            "x1": rng.normal(size=n),
            "x2": rng.normal(size=n),
            "cat": rng.choice(["low", "high"], size=n),
            "group": rng.choice(["g0", "g1"], size=n),
        }
    )
    y_cls = (df["x1"] + 0.5 * (df["cat"] == "high").astype(float) > 0.2).astype(int)
    y_reg = 2.0 * df["x1"] - 1.5 * df["x2"] + rng.normal(scale=0.1, size=n)

    pre = ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer()), ("sc", StandardScaler())]), ["x1", "x2"]),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["cat"]),
        ]
    )
    cls_pipe = Pipeline(
        [("pre", pre), ("model", RandomForestClassifier(n_estimators=12, random_state=42))]
    )
    cls_pipe.fit(df[["x1", "x2", "cat"]], y_cls)
    preds = cls_pipe.predict(df[["x1", "x2", "cat"]])

    mf = MetricFrame(
        metrics=selection_rate,
        y_true=y_cls,
        y_pred=preds,
        sensitive_features=df["group"],
    )
    assert set(mf.by_group.index) == {"g0", "g1"}
    dpd = demographic_parity_difference(y_cls, preds, sensitive_features=df["group"])
    assert 0.0 <= dpd <= 1.0

    # Regression pipeline + SHAP TreeExplainer additivity
    reg_pipe = Pipeline(
        [("pre", pre), ("model", RandomForestRegressor(n_estimators=12, random_state=42))]
    )
    reg_pipe.fit(df[["x1", "x2", "cat"]], y_reg)
    x_trans = reg_pipe.named_steps["pre"].transform(df[["x1", "x2", "cat"]].iloc[:16])
    explainer = shap.TreeExplainer(reg_pipe.named_steps["model"])
    shap_vals = explainer.shap_values(x_trans)
    expected = np.asarray(explainer.expected_value).item()
    recon = expected + shap_vals.sum(axis=1)
    actual = reg_pipe.named_steps["model"].predict(x_trans)
    assert np.max(np.abs(recon - actual)) < 1e-4


def test_mlflow_3_sqlite_registry_and_alias_runtime(tmp_path: Path) -> None:
    import mlflow
    from mlflow import MlflowClient

    db_path = (tmp_path / "mlflow_test.db").resolve()
    artifact_dir = (tmp_path / "mlruns").resolve()
    tracking_uri = f"sqlite:///{db_path.as_posix()}"

    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    exp_id = client.create_experiment("phase0-smoke", artifact_location=artifact_dir.as_uri())

    rng = np.random.default_rng(42)
    x = rng.normal(size=(40, 2))
    y = (x[:, 0] > 0).astype(int)
    model = RandomForestClassifier(n_estimators=5, random_state=42).fit(x, y)

    with mlflow.start_run(experiment_id=exp_id) as run:
        mlflow.log_metric("smoke_metric", 1.0)
        mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            registered_model_name="phase0-smoke-model",
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )
        run_id = run.info.run_id

    versions = client.search_model_versions("name='phase0-smoke-model'")
    assert len(versions) == 1
    version_num = versions[0].version
    client.set_registered_model_alias("phase0-smoke-model", "champion", version_num)

    mv = client.get_model_version_by_alias("phase0-smoke-model", "champion")
    assert mv.run_id == run_id
    loaded = mlflow.sklearn.load_model(
        "models:/phase0-smoke-model@champion",
    )
    assert loaded.predict(x[:3]).shape == (3,)
