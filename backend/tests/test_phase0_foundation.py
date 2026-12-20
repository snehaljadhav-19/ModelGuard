"""Phase 0 foundation smoke tests: config security, API health, and ML stack imports."""

from __future__ import annotations

import sys

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.core.config import Settings
from app.main import create_app


def test_python_version_is_312() -> None:
    assert sys.version_info.major == 3
    assert sys.version_info.minor == 12


def test_localhost_dev_allows_empty_admin_token() -> None:
    cfg = Settings(
        _env_file=None,
        modelguard_env="development",
        modelguard_host="127.0.0.1",
        modelguard_admin_token="",
    )
    assert cfg.is_localhost_dev is True
    assert cfg.auth_required is False


def test_non_local_host_requires_admin_token() -> None:
    with pytest.raises(ValidationError, match="MODELGUARD_ADMIN_TOKEN"):
        Settings(
            _env_file=None,
            modelguard_env="development",
            modelguard_host="0.0.0.0",  # noqa: S104 - verifying non-loopback rejection
            modelguard_admin_token="",
        )


def test_production_requires_admin_token_and_rejects_wildcard_cors() -> None:
    with pytest.raises(ValidationError, match="MODELGUARD_ADMIN_TOKEN"):
        Settings(
            _env_file=None,
            modelguard_env="production",
            modelguard_host="127.0.0.1",
            modelguard_admin_token="short",  # noqa: S106 - testing short-token rejection
        )

    with pytest.raises(ValidationError, match="Wildcard CORS"):
        Settings(
            _env_file=None,
            modelguard_env="production",
            modelguard_host="127.0.0.1",
            modelguard_admin_token="a" * 32,
            modelguard_cors_origins="*",
        )


def test_health_and_system_status_endpoints() -> None:
    app = create_app()
    client = TestClient(app)

    health = client.get("/api/v1/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    status = client.get("/api/v1/system/status")
    assert status.status_code == 200
    payload = status.json()
    assert payload["ai_diagnosis_mode"] in {"deterministic_only", "gemini_assisted"}
    assert "regression" in payload["supported_tasks"]
    # Secrets must never appear in system status response
    assert "gemini_api_key" not in payload
    assert "modelguard_admin_token" not in payload


def test_ml_library_modern_api_imports() -> None:
    import fairlearn.metrics as fl_metrics
    import mlflow
    import shap
    import sklearn
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset
    from google import genai

    assert hasattr(mlflow, "MlflowClient")
    assert hasattr(fl_metrics, "MetricFrame")
    assert hasattr(shap, "TreeExplainer")
    assert hasattr(sklearn, "__version__")
    assert all(obj is not None for obj in (Report, Dataset, DataDefinition, DataDriftPreset))
    assert hasattr(genai, "Client")
