"""MLflow 3 SQLite Model Registry wrapper using safe skops serialization & SHA-256 checks."""

from __future__ import annotations

import json
import urllib.parse
from pathlib import Path
from typing import Any

from app.core.config import BACKEND_DIR, Settings, get_settings
from app.core.errors import AppError
from app.core.hashing import sha256_directory

# Strictly audited skops trusted-type allowlist. Never use pickle/cloudpickle fallback.
AUDITED_SKOPS_TRUSTED_TYPES: frozenset[str] = frozenset(
    {
        "numpy.dtype",
        "sklearn.tree._tree.Tree",
        "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
        "sklearn.calibration._CalibratedClassifier",
        "sklearn.calibration._SigmoidCalibration",
    }
)


def _resolve_backend_path(raw_path: str) -> Path:
    path = Path(raw_path)
    if not path.is_absolute():
        path = BACKEND_DIR / path
    return path.resolve()


def _normalize_mlflow_uri(raw_uri: str) -> str:
    if raw_uri.startswith("sqlite:///"):
        raw_path = raw_uri.removeprefix("sqlite:///")
        path = _resolve_backend_path(raw_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{path.as_posix()}"
    return raw_uri


def _uri_to_local_path(artifact_uri: str) -> Path:
    if artifact_uri.startswith("file://"):
        parsed = urllib.parse.urlparse(artifact_uri)
        return Path(urllib.parse.unquote(parsed.path)).resolve()
    return Path(artifact_uri).resolve()


class MLflowRegistryService:
    """Controlled interface to ModelGuard's MLflow 3 SQLite tracking & model registry."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.tracking_uri = _normalize_mlflow_uri(self.settings.modelguard_mlflow_tracking_uri)
        self.artifact_root = _resolve_backend_path(self.settings.modelguard_mlflow_artifact_root)
        self.artifact_root.mkdir(parents=True, exist_ok=True)

    def _client(self) -> Any:
        import mlflow
        from mlflow import MlflowClient

        mlflow.set_tracking_uri(self.tracking_uri)
        return MlflowClient(tracking_uri=self.tracking_uri)

    def _ensure_experiment(self, client: Any, experiment_name: str = "modelguard-registry") -> str:
        exp = client.get_experiment_by_name(experiment_name)
        if exp is not None:
            return exp.experiment_id
        return client.create_experiment(
            experiment_name,
            artifact_location=self.artifact_root.as_uri(),
        )

    def log_and_register_pipeline(
        self,
        *,
        pipeline: Any,
        mlflow_model_name: str,
        params: dict[str, Any],
        val_metrics: dict[str, Any],
        locked_test_metrics: dict[str, Any],
        tags: dict[str, str],
        trusted_types: list[str],
    ) -> dict[str, Any]:
        """Log sklearn pipeline using skops safe serialization and compute SHA-256 manifest."""
        import mlflow

        disallowed = set(trusted_types) - AUDITED_SKOPS_TRUSTED_TYPES
        if disallowed:
            raise AppError(
                code="UNSAFE_SKOPS_TYPE",
                message=f"Disallowed skops trusted type(s) requested: {sorted(disallowed)}",
                status_code=400,
            )

        client = self._client()
        exp_id = self._ensure_experiment(client)

        numeric_metrics: dict[str, float] = {}
        for prefix, metrics in (("val", val_metrics), ("locked_test", locked_test_metrics)):
            for key, val in metrics.items():
                if isinstance(val, (int, float)) and val == val:  # exclude NaN
                    numeric_metrics[f"{prefix}_{key}"] = float(val)

        with mlflow.start_run(experiment_id=exp_id) as run:
            mlflow.set_tags(tags)
            safe_params = {
                k: json.dumps(v) if isinstance(v, (dict, list)) else str(v)
                for k, v in params.items()
            }
            mlflow.log_params(safe_params)
            if numeric_metrics:
                mlflow.log_metrics(numeric_metrics)

            model_info = mlflow.sklearn.log_model(
                sk_model=pipeline,
                name="model",
                registered_model_name=mlflow_model_name,
                serialization_format="skops",
                skops_trusted_types=list(trusted_types) if trusted_types else None,
            )
            run_id = run.info.run_id
            model_uri = model_info.model_uri

        # Resolve the newly registered numeric version matching run_id
        versions = client.search_model_versions(f"name='{mlflow_model_name}'")
        matching = [v for v in versions if v.run_id == run_id]
        if not matching:
            raise AppError(
                code="MLFLOW_REGISTER_FAILED",
                message="MLflow model registration completed without a retrievable version.",
                status_code=500,
            )
        mv = sorted(matching, key=lambda v: int(v.version))[-1]

        # Resolve local artifact directory from model_uri / source for SHA-256 verification
        artifact_dir = self._resolve_model_artifact_dir(client, mv, model_uri)
        artifact_sha256 = sha256_directory(artifact_dir)

        return {
            "mlflow_run_id": run_id,
            "mlflow_version": str(mv.version),
            "mlflow_model_name": mlflow_model_name,
            "artifact_path": str(artifact_dir),
            "artifact_sha256": artifact_sha256,
            "serialization_format": "skops",
            "skops_trusted_types": list(trusted_types),
        }

    def _resolve_model_artifact_dir(self, client: Any, mv: Any, model_uri: str) -> Path:
        # In MLflow 3 logged models, mv.source may be models:/m-<id> or file:///...
        source = getattr(mv, "source", "") or ""
        if source.startswith("file://") or Path(source).exists():
            return _uri_to_local_path(source)
        # Fallback to downloading/locating via mlflow.artifacts
        import mlflow

        downloaded = mlflow.artifacts.download_artifacts(artifact_uri=model_uri)
        return Path(downloaded).resolve()

    def set_champion_alias(self, mlflow_model_name: str, mlflow_version: str) -> None:
        """Move @champion pointer strictly as the active deployment pointer."""
        client = self._client()
        client.set_registered_model_alias(
            name=mlflow_model_name,
            alias="champion",
            version=str(mlflow_version),
        )

    def get_champion_alias_version(self, mlflow_model_name: str) -> str | None:
        client = self._client()
        try:
            mv = client.get_model_version_by_alias(mlflow_model_name, "champion")
            return str(mv.version)
        except Exception:
            return None

    def verify_and_load_model(
        self,
        *,
        artifact_path: str,
        expected_sha256: str,
        trusted_types: list[str],
    ) -> dict[str, Any]:
        """Verify SHA-256 checksum manifest BEFORE deserializing via skops."""
        import skops.io

        dir_path = Path(artifact_path).resolve()
        if not dir_path.is_dir():
            return {
                "valid": False,
                "reason": "Artifact directory missing on disk.",
                "computed_sha256": None,
                "expected_sha256": expected_sha256,
            }

        computed = sha256_directory(dir_path)
        if computed != expected_sha256:
            return {
                "valid": False,
                "reason": "Artifact SHA-256 checksum mismatch — possible tampering or corruption.",
                "computed_sha256": computed,
                "expected_sha256": expected_sha256,
            }

        disallowed = set(trusted_types) - AUDITED_SKOPS_TRUSTED_TYPES
        if disallowed:
            return {
                "valid": False,
                "reason": f"Disallowed skops trusted type(s): {sorted(disallowed)}",
                "computed_sha256": computed,
                "expected_sha256": expected_sha256,
            }

        skops_file = dir_path / "model.skops"
        if not skops_file.is_file():
            return {
                "valid": False,
                "reason": "Safe model.skops artifact not found inside artifact directory.",
                "computed_sha256": computed,
                "expected_sha256": expected_sha256,
            }

        # Verify deserialization strictly via skops allowlist (never pickle).
        untrusted = skops.io.get_untrusted_types(file=str(skops_file))
        unauthorized = set(untrusted) - set(trusted_types)
        if unauthorized:
            return {
                "valid": False,
                "reason": f"Untrusted types present in model.skops: {sorted(unauthorized)}",
                "computed_sha256": computed,
                "expected_sha256": expected_sha256,
            }

        pipeline = skops.io.load(
            str(skops_file), trusted=list(trusted_types) if trusted_types else None
        )
        return {
            "valid": True,
            "reason": "SHA-256 checksum and skops trusted-type verification passed.",
            "computed_sha256": computed,
            "expected_sha256": expected_sha256,
            "serialization_format": "skops",
            "skops_file": skops_file.name,
            "_pipeline": pipeline,
        }

    def load_verified_pipeline(
        self,
        *,
        artifact_path: str,
        expected_sha256: str,
        trusted_types: list[str],
    ) -> Any:
        """Load verified sklearn pipeline after SHA-256 and skops allowlist checks."""
        result = self.verify_and_load_model(
            artifact_path=artifact_path,
            expected_sha256=expected_sha256,
            trusted_types=trusted_types,
        )
        if not result["valid"]:
            raise AppError(
                code="ARTIFACT_INTEGRITY_FAILED",
                message=str(result["reason"]),
                status_code=409,
                details={k: v for k, v in result.items() if k != "_pipeline"},
            )
        return result["_pipeline"]
