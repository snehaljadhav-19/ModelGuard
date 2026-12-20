"""Application configuration with strict environment-aware security checks."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
BACKEND_DIR = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_DIR.parent


class Settings(BaseSettings):
    """Typed runtime settings loaded from environment / project .env."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    modelguard_env: Literal["development", "staging", "production"] = "development"
    modelguard_host: str = "127.0.0.1"
    modelguard_port: int = Field(default=8000, ge=1, le=65535)
    modelguard_cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    modelguard_admin_token: str = ""

    modelguard_db_url: str = f"sqlite:///{(BACKEND_DIR / 'data' / 'modelguard.db').as_posix()}"
    modelguard_mlflow_tracking_uri: str = (
        f"sqlite:///{(BACKEND_DIR / 'data' / 'mlflow.db').as_posix()}"
    )
    modelguard_mlflow_artifact_root: str = str(BACKEND_DIR / "data" / "mlruns")
    modelguard_artifacts_dir: str = str(BACKEND_DIR / "data" / "artifacts")
    modelguard_raw_data_dir: str = str(BACKEND_DIR / "data" / "raw")

    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"

    modelguard_max_upload_mb: int = Field(default=20, ge=1, le=200)
    modelguard_max_upload_rows: int = Field(default=50000, ge=100, le=500000)
    modelguard_shap_background_samples: int = Field(default=256, ge=32, le=2048)
    modelguard_min_drift_sample_size: int = Field(default=30, ge=10, le=1000)
    modelguard_min_fairness_group_size: int = Field(default=30, ge=10, le=1000)
    modelguard_default_random_seed: int = 42

    @property
    def cors_origins_list(self) -> list[str]:
        return [
            origin.strip()
            for origin in self.modelguard_cors_origins.split(",")
            if origin.strip()
        ]

    @property
    def is_localhost_dev(self) -> bool:
        return (
            self.modelguard_env == "development"
            and self.modelguard_host.lower() in LOOPBACK_HOSTS
        )

    @property
    def auth_required(self) -> bool:
        return bool(self.modelguard_admin_token) or not self.is_localhost_dev

    @property
    def gemini_configured(self) -> bool:
        return bool(self.gemini_api_key.strip())

    @model_validator(mode="after")
    def validate_security_policy(self) -> Settings:
        if not self.is_localhost_dev and len(self.modelguard_admin_token.strip()) < 16:
            raise ValueError(
                "MODELGUARD_ADMIN_TOKEN (>= 16 characters) is required when "
                "MODELGUARD_ENV != 'development' or MODELGUARD_HOST is non-loopback."
            )
        if not self.is_localhost_dev and "*" in self.cors_origins_list:
            raise ValueError("Wildcard CORS origins are forbidden outside localhost development.")
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached runtime settings instance."""
    return Settings()
