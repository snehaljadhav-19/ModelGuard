"""ModelGuard backend application package."""

import os

# Local-first by default: do not send MLflow usage telemetry to external services.
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")

__version__ = "1.1.2"
