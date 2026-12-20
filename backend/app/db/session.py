"""SQLAlchemy 2.0 engine and session management configured for SQLite WAL mode."""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path
from typing import Any

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import get_settings


class Base(DeclarativeBase):
    """Declarative base for all ModelGuard operational ORM models."""


def _ensure_sqlite_parent_dir(db_url: str) -> None:
    if db_url.startswith("sqlite:///") and not db_url.endswith(":memory:"):
        raw_path = db_url.removeprefix("sqlite:///")
        path = Path(raw_path)
        if not path.is_absolute():
            # Relative to backend/ root
            backend_root = Path(__file__).resolve().parents[2]
            path = backend_root / path
        path.parent.mkdir(parents=True, exist_ok=True)


def normalize_sqlite_url(db_url: str) -> str:
    """Resolve relative sqlite:///./... URLs against backend/ root consistently."""
    if db_url.startswith("sqlite:///") and not db_url.endswith(":memory:"):
        raw_path = db_url.removeprefix("sqlite:///")
        path = Path(raw_path)
        if not path.is_absolute():
            backend_root = Path(__file__).resolve().parents[2]
            path = (backend_root / path).resolve()
        return f"sqlite:///{path.as_posix()}"
    return db_url


def build_engine(db_url: str | None = None) -> Engine:
    resolved_url = normalize_sqlite_url(db_url or get_settings().modelguard_db_url)
    _ensure_sqlite_parent_dir(resolved_url)
    connect_args: dict[str, Any] = {}
    if resolved_url.startswith("sqlite"):
        connect_args["check_same_thread"] = False
        connect_args["timeout"] = 10

    engine = create_engine(
        resolved_url,
        connect_args=connect_args,
        future=True,
        pool_pre_ping=True,
    )

    if resolved_url.startswith("sqlite"):

        @event.listens_for(engine, "connect")
        def _set_sqlite_pragmas(dbapi_connection: Any, _connection_record: Any) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute("PRAGMA busy_timeout=5000")
            cursor.execute("PRAGMA synchronous=NORMAL")
            cursor.close()

    return engine


_engine: Engine | None = None
_session_factory: sessionmaker[Session] | None = None


def get_engine() -> Engine:
    global _engine
    if _engine is None:
        _engine = build_engine()
    return _engine


def get_session_factory() -> sessionmaker[Session]:
    global _session_factory
    if _session_factory is None:
        _session_factory = sessionmaker(
            bind=get_engine(),
            autocommit=False,
            autoflush=False,
            expire_on_commit=False,
            class_=Session,
        )
    return _session_factory


def reset_engine() -> None:
    """Dispose global engine/session factory (used by tests and restart checks)."""
    global _engine, _session_factory
    if _engine is not None:
        _engine.dispose()
    _engine = None
    _session_factory = None


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped SQLAlchemy session."""
    session = get_session_factory()()
    try:
        yield session
    finally:
        session.close()
