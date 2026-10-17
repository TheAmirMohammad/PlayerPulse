"""Offline store: events, daily feature snapshots, scores, registry, experiments, drift log.

SQLAlchemy Core so the same code runs on PostgreSQL (compose) and SQLite (tests, local).
"""

from functools import lru_cache

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    Index,
    Integer,
    LargeBinary,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
)
from sqlalchemy.engine import Engine

from playerpulse.features import FEATURES

md = MetaData()

events = Table(
    "events",
    md,
    Column("player_id", String(32), nullable=False),
    Column("ts", DateTime, nullable=False),
    Column("event_type", String(24), nullable=False),
    Column("value", Float, nullable=False),
    Index("ix_events_player_ts", "player_id", "ts"),
)

features_daily = Table(
    "features_daily",
    md,
    Column("player_id", String(32), primary_key=True),
    Column("as_of_day", Integer, primary_key=True),  # days since 1970-01-01, end-of-day snapshot
    *[Column(f, Float, nullable=False) for f in FEATURES],
)

scores = Table(
    "scores",
    md,
    Column("player_id", String(32), primary_key=True),
    Column("as_of_day", Integer, primary_key=True),
    Column("risk", Float, nullable=False),
    Column("model_version", Integer, nullable=False),
    Column("lapsed", Boolean, nullable=False),
)

model_registry = Table(
    "model_registry",
    md,
    Column("version", Integer, primary_key=True, autoincrement=True),
    Column("created_at", DateTime, nullable=False),
    Column("kind", String(16), nullable=False),
    Column("run_id", String(32), nullable=False),  # models from one train run share an id
    Column("metrics", Text, nullable=False),  # JSON
    Column("champion", Boolean, nullable=False, default=False),
    Column(
        "artifact", LargeBinary, nullable=False
    ),  # joblib pickle: trusted internal artifacts only
)

experiments = Table(
    "experiments",
    md,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("name", String(80), nullable=False),
    Column("created_at", DateTime, nullable=False),
    Column("as_of_day", Integer, nullable=False),
    Column("risk_threshold", Float, nullable=False),
    Column("treat_fraction", Float, nullable=False),
    Column("salt", String(32), nullable=False),
)

assignments = Table(
    "assignments",
    md,
    Column("experiment_id", Integer, primary_key=True),
    Column("player_id", String(32), primary_key=True),
    Column("grp", String(10), nullable=False),
)

outcomes = Table(
    "outcomes",
    md,
    Column("experiment_id", Integer, primary_key=True),
    Column("player_id", String(32), primary_key=True),
    Column("retained", Boolean, nullable=False),
    Column("source", String(16), nullable=False),  # recorded | sim_label | sim_score
)

drift_log = Table(
    "drift_log",
    md,
    Column("as_of_day", Integer, primary_key=True),
    Column("feature", String(40), primary_key=True),  # "__score__" for the score distribution
    Column("psi", Float, nullable=False),
    Column("flag", String(8), nullable=False),  # ok | warn | alert | ignored
    Column("model_version", Integer, nullable=False),
)


@lru_cache(maxsize=8)
def _engine(url: str) -> Engine:
    kw = {"connect_args": {"check_same_thread": False}} if url.startswith("sqlite") else {}
    return create_engine(url, **kw)


def make_engine(url: str) -> Engine:
    e = _engine(url)
    md.create_all(e)
    return e
