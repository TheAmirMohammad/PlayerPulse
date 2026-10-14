# 0001: SQLAlchemy offline store (SQLite by default) instead of ClickHouse

## Status
Accepted

## Context
The proposal puts events in ClickHouse and features in SQL materialized views. At 3,000 synthetic players and
~112k events, a columnar database adds a service to run without changing any result.

## Decision
Events, the daily feature table, scores, the model registry, experiments and the drift log are SQLAlchemy Core
tables (`playerpulse/db.py`). SQLite is the default; `PLAYERPULSE_DATABASE_URL` accepts PostgreSQL (psycopg is
a dependency) but that path is not tested. Features are computed in pandas by one function, not in SQL views.

## Consequences
No ClickHouse, no materialized views. Moving feature computation into SQL would mean re-proving point-in-time
correctness for the SQL version; the test harness (`point_in_time_ok`) takes any builder, so it would carry over.
