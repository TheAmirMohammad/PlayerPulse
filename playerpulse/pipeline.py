"""Batch jobs: ingest events, materialize features, train + register, score, sync online, drift,
experiments, privacy deletion/retention. Each step reads and writes the offline store (``db``)."""

from __future__ import annotations

import hashlib
import io
import json
import uuid
from datetime import UTC, datetime, timedelta

import joblib
import numpy as np
import pandas as pd
from sqlalchemy import delete, func, insert, select, update
from sqlalchemy.engine import Engine

from playerpulse import db, drift, experiments
from playerpulse.features import (
    FEATURES,
    HORIZON,
    active_mask,
    attach_labels,
    build_features,
    materialize,
    prepare,
    training_days,
)
from playerpulse.model import ModelBundle, train_models
from playerpulse.online import OnlineStore


def _now() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)


# ---- events -------------------------------------------------------------------------------------


def load_events(engine: Engine, ev: pd.DataFrame) -> int:
    with engine.begin() as c:
        c.execute(delete(db.events))
        ev[["player_id", "ts", "event_type", "value"]].to_sql(
            "events", c, if_exists="append", index=False, chunksize=20000
        )
    return len(ev)


def read_events(engine: Engine) -> pd.DataFrame:
    with engine.connect() as c:
        ev = pd.read_sql(select(db.events), c, parse_dates=["ts"])
    return prepare(ev)


def serving_day(ev: pd.DataFrame) -> int:
    return int(ev["day"].max())


# ---- feature store ------------------------------------------------------------------------------


def write_features(engine: Engine, snap: pd.DataFrame) -> int:
    with engine.begin() as c:
        for d in snap["as_of_day"].unique():
            c.execute(delete(db.features_daily).where(db.features_daily.c.as_of_day == int(d)))
        snap[["player_id", "as_of_day", *FEATURES]].to_sql(
            "features_daily", c, if_exists="append", index=False, chunksize=10000
        )
    return len(snap)


def read_features(engine: Engine, day: int) -> pd.DataFrame:
    q = select(db.features_daily).where(db.features_daily.c.as_of_day == day)
    with engine.connect() as c:
        return pd.read_sql(q, c).set_index("player_id")


# ---- training + registry ------------------------------------------------------------------------


def train(engine: Engine, ev: pd.DataFrame, horizon: int = HORIZON) -> dict:
    days = training_days(int(ev["day"].min()), serving_day(ev), horizon)
    snap = materialize(ev, days)
    write_features(engine, snap)
    data = attach_labels(ev, snap, horizon)
    res = train_models(data, days, horizon)
    run_id = uuid.uuid4().hex[:12]
    with engine.begin() as c:
        c.execute(update(db.model_registry).values(champion=False))
        for kind, b in res["bundles"].items():
            buf = io.BytesIO()
            joblib.dump(b, buf)
            c.execute(
                insert(db.model_registry).values(
                    created_at=_now(),
                    kind=kind,
                    run_id=run_id,
                    metrics=json.dumps(res["metrics"][kind]),
                    champion=kind == res["champion"],
                    artifact=buf.getvalue(),
                )
            )
    res["run_id"] = run_id
    return res


def load_champion(engine: Engine) -> tuple[int, ModelBundle] | None:
    q = (
        select(db.model_registry.c.version, db.model_registry.c.artifact)
        .where(db.model_registry.c.champion)
        .order_by(db.model_registry.c.version.desc())
        .limit(1)
    )
    with engine.connect() as c:
        row = c.execute(q).first()
    if row is None:
        return None
    return int(row.version), joblib.load(io.BytesIO(row.artifact))


# ---- nightly scoring + online sync --------------------------------------------------------------


def score_and_sync(
    engine: Engine, store: OnlineStore, ev: pd.DataFrame, as_of: int, horizon: int = HORIZON
) -> dict:
    champ = load_champion(engine)
    if champ is None:
        raise RuntimeError("no champion model; run `playerpulse train` first")
    version, bundle = champ
    feats = build_features(ev, as_of)
    snap = feats.reset_index()
    snap.insert(1, "as_of_day", as_of)
    write_features(engine, snap)
    sync_online(engine, store, as_of)
    risk = bundle.predict(feats)
    lapsed = ~active_mask(feats, horizon).to_numpy()
    out = pd.DataFrame(
        {
            "player_id": feats.index,
            "as_of_day": as_of,
            "risk": risk,
            "model_version": version,
            "lapsed": lapsed,
        }
    )
    with engine.begin() as c:
        c.execute(delete(db.scores).where(db.scores.c.as_of_day == as_of))
        out.to_sql("scores", c, if_exists="append", index=False, chunksize=10000)
    return {"as_of_day": as_of, "scored": len(out), "active": int((~lapsed).sum())}


def sync_online(engine: Engine, store: OnlineStore, as_of: int) -> int:
    """Copy the offline snapshot of ``as_of`` to the online store (no recomputation)."""
    snap = read_features(engine, as_of)
    for pid, row in snap.iterrows():
        store.put(str(pid), {**{f: float(row[f]) for f in FEATURES}, "as_of_day": float(as_of)})
    return len(snap)


def parity(engine: Engine, store: OnlineStore, as_of: int, tol: float = 1e-9) -> list[dict]:
    """Offline vs online comparison for every player of ``as_of``. Empty list = parity."""
    bad = []
    for pid, row in read_features(engine, as_of).iterrows():
        on = store.get(str(pid))
        if on is None or int(on.get("as_of_day", -1)) != as_of:
            bad.append({"player_id": pid, "feature": "*", "offline": None, "online": None})
            continue
        for f in FEATURES:
            if abs(float(row[f]) - on.get(f, float("nan"))) > tol or f not in on:
                bad.append({"player_id": pid, "feature": f, "offline": row[f], "online": on.get(f)})
    return bad


# ---- drift --------------------------------------------------------------------------------------


def run_drift(engine: Engine, as_of: int, warn: float, alert: float) -> dict:
    champ = load_champion(engine)
    if champ is None:
        raise RuntimeError("no champion model")
    version, bundle = champ
    feats = read_features(engine, as_of)
    feats = feats[active_mask(feats)]  # reference was built on active players only
    rep = drift.report(bundle.reference, feats, bundle.predict(feats), warn, alert)
    with engine.begin() as c:
        c.execute(delete(db.drift_log).where(db.drift_log.c.as_of_day == as_of))
        c.execute(
            insert(db.drift_log),
            [
                {
                    "as_of_day": as_of,
                    "feature": k,
                    "psi": v["psi"],
                    "flag": v["flag"],
                    "model_version": version,
                }
                for k, v in rep.items()
            ],
        )
    return rep


def latest_drift(engine: Engine) -> tuple[int | None, dict]:
    with engine.connect() as c:
        day = c.execute(select(func.max(db.drift_log.c.as_of_day))).scalar()
        if day is None:
            return None, {}
        rows = c.execute(select(db.drift_log).where(db.drift_log.c.as_of_day == day)).all()
    return int(day), {r.feature: {"psi": r.psi, "flag": r.flag} for r in rows}


# ---- experiments --------------------------------------------------------------------------------


def create_experiment(
    engine: Engine,
    name: str,
    as_of_day: int,
    risk_threshold: float,
    treat_fraction: float = 0.5,
    true_uplift: float = 0.0,
    seed: int = 0,
    horizon: int = HORIZON,
) -> int:
    """Eligible = active players whose champion risk at ``as_of_day`` >= threshold. Outcomes are
    simulated from the generator's future sessions (see ``experiments`` module docstring)."""
    champ = load_champion(engine)
    if champ is None:
        raise RuntimeError("no champion model")
    feats = read_features(engine, as_of_day)
    if feats.empty:
        raise ValueError(f"no feature snapshot for day {as_of_day}")
    feats = feats[active_mask(feats, horizon)]
    risk = champ[1].predict(feats)
    elig = feats.index[risk >= risk_threshold].astype(str)
    salt = hashlib.sha256(f"{name}:{seed}".encode()).hexdigest()[:16]
    with engine.connect() as c:
        start = datetime(1970, 1, 1) + timedelta(days=as_of_day + 1)
        q = select(db.events.c.player_id).where(
            db.events.c.event_type == "session",
            db.events.c.ts >= start,
            db.events.c.ts < start + timedelta(days=horizon),
        )
        came_back = set(c.execute(q.distinct()).scalars())
    grp = np.array([experiments.assign(p, salt, treat_fraction) for p in elig])
    would = np.array([p in came_back for p in elig], dtype=bool)
    retained = experiments.simulate_retained(would, grp == "treatment", true_uplift, seed)
    with engine.begin() as c:
        eid = c.execute(  # type: ignore[index]
            insert(db.experiments).values(
                name=name,
                created_at=_now(),
                as_of_day=as_of_day,
                risk_threshold=risk_threshold,
                treat_fraction=treat_fraction,
                salt=salt,
            )
        ).inserted_primary_key[0]
        if len(elig):
            c.execute(
                insert(db.assignments),
                [{"experiment_id": eid, "player_id": p, "grp": g} for p, g in zip(elig, grp)],
            )
            c.execute(
                insert(db.outcomes),
                [
                    {"experiment_id": eid, "player_id": p, "retained": bool(r), "source": "sim"}
                    for p, r in zip(elig, retained)
                ],
            )
    return int(eid)


def experiment_results(engine: Engine, eid: int) -> dict | None:
    with engine.connect() as c:
        exp = c.execute(select(db.experiments).where(db.experiments.c.id == eid)).first()
        if exp is None:
            return None
        q = (
            select(db.assignments.c.grp, db.outcomes.c.retained)
            .join(
                db.outcomes,
                (db.outcomes.c.experiment_id == db.assignments.c.experiment_id)
                & (db.outcomes.c.player_id == db.assignments.c.player_id),
            )
            .where(db.assignments.c.experiment_id == eid)
        )
        rows = c.execute(q).all()
    g = np.array([r.grp for r in rows])
    y = np.array([bool(r.retained) for r in rows], dtype=bool)
    return {
        "id": eid,
        "name": exp.name,
        "as_of_day": exp.as_of_day,
        "risk_threshold": exp.risk_threshold,
        "outcome_source": "simulated",
        **experiments.analyze(y[g == "treatment"], y[g == "control"]),
    }


# ---- privacy ------------------------------------------------------------------------------------


def delete_player(engine: Engine, store: OnlineStore, player_id: str) -> int:
    """Erase a pseudonymous player everywhere (offline tables + online store). Returns rows."""
    n = 0
    with engine.begin() as c:
        for t in (db.events, db.features_daily, db.scores, db.assignments, db.outcomes):
            n += c.execute(delete(t).where(t.c.player_id == player_id)).rowcount or 0
    store.delete(player_id)
    return n


def purge_expired(engine: Engine, today: datetime, retention_days: int) -> int:
    cutoff = today - timedelta(days=retention_days)
    with engine.begin() as c:
        return c.execute(delete(db.events).where(db.events.c.ts < cutoff)).rowcount or 0
