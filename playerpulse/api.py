"""FastAPI serving layer: online features + champion model, experiments, drift, privacy."""

from __future__ import annotations

import time
from datetime import date
from typing import Annotated

import pandas as pd
import structlog
from fastapi import Depends, FastAPI, Header, HTTPException, Path, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field
from sqlalchemy import func, select

from playerpulse import __version__, db, pipeline
from playerpulse.config import Settings
from playerpulse.features import FEATURES, HORIZON, from_day, to_day
from playerpulse.model import ModelBundle
from playerpulse.online import MemoryStore, OnlineStore, make_store

log = structlog.get_logger()

REQS = Counter("playerpulse_requests_total", "HTTP requests", ["path", "status"])
LAT = Histogram("playerpulse_request_seconds", "Request latency", ["path"])
RISK = Histogram(
    "playerpulse_risk_score", "Served churn risk", buckets=[i / 10 for i in range(1, 11)]
)
PSI = Gauge("playerpulse_feature_psi", "Latest PSI per feature (and __score__)", ["feature"])
MODEL = Gauge("playerpulse_model_version", "Champion model version in use")

PlayerId = Annotated[str, Path(pattern=r"^p_[0-9a-f]{16}$")]


class Contribution(BaseModel):
    feature: str
    value: float
    contribution: float = Field(description="risk minus risk with this feature at training median")


class Risk(BaseModel):
    player_id: str
    as_of: str
    churn_probability: float
    horizon_days: int
    lapsed: bool
    top_features: list[Contribution]
    model_version: int
    model_kind: str


class FeatureVector(BaseModel):
    player_id: str
    as_of: str
    features: dict[str, float]


class ExperimentIn(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    as_of: str | None = Field(None, description="ISO date with a stored feature snapshot")
    risk_threshold: float = Field(0.5, ge=0, le=1)
    treat_fraction: float = Field(0.5, gt=0, lt=1)
    true_uplift: float = Field(
        0.0, ge=0, le=1, description="SIMULATED share of would-be churners the offer saves"
    )
    seed: int = 0


class ExperimentOut(BaseModel):
    id: int
    results_url: str


class Results(BaseModel):
    id: int
    name: str
    as_of_day: int
    risk_threshold: float
    outcome_source: str
    n_treatment: int
    n_control: int
    retention_treatment: float | None = None
    retention_control: float | None = None
    effect: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    confidence: float | None = None
    p_value: float | None = None
    distinguishable_from_zero: bool | None = None
    error: str | None = None


class DriftItem(BaseModel):
    psi: float
    flag: str


class Drift(BaseModel):
    as_of: str | None
    flags: dict[str, DriftItem]
    alerts: list[str]


def create_app(settings: Settings | None = None, store: OnlineStore | None = None) -> FastAPI:
    s = settings or Settings()
    app = FastAPI(title="PlayerPulse", version=__version__)
    app.state.settings = s
    app.state.engine = db.make_engine(s.database_url)
    app.state.store = store or make_store(s.redis_url)
    app.state.model = None  # (version, bundle) cache
    if isinstance(app.state.store, MemoryStore):  # no Redis: warm the in-process store
        with app.state.engine.connect() as c:
            last = c.execute(select(func.max(db.scores.c.as_of_day))).scalar()
        if last is not None:
            pipeline.sync_online(app.state.engine, app.state.store, int(last))

    def champion() -> tuple[int, ModelBundle]:
        eng = app.state.engine
        with eng.connect() as c:
            v = c.execute(
                select(func.max(db.model_registry.c.version)).where(db.model_registry.c.champion)
            ).scalar()
        if v is None:
            raise HTTPException(503, "no champion model; run `playerpulse pipeline`")
        if app.state.model is None or app.state.model[0] != v:
            app.state.model = pipeline.load_champion(eng)
            MODEL.set(v)
        return app.state.model  # type: ignore[no-any-return]

    def admin(x_admin_token: Annotated[str | None, Header()] = None) -> None:
        if x_admin_token != s.admin_token:
            raise HTTPException(401, "admin token required")

    def online(pid: str) -> dict[str, float]:
        f = app.state.store.get(pid)
        if f is None:
            raise HTTPException(404, "unknown player")
        return f

    @app.middleware("http")
    async def observe(request: Request, call_next):  # type: ignore[no-untyped-def]
        t = time.perf_counter()
        resp = await call_next(request)
        route = request.scope.get("route")
        path = getattr(route, "path", "unmatched")
        LAT.labels(path).observe(time.perf_counter() - t)
        REQS.labels(path, str(resp.status_code)).inc()
        log.info("request", path=path, status=resp.status_code)
        return resp

    @app.get("/healthz")
    def healthz() -> dict:
        with app.state.engine.connect() as c:
            c.execute(select(1))
        return {"status": "ok", "version": __version__}

    @app.get("/metrics", include_in_schema=False)
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/features/{player_id}", response_model=FeatureVector)
    def features(player_id: PlayerId) -> FeatureVector:
        f = online(player_id)
        day = int(f.pop("as_of_day"))
        return FeatureVector(player_id=player_id, as_of=from_day(day).isoformat(), features=f)

    @app.get("/players/{player_id}/risk", response_model=Risk)
    def risk(player_id: PlayerId) -> Risk:
        f = online(player_id)
        version, bundle = champion()
        row = pd.Series({k: f[k] for k in FEATURES})
        p = float(bundle.predict(row.to_frame().T.astype(float))[0])
        RISK.observe(p)
        return Risk(
            player_id=player_id,
            as_of=from_day(int(f["as_of_day"])).isoformat(),
            churn_probability=p,
            horizon_days=HORIZON,
            lapsed=f["days_since_last_session"] >= HORIZON,
            top_features=[Contribution(**c) for c in bundle.explain(row)],
            model_version=version,
            model_kind=bundle.kind,
        )

    @app.post("/experiments", response_model=ExperimentOut, status_code=201)
    def create_experiment(body: ExperimentIn, _: None = Depends(admin)) -> ExperimentOut:
        if body.as_of:
            day = to_day(date.fromisoformat(body.as_of))
        else:  # latest snapshot whose outcome window is fully observed
            with app.state.engine.connect() as c:
                last = c.execute(select(func.max(db.events.c.ts))).scalar()
                if last is None:
                    raise HTTPException(409, "no events loaded")
                day = c.execute(
                    select(func.max(db.features_daily.c.as_of_day)).where(
                        db.features_daily.c.as_of_day <= to_day(last.date()) - HORIZON
                    )
                ).scalar()
            if day is None:
                raise HTTPException(409, "no snapshot with an observed outcome window")
        champion()
        try:
            eid = pipeline.create_experiment(
                app.state.engine,
                body.name,
                int(day),
                body.risk_threshold,
                body.treat_fraction,
                body.true_uplift,
                body.seed,
            )
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        return ExperimentOut(id=eid, results_url=f"/experiments/{eid}/results")

    @app.get("/experiments/{eid}/results", response_model=Results)
    def results(eid: int) -> Results:
        r = pipeline.experiment_results(app.state.engine, eid)
        if r is None:
            raise HTTPException(404, "unknown experiment")
        return Results(**r)

    @app.get("/monitoring/drift", response_model=Drift)
    def drift() -> Drift:
        day, rep = pipeline.latest_drift(app.state.engine)
        for k, v in rep.items():
            PSI.labels(k).set(v["psi"])
        return Drift(
            as_of=from_day(day).isoformat() if day is not None else None,
            flags={k: DriftItem(**v) for k, v in rep.items()},
            alerts=sorted(k for k, v in rep.items() if v["flag"] == "alert"),
        )

    @app.delete("/players/{player_id}")
    def erase(player_id: PlayerId, _: None = Depends(admin)) -> dict:
        n = pipeline.delete_player(app.state.engine, app.state.store, player_id)
        log.info("player_erased", rows=n)
        return {"deleted_rows": n}

    return app
