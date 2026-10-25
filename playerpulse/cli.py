"""Command line: generate, train, score, drift, eval, openapi, serve, privacy jobs."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from playerpulse import db, pipeline
from playerpulse.config import Settings
from playerpulse.features import from_day
from playerpulse.generator import GenConfig, generate
from playerpulse.online import make_store

OPENAPI = Path("openapi.json")
RESULTS = Path("evals/results.json")


def _openapi() -> str:
    from playerpulse.api import create_app

    app = create_app(Settings(database_url="sqlite://"))
    return json.dumps(app.openapi(), indent=2, sort_keys=True) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser("playerpulse")
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate", help="write synthetic events into the offline store")
    g.add_argument("--players", type=int, default=3000)
    g.add_argument("--seed", type=int, default=7)
    g.add_argument("--drift-start-day", type=int)
    g.add_argument("--spend-mult", type=float, default=1.0)
    sub.add_parser("train", help="materialize features, train, register champion")
    sub.add_parser("score", help="score latest day, sync online store, compute drift")
    sub.add_parser("pipeline", help="generate (if empty) + train + score")
    e = sub.add_parser("eval", help="end-to-end eval on a fresh synthetic world")
    e.add_argument("--gate", action="store_true")
    e.add_argument("--write", action="store_true", help=f"write {RESULTS}")
    o = sub.add_parser("openapi")
    o.add_argument("--check", action="store_true")
    s = sub.add_parser("serve")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    d = sub.add_parser("delete-player")
    d.add_argument("player_id")
    sub.add_parser("purge", help="drop events older than the retention window")
    a = p.parse_args(argv)

    st = Settings()
    if a.cmd == "openapi":
        spec = _openapi()
        if a.check:
            if not OPENAPI.exists() or OPENAPI.read_text() != spec:
                print("openapi.json is stale: run `playerpulse openapi`", file=sys.stderr)
                return 1
            print("openapi.json up to date")
        else:
            OPENAPI.write_text(spec)
        return 0
    if a.cmd == "eval":
        from playerpulse import evals

        r = evals.run()
        print(json.dumps(r, indent=2, default=float))
        if a.write:
            RESULTS.parent.mkdir(exist_ok=True)
            RESULTS.write_text(json.dumps(r, indent=2, default=float) + "\n")
        fails = evals.gate(r) if a.gate else []
        for f in fails:
            print("GATE FAIL:", f, file=sys.stderr)
        return 1 if fails else 0
    if a.cmd == "serve":
        import uvicorn

        from playerpulse.api import create_app

        uvicorn.run(create_app(st), host=a.host, port=a.port)
        return 0

    eng = db.make_engine(st.database_url)
    store = make_store(st.redis_url)
    if a.cmd in ("generate", "pipeline"):
        has = pipeline.read_events(eng) if a.cmd == "pipeline" else None
        if has is None or has.empty:
            cfg = GenConfig(
                n_players=getattr(a, "players", 3000),
                seed=getattr(a, "seed", 7),
                id_salt=st.id_salt,
                drift_start_day=getattr(a, "drift_start_day", None),
                spend_mult_after=getattr(a, "spend_mult", 1.0),
            )
            ev, _ = generate(cfg)
            print(f"events loaded: {pipeline.load_events(eng, ev)}")
    if a.cmd in ("train", "pipeline"):
        res = pipeline.train(eng, pipeline.read_events(eng))
        ch = res["champion"]
        print(f"champion={ch} test={res['metrics'][ch]['test_calibrated']}")
    if a.cmd in ("score", "pipeline"):
        ev = pipeline.read_events(eng)
        day = pipeline.serving_day(ev)
        print(pipeline.score_and_sync(eng, store, ev, day))
        rep = pipeline.run_drift(eng, day, st.psi_warn, st.psi_alert)
        alerts = [k for k, v in rep.items() if v["flag"] == "alert"]
        print(f"drift as_of={from_day(day)} alerts={alerts}")
    if a.cmd == "delete-player":
        print({"deleted_rows": pipeline.delete_player(eng, store, a.player_id)})
    if a.cmd == "purge":
        print({"purged": pipeline.purge_expired(eng, datetime.now(), st.retention_days)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
