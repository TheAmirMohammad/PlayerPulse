"""End-to-end evaluation on a fresh synthetic world. Every number in evals/results.json comes from
here. Data is SYNTHETIC: scores measure how well the models recover the generator's built-in
churn mechanism, not real-player performance."""

from __future__ import annotations

import tempfile
from pathlib import Path

from playerpulse import db, pipeline
from playerpulse.features import build_features, point_in_time_ok
from playerpulse.generator import GenConfig, generate
from playerpulse.online import MemoryStore

# Gate: fail CI on regressions. Thresholds sit below measured values (see README) on purpose.
GATE = {
    "champion_test_roc_auc_min": 0.75,
    "champion_test_brier_beats_base_rate": True,
    "champion_test_ece_max": 0.12,
    "parity_mismatches_max": 0,
    # Injected spend shift must raise the mean spend-feature PSI by at least this much over the
    # same seed without a shift (absolute PSI alone is noisy at this sample size, see ADR 0004).
    "spend_psi_lift_min": 0.05,
}


def _world(tmp: Path, name: str, cfg: GenConfig, warn: float, alert: float) -> dict:
    eng = db.make_engine(f"sqlite:///{tmp / name}.db")
    ev_raw, _ = generate(cfg)
    pipeline.load_events(eng, ev_raw)
    ev = pipeline.read_events(eng)
    res = pipeline.train(eng, ev)
    store = MemoryStore()
    day = pipeline.serving_day(ev)
    scored = pipeline.score_and_sync(eng, store, ev, day)
    rep = pipeline.run_drift(eng, day, warn, alert)
    return {
        "engine": eng,
        "ev": ev,
        "res": res,
        "store": store,
        "day": day,
        "scored": scored,
        "drift": rep,
    }


def run(seed: int = 7, n_players: int = 3000, warn: float = 0.1, alert: float = 0.25) -> dict:
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        base = _world(tmp, "base", GenConfig(n_players=n_players, seed=seed), warn, alert)
        res, eng = base["res"], base["engine"]
        champ = res["champion"]
        m = res["metrics"]
        exps: dict = {}
        exp_day = res["split"]["test"][-1]
        for label, uplift in (("uplift_0.0", 0.0), ("uplift_0.3", 0.3)):
            eid = pipeline.create_experiment(eng, label, exp_day, 0.3, 0.5, uplift, seed)
            exps[label] = pipeline.experiment_results(eng, eid)
        # A/A calibration of the analysis: 100 re-randomizations with no effect.
        aa = [
            pipeline.experiment_results(
                eng, pipeline.create_experiment(eng, f"aa_{i}", exp_day, 0.3, 0.5, 0.0, i)
            )
            for i in range(100)
        ]
        exps["aa_false_positive_rate_100_runs"] = sum(
            bool(x and x["distinguishable_from_zero"]) for x in aa
        ) / len(aa)
        drifted = _world(
            tmp,
            "drift",
            GenConfig(n_players=n_players, seed=seed, drift_start_day=190, spend_mult_after=3.0),
            warn,
            alert,
        )
        ev = base["ev"]
        out = {
            "data": "SYNTHETIC (playerpulse.generator); not real players",
            "config": {"seed": seed, "n_players": n_players, "events": len(ev)},
            "split_days": {k: [v[0], v[-1], len(v)] for k, v in res["split"].items()},
            "rows": res["rows"],
            "champion": champ,
            "metrics": m,
            "point_in_time_ok": point_in_time_ok(build_features, ev, exp_day),
            "parity_mismatches": len(pipeline.parity(eng, base["store"], base["day"])),
            "experiments": exps,
            "drift_psi_no_shift": {k: v["psi"] for k, v in base["drift"].items()},
            "drift_psi_spend_x3": {k: v["psi"] for k, v in drifted["drift"].items()},
        }
        eng.dispose()
        drifted["engine"].dispose()
    return out


def gate(r: dict) -> list[str]:
    fails = []
    t = r["metrics"][r["champion"]]["test_calibrated"]
    if t["roc_auc"] < GATE["champion_test_roc_auc_min"]:
        fails.append(f"test roc_auc {t['roc_auc']:.3f} < {GATE['champion_test_roc_auc_min']}")
    if t["brier"] >= r["metrics"]["train_base_rate_predictor"]["test"]["brier"]:
        fails.append("champion brier does not beat base-rate predictor")
    if t["ece"] > GATE["champion_test_ece_max"]:
        fails.append(f"test ece {t['ece']:.3f} > {GATE['champion_test_ece_max']}")
    if r["parity_mismatches"] > GATE["parity_mismatches_max"]:
        fails.append(f"{r['parity_mismatches']} offline/online mismatches")
    if not r["point_in_time_ok"]:
        fails.append("point-in-time check failed")
    if r["experiments"]["aa_false_positive_rate_100_runs"] > 0.12:
        fails.append("A/A false-positive rate above 12% at nominal 5%")
    lift = spend_psi_lift(r)
    if lift < GATE["spend_psi_lift_min"]:
        fails.append(f"injected spend shift barely visible: PSI lift {lift:.3f}")
    return fails


def spend_psi_lift(r: dict) -> float:
    keys = [k for k in r["drift_psi_no_shift"] if k.startswith("spend")]
    a = sum(r["drift_psi_spend_x3"][k] for k in keys) / len(keys)
    b = sum(r["drift_psi_no_shift"][k] for k in keys) / len(keys)
    return a - b
