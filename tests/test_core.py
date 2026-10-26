import itertools

import numpy as np
import pandas as pd

from playerpulse import drift, experiments, pipeline
from playerpulse.features import FEATURES, HORIZON, build_features, point_in_time_ok
from playerpulse.generator import GenConfig, generate, pseudonymize
from playerpulse.model import split_days
from playerpulse.online import MemoryStore, RedisStore


def test_generator_is_deterministic_and_pseudonymous():
    a, _ = generate(GenConfig(n_players=50, seed=1))
    b, _ = generate(GenConfig(n_players=50, seed=1))
    pd.testing.assert_frame_equal(a, b)
    assert a["player_id"].str.fullmatch(r"p_[0-9a-f]{16}").all()
    assert pseudonymize("x", "s1") != pseudonymize("x", "s2")


def test_features_are_point_in_time(world):
    ev = world["ev"]
    for d in (int(ev["day"].min()) + 40, world["day"] - 20):
        assert point_in_time_ok(build_features, ev, d)


def test_point_in_time_check_catches_a_leaky_builder(world):
    def leaky(ev, as_of):
        f = build_features(ev, as_of)
        f["sessions_7d"] = ev.groupby("player_id").size().reindex(f.index).fillna(0)
        return f

    assert not point_in_time_ok(leaky, world["ev"], world["day"] - 20)


def test_time_split_has_purge_gaps_longer_than_horizon():
    sp = split_days(list(range(0, 280, 7)))
    order = [sp[k] for k in ("train", "calib", "val", "test")]
    for prev, nxt in itertools.pairwise(order):
        assert nxt[0] - prev[-1] > HORIZON
    assert all(order)


def test_model_beats_base_rate_on_held_out_test(world):
    m = world["res"]["metrics"]
    ch = m[world["res"]["champion"]]["test_calibrated"]
    assert ch["roc_auc"] > 0.7
    assert ch["brier"] < m["train_base_rate_predictor"]["test"]["brier"]


def test_registry_champion_loads_and_scores(world):
    version, bundle = pipeline.load_champion(world["engine"])
    feats = pipeline.read_features(world["engine"], world["day"])
    p = bundle.predict(feats)
    assert version >= 1 and ((p >= 0) & (p <= 1)).all()
    top = bundle.explain(feats.iloc[0])
    assert len(top) == 3 and {t["feature"] for t in top} <= set(FEATURES)


def test_online_offline_parity(world):
    assert pipeline.parity(world["engine"], world["store"], world["day"]) == []


def test_parity_detects_a_stale_online_value(world):
    store = MemoryStore()
    n = pipeline.sync_online(world["engine"], store, world["day"])
    pid = next(iter(store._d))
    store._d[pid]["spend_7d"] += 1.0
    bad = pipeline.parity(world["engine"], store, world["day"])
    assert n > 0 and bad == [
        {
            "player_id": pid,
            "feature": "spend_7d",
            "offline": bad[0]["offline"],
            "online": bad[0]["online"],
        }
    ]


def test_redis_store_roundtrip():
    import fakeredis

    s = RedisStore(fakeredis.FakeRedis())
    s.put("p_1", {"a": 0.1, "b": 3.0})
    assert s.get("p_1") == {"a": 0.1, "b": 3.0}
    s.delete("p_1")
    assert s.get("p_1") is None


def test_psi_zero_on_same_distribution_and_alerts_on_shift():
    rng = np.random.default_rng(0)
    x = rng.lognormal(size=5000) * (rng.random(5000) < 0.3)
    f = pd.DataFrame({k: x for k in FEATURES})
    ref = drift.make_reference(f, x)
    assert drift.psi(ref["spend_7d"], x) < 1e-6
    shifted = drift.report(ref, f * 3, x, 0.1, 0.25)
    assert shifted["spend_7d"]["flag"] == "alert"
    assert shifted["account_age_days"]["flag"] == "ignored"


def test_assignment_is_stable_and_balanced():
    ids = [f"p_{i:016x}" for i in range(4000)]
    g = [experiments.assign(p, "s", 0.5) for p in ids]
    assert g == [experiments.assign(p, "s", 0.5) for p in ids]
    assert 0.46 < g.count("treatment") / len(g) < 0.54


def test_ab_analysis_recovers_known_effect_and_null():
    rng = np.random.default_rng(1)
    c = rng.random(4000) < 0.3
    t = rng.random(4000) < 0.4
    r = experiments.analyze(t, c)
    assert r["ci_low"] < 0.1 < r["ci_high"] and r["distinguishable_from_zero"]
    null = experiments.analyze(rng.random(4000) < 0.3, c)
    assert null["ci_low"] < 0 < null["ci_high"]
    assert experiments.analyze(t[:0], c)["error"] == "empty group"


def test_experiment_end_to_end_with_simulated_uplift(world):
    day = world["res"]["split"]["test"][-1]
    eid = pipeline.create_experiment(world["engine"], "e2e", day, 0.2, 0.5, 1.0, seed=0)
    r = pipeline.experiment_results(world["engine"], eid)
    assert r["outcome_source"] == "simulated"
    assert r["n_treatment"] > 0 and r["retention_treatment"] == 1.0  # uplift 1.0 saves everyone


def test_delete_player_erases_everywhere(tmp_path):
    from playerpulse import db

    eng = db.make_engine(f"sqlite:///{tmp_path / 'd.db'}")
    raw, _ = generate(GenConfig(n_players=60, seed=5))
    pipeline.load_events(eng, raw)
    ev = pipeline.read_events(eng)
    pipeline.train(eng, ev)
    store = MemoryStore()
    pipeline.score_and_sync(eng, store, ev, pipeline.serving_day(ev))
    pid = str(ev["player_id"].iloc[0])
    assert pipeline.delete_player(eng, store, pid) > 0
    assert store.get(pid) is None
    assert pid not in set(pipeline.read_events(eng)["player_id"])
    assert pid not in pipeline.read_features(eng, pipeline.serving_day(ev)).index
