import pytest

from playerpulse import db, pipeline
from playerpulse.generator import GenConfig, generate
from playerpulse.online import MemoryStore


@pytest.fixture(scope="session")
def world(tmp_path_factory):
    """Small trained world: 600 synthetic players, champion registered, latest day scored."""
    url = f"sqlite:///{tmp_path_factory.mktemp('w') / 'pp.db'}"
    eng = db.make_engine(url)
    raw, truth = generate(GenConfig(n_players=600, seed=3))
    pipeline.load_events(eng, raw)
    ev = pipeline.read_events(eng)
    res = pipeline.train(eng, ev)
    store = MemoryStore()
    day = pipeline.serving_day(ev)
    pipeline.score_and_sync(eng, store, ev, day)
    pipeline.run_drift(eng, day, 0.1, 0.25)
    return {
        "url": url,
        "engine": eng,
        "ev": ev,
        "res": res,
        "store": store,
        "day": day,
        "truth": truth,
    }
