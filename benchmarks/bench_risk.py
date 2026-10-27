"""In-process latency of GET /players/{id}/risk (TestClient, SQLite, in-memory online store).

Run: uv run python benchmarks/bench_risk.py
"""

import statistics
import tempfile
import time
from pathlib import Path

from fastapi.testclient import TestClient

from playerpulse import db, pipeline
from playerpulse.api import create_app
from playerpulse.config import Settings
from playerpulse.generator import GenConfig, generate
from playerpulse.online import MemoryStore

with tempfile.TemporaryDirectory() as d:
    url = f"sqlite:///{Path(d) / 'b.db'}"
    eng = db.make_engine(url)
    raw, _ = generate(GenConfig(n_players=3000, seed=7))
    pipeline.load_events(eng, raw)
    ev = pipeline.read_events(eng)
    pipeline.train(eng, ev)
    store = MemoryStore()
    pipeline.score_and_sync(eng, store, ev, pipeline.serving_day(ev))
    client = TestClient(create_app(Settings(database_url=url), store))
    ids = list(store._d)[:500]
    for pid in ids[:20]:
        client.get(f"/players/{pid}/risk")
    ms = []
    for pid in ids:
        t = time.perf_counter()
        assert client.get(f"/players/{pid}/risk").status_code == 200
        ms.append((time.perf_counter() - t) * 1000)
    q = statistics.quantiles(ms, n=100)
    print(f"n={len(ms)} p50={q[49]:.2f}ms p95={q[94]:.2f}ms p99={q[98]:.2f}ms")
    eng.dispose()
