import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from playerpulse.api import create_app
from playerpulse.cli import _openapi
from playerpulse.config import Settings
from playerpulse.features import FEATURES

ADMIN = {"x-admin-token": "t0ken"}


@pytest.fixture(scope="module")
def client(world):
    app = create_app(Settings(database_url=world["url"], admin_token="t0ken"), world["store"])
    return TestClient(app)


@pytest.fixture(scope="module")
def pid(world):
    feats = world["store"]._d
    return next(p for p, f in feats.items() if f["days_since_last_session"] < 14)


def test_healthz_and_metrics(client):
    assert client.get("/healthz").json()["status"] == "ok"
    body = client.get("/metrics").text
    assert "playerpulse_requests_total" in body


def test_features_endpoint_returns_online_vector(client, pid, world):
    r = client.get(f"/features/{pid}").json()
    assert set(r["features"]) == set(FEATURES)
    assert r["features"] == {k: v for k, v in world["store"].get(pid).items() if k != "as_of_day"}


def test_risk_endpoint(client, pid):
    r = client.get(f"/players/{pid}/risk").json()
    assert 0 <= r["churn_probability"] <= 1
    assert len(r["top_features"]) == 3 and r["horizon_days"] == 14
    assert "playerpulse_risk_score_count" in client.get("/metrics").text


def test_unknown_and_malformed_player(client):
    assert client.get("/players/p_0000000000000000/risk").status_code == 404
    assert client.get("/players/../etc/risk").status_code == 404
    assert client.get("/players/robert'); DROP/risk").status_code in (404, 422)


def test_experiment_requires_admin_and_reports_ci(client):
    assert client.post("/experiments", json={"name": "x"}).status_code == 401
    r = client.post("/experiments", json={"name": "x", "risk_threshold": 0.2}, headers=ADMIN)
    assert r.status_code == 201
    res = client.get(r.json()["results_url"]).json()
    assert res["outcome_source"] == "simulated" and res["n_treatment"] + res["n_control"] > 0
    assert res["ci_low"] <= res["effect"] <= res["ci_high"]
    assert client.get("/experiments/9999/results").status_code == 404


def test_drift_endpoint(client):
    r = client.get("/monitoring/drift").json()
    assert r["as_of"] and "__score__" in r["flags"]
    assert "playerpulse_feature_psi" in client.get("/metrics").text


def test_delete_requires_admin(client):
    assert client.delete("/players/p_0000000000000000").status_code == 401


def test_committed_openapi_matches_app():
    committed = Path(__file__).parents[1] / "openapi.json"
    assert json.loads(committed.read_text()) == json.loads(_openapi())
