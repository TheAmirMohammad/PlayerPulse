# PlayerPulse

Churn prediction for a game, built around the parts that usually go wrong: features that leak the future,
training and serving computing features two different ways, scores that are not probabilities, and a churn
score that nobody tests with an experiment.

> **All data is synthetic.** Players, sessions and purchases come from `playerpulse/generator.py`, which has a
> churn mechanism built in (below). Every metric here measures how well the models recover that mechanism, not
> how they would do on real players.

## Problem

A live game wants to know which active players are likely to stop playing in the next 14 days, act on the
riskiest ones, and know whether acting helped. That needs point-in-time features, one feature definition shared
by training and serving, calibrated probabilities, a deterministic A/B assignment with honest uncertainty, and
drift monitoring once the model is live. Player data is personal data in the EU, so ids are pseudonymous and a
player can be deleted everywhere.

## Architecture

```mermaid
flowchart LR
  G[generator<br/>synthetic telemetry] --> E[(events)]
  E --> F[build_features<br/>one function, as_of day]
  F --> FD[(features_daily<br/>offline store)]
  FD -->|labels: no session in next 14d| T[train: logreg + HGB<br/>isotonic calibration]
  T --> R[(model_registry<br/>champion)]
  FD -->|copy, no recompute| O[(online store<br/>Redis or in-process)]
  O --> API[FastAPI]
  R --> API
  R --> S[(scores, nightly)]
  FD --> D[PSI drift job] --> DL[(drift_log)]
  API --> X[experiments<br/>hash assignment + A/B analysis]
  API --> M[/metrics/] --> P[Prometheus] --> GF[Grafana]
```

- `playerpulse/generator.py`: four archetypes, latent engagement that decays, frustration when progression
  stalls, random life-event shocks; players quit when engagement drops below a threshold, plus a small random
  hazard. Optional spend-shift scenario for drift tests.
- `playerpulse/features.py`: 17 features per player and day (sessions 7d/prev 7d/28d, trend, active days, days
  since last session, spend windows and trend, level, level gain, days since level-up, currency net, social,
  account age), using only events up to the end of `as_of` day. `point_in_time_ok` proves it for any builder.
- `playerpulse/model.py`: time-ordered train | calibration | validation | test split with purge gaps of at
  least the horizon, logistic regression vs histogram gradient boosting, isotonic calibration, ECE and
  reliability, occlusion-based top features.
- `playerpulse/pipeline.py`: batch jobs (train + register, nightly score + online sync, parity check, drift,
  experiments, deletion, retention purge).
- `playerpulse/online.py`: online store (`RedisStore`, or `MemoryStore` without Redis).
- `playerpulse/experiments.py`: SHA-256 hash assignment and the two-proportion analysis.
- `playerpulse/api.py`, `playerpulse/cli.py`: HTTP and command line.

Decisions: [docs/decisions](docs/decisions) - SQLite instead of ClickHouse (0001), one feature function and an
online copy (0002), time split + calibration (0003), PSI with a zero bin (0004), simulated experiment outcomes
(0005), eval gate (0006), privacy (0007).

## Quickstart

```bash
uv sync
uv run playerpulse pipeline     # generate 3,000 players, train, register champion, score, drift
uv run playerpulse serve        # http://127.0.0.1:8000/docs
```

```bash
ID=$(sqlite3 playerpulse.db "select player_id from scores where not lapsed limit 1")
curl -s localhost:8000/players/$ID/risk
curl -s localhost:8000/features/$ID
curl -s localhost:8000/monitoring/drift
curl -s -XPOST localhost:8000/experiments -H 'x-admin-token: change-me' -H 'content-type: application/json' \
  -d '{"name": "offer-v1", "risk_threshold": 0.3, "true_uplift": 0.3}'
curl -s localhost:8000/experiments/1/results
```

With Docker: `docker compose up --build` starts Redis, the API on :8000 (runs the pipeline on start),
Prometheus on :9090 and Grafana on :3000 (dashboard "PlayerPulse"). Configuration: [.env.example](.env.example).

### API

| Endpoint | Purpose |
|---|---|
| `GET /players/{id}/risk` | calibrated churn probability (14 days), top 3 contributing features, model version and kind, `lapsed` |
| `GET /features/{id}` | the online feature vector and its date |
| `POST /experiments` | admin; segment = active players with risk >= `risk_threshold` on a snapshot date; `true_uplift` is the simulated effect |
| `GET /experiments/{id}/results` | retention per group, effect, 95% CI, p-value, `distinguishable_from_zero`, `outcome_source: simulated` |
| `GET /monitoring/drift` | PSI and flag (`ok`/`warn`/`alert`/`ignored`) per feature and for the score |
| `DELETE /players/{id}` | admin; erase the player from every table and the online store |
| `GET /healthz`, `GET /metrics` | health, Prometheus |

The spec is committed as [openapi.json](openapi.json); `playerpulse openapi --check` fails CI if it is stale.

## Tests and eval

```bash
uv run ruff check . && uv run ruff format --check . && uv run mypy playerpulse
uv run pytest -q                       # 22 tests
uv run playerpulse eval --gate --write # writes evals/results.json
uv run python benchmarks/bench_risk.py
```

Tests cover: generator determinism and id shape; point-in-time correctness, including a deliberately leaky
builder that the check must catch; purge gaps in the split; the model beating the base rate on held-out test;
registry load; offline/online parity and that parity catches a stale value; the Redis store (fakeredis); PSI on
same vs shifted data; stable, balanced hash assignment; the A/B analysis recovering a known effect and a null;
experiments end to end; deletion from every store; every endpoint, admin checks, malformed ids; OpenAPI drift.

### Measured results

From `uv run playerpulse eval --gate --write` (seed 7, 3,000 synthetic players, 210 days, 112,006 events), full
output in [evals/results.json](evals/results.json). Rows are active players on weekly snapshot days; label =
no session in the next 14 days.

| Split | Snapshot days | Rows | Churn base rate |
|---|---|---|---|
| train | 8 | 4,932 | |
| calibration | 3 | 1,545 | |
| validation | 3 | 1,033 | 0.437 |
| test (latest period) | 4 | 965 | 0.491 |

| Model (calibrated) | Val ROC AUC | Val Brier | Val ECE | Test ROC AUC | Test PR AUC | Test Brier | Test ECE |
|---|---|---|---|---|---|---|---|
| Logistic regression (champion) | 0.881 | 0.141 | 0.042 | 0.837 | 0.819 | 0.176 | 0.094 |
| Histogram gradient boosting | 0.861 | 0.151 | 0.046 | 0.816 | 0.784 | 0.186 | 0.093 |
| Train base-rate predictor | | | | 0.500 | 0.491 | 0.310 | 0.245 |

Uncalibrated, the champion's test ECE is 0.145, so isotonic calibration helps, but calibration decays from
validation to test because the churn base rate moves (0.44 to 0.49). The simpler model wins on this generator;
the generator's mechanism is close to monotone in a few behaviour features, which suits logistic regression.

| Check | Result |
|---|---|
| Point-in-time check (full log vs log truncated at the date) | pass |
| Offline vs online feature mismatches, all players of the serving date | 0 |
| Experiment, simulated uplift 0.3 (121 players, risk >= 0.3) | effect +0.272, 95% CI [+0.108, +0.437], p = 0.002 |
| Experiment, uplift 0 | effect -0.150, 95% CI [-0.299, -0.001], p = 0.049 (a false positive) |
| A/A false-positive rate, 100 re-randomizations, nominal 5% | 1% |
| Mean spend-feature PSI, no shift vs 3x spend from day 190 | lift +0.108 (spend_28d 0.049 to 0.240) |
| `GET /players/{id}/risk` in-process latency, 500 requests ([benchmarks](benchmarks/results.txt)) | p50 3.88 ms, p95 4.29 ms, p99 4.89 ms |

The uplift-0 run being "significant" at p = 0.049 is left in on purpose: with ~120 players per experiment,
one null run in twenty will look like an effect, and the A/A rate is the number to read. Latency is through
`TestClient` on an Apple M2 Pro, Python 3.14, SQLite and the in-process store, not over the network or Redis.

## Limitations

- Synthetic data only; the model learns the generator's mechanism. Real churn is messier and labels are
  delayed.
- The experiment effect follows from the `true_uplift` parameter by construction (ADR 0005).
- SQLite and pandas instead of ClickHouse and SQL materialized views; no MLflow (the registry is a table).
  PostgreSQL works through the same URL but is not tested.
- Online features are refreshed by the batch job, not streamed.
- PSI on ~1,000 active players is noisy: some features reach `warn` without any shift (ADR 0004).
- Deletion does not retrain the model; the admin token is a shared secret, not real auth.
- Docker images and the compose stack were written but never run: Docker is installed on the development machine but its daemon was not running, so the image build and compose were never exercised;
  the Redis store is tested with fakeredis only.

## What I would do next

- A bootstrap noise floor per feature for PSI, and score-distribution drift over a rolling window.
- Recalibrate on the most recent labelled window before each nightly run and track ECE over time.
- Power analysis in `POST /experiments` so a segment too small to detect the target effect is refused.
- ClickHouse for events with the feature SQL checked against `build_features` by the same parity test.
- Real auth on admin endpoints and a deletion log that triggers retraining.

## License

MIT, see [LICENSE](LICENSE).
