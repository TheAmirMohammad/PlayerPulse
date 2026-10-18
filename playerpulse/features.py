"""Feature definitions: the ONLY place features are computed.

Training rows, the offline table, the online store and the API all read what this module
produced, so there is no second implementation to drift away from (training/serving skew).

Point-in-time rule: a feature "as of day D" is a function of events with ``day <= D`` only
(end-of-day snapshot; the prediction is made at the end of D). The single enforcement point is
the filter in ``build_features``; ``tests/test_point_in_time.py`` proves it.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date

import numpy as np
import pandas as pd

FEATURES = [
    "sessions_7d",
    "sessions_prev_7d",
    "sessions_trend",
    "sessions_28d",
    "active_days_7d",
    "days_since_last_session",
    "avg_session_min_7d",
    "spend_7d",
    "spend_prev_7d",
    "spend_trend",
    "spend_28d",
    "level_max",
    "level_gain_14d",
    "days_since_levelup",
    "currency_net_7d",
    "social_7d",
    "account_age_days",
]
HORIZON = 14


def to_day(d: date) -> int:
    return (d - date(1970, 1, 1)).days


def from_day(n: int) -> date:
    return date.fromordinal(date(1970, 1, 1).toordinal() + int(n))


def prepare(events: pd.DataFrame) -> pd.DataFrame:
    """Add an integer ``day`` column (days since epoch) derived from ``ts``."""
    ev = events.copy()
    ev["day"] = pd.to_datetime(ev["ts"]).to_numpy().astype("datetime64[D]").astype(np.int64)
    return ev


def build_features(ev: pd.DataFrame, as_of: int) -> pd.DataFrame:
    """Feature matrix (index player_id) for every player seen by end of day ``as_of``."""
    sub = ev[ev["day"] <= as_of]  # <- point-in-time boundary: nothing later is ever read
    if sub.empty:
        return pd.DataFrame(columns=FEATURES, dtype=float)
    sess = sub[sub["event_type"] == "session"]
    players = pd.Index(sess["player_id"].unique(), name="player_id")

    def win(df: pd.DataFrame, n: int, offset: int = 0, how: str = "size") -> pd.Series:
        m = (df["day"] > as_of - offset - n) & (df["day"] <= as_of - offset)
        g = df[m].groupby("player_id")
        s = g.size() if how == "size" else g["value"].sum() if how == "sum" else g["value"].mean()
        return s.reindex(players).fillna(0.0)

    purchases = sub[sub["event_type"] == "purchase"]
    earn = sub[sub["event_type"] == "currency_earn"]
    spend_c = sub[sub["event_type"] == "currency_spend"]
    social = sub[sub["event_type"] == "social"]
    lvl = sub[sub["event_type"] == "level_up"]
    first = sub.groupby("player_id")["day"].min().reindex(players)
    last_sess = sess.groupby("player_id")["day"].max().reindex(players)
    lvl_now = lvl.groupby("player_id")["value"].max().reindex(players).fillna(1.0)
    lvl_then = (
        lvl[lvl["day"] <= as_of - 14]
        .groupby("player_id")["value"]
        .max()
        .reindex(players)
        .fillna(1.0)
    )
    last_up = lvl.groupby("player_id")["day"].max().reindex(players).fillna(first)

    out = pd.DataFrame(index=players)
    out["sessions_7d"] = win(sess, 7)
    out["sessions_prev_7d"] = win(sess, 7, 7)
    out["sessions_trend"] = out["sessions_7d"] - out["sessions_prev_7d"]
    out["sessions_28d"] = win(sess, 28)
    m7 = sess["day"] > as_of - 7
    out["active_days_7d"] = (
        sess[m7].groupby("player_id")["day"].nunique().reindex(players).fillna(0.0)
    )
    out["days_since_last_session"] = as_of - last_sess
    out["avg_session_min_7d"] = win(sess, 7, how="mean")
    out["spend_7d"] = win(purchases, 7, how="sum")
    out["spend_prev_7d"] = win(purchases, 7, 7, how="sum")
    out["spend_trend"] = out["spend_7d"] - out["spend_prev_7d"]
    out["spend_28d"] = win(purchases, 28, how="sum")
    out["level_max"] = lvl_now
    out["level_gain_14d"] = lvl_now - lvl_then
    out["days_since_levelup"] = as_of - last_up
    out["currency_net_7d"] = win(earn, 7, how="sum") - win(spend_c, 7, how="sum")
    out["social_7d"] = win(social, 7)
    out["account_age_days"] = as_of - first
    return out[FEATURES].astype(float)


def labels(ev: pd.DataFrame, as_of: int, horizon: int = HORIZON) -> pd.Series:
    """1 = churned: NO session in (as_of, as_of+horizon]. Uses only FUTURE events, by design."""
    fut = ev[(ev["event_type"] == "session") & (ev["day"] > as_of) & (ev["day"] <= as_of + horizon)]
    return (
        fut["player_id"].drop_duplicates().to_frame().assign(back=1).set_index("player_id")["back"]
    )


def active_mask(feats: pd.DataFrame, horizon: int = HORIZON) -> pd.Series:
    """Players still 'in the game' at the prediction date (already-lapsed ones are not scored)."""
    return feats["days_since_last_session"] < horizon


def materialize(ev: pd.DataFrame, days: list[int]) -> pd.DataFrame:
    """Long table (player_id, as_of_day, features...) for the given snapshot days."""
    parts = []
    for d in days:
        f = build_features(ev, d)
        f.insert(0, "as_of_day", d)
        parts.append(f.reset_index())
    return pd.concat(parts, ignore_index=True)


def training_days(
    min_day: int, max_day: int, horizon: int = HORIZON, warmup: int = 28, step: int = 7
) -> list[int]:
    """Snapshot days (weekly) with a warm-up for rolling windows and a fully observed label window."""
    return list(range(min_day + warmup, max_day - horizon + 1, step))


def attach_labels(ev: pd.DataFrame, snap: pd.DataFrame, horizon: int = HORIZON) -> pd.DataFrame:
    """Keep active players of each snapshot and attach the churn label."""
    rows = []
    for d, g in snap.groupby("as_of_day"):
        g = g[active_mask(g, horizon)].copy()
        back = labels(ev, int(d), horizon)  # type: ignore[arg-type]
        g["churn"] = (~g["player_id"].isin(back.index)).astype(int)
        rows.append(g)
    return pd.concat(rows, ignore_index=True)


Builder = Callable[[pd.DataFrame, int], pd.DataFrame]


def point_in_time_ok(builder: Builder, ev: pd.DataFrame, as_of: int) -> bool:
    """True iff features computed on the full log equal features computed on the log truncated at
    ``as_of`` (i.e. the builder never looked past it)."""
    full = builder(ev, as_of)
    trunc = builder(ev[ev["day"] <= as_of], as_of)
    return full.sort_index().equals(trunc.sort_index())
