"""Population Stability Index drift monitoring (features and score distribution)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from playerpulse.features import FEATURES

SCORE = "__score__"


# Features that grow with calendar time by construction; PSI on them flags ageing, not drift.
TRENDING = {"account_age_days", "level_max", "days_since_levelup"}


def _edges(x: np.ndarray, bins: int) -> np.ndarray:
    """Quantile edges; a point mass at 0 (non-spenders, no social...) gets its own bin so the
    quantiles of the non-zero part stay informative for zero-inflated features."""
    pos = x[x > 0]
    if len(pos) and (x == 0).mean() > 1 / bins:
        q = np.quantile(pos, np.linspace(0, 1, bins // 2 + 1))
        return np.unique(np.concatenate([[x.min(), 1e-9], q]))
    return np.unique(np.quantile(x, np.linspace(0, 1, bins + 1)))


def _props(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    idx = np.digitize(x, edges[1:-1]) if len(edges) > 2 else np.zeros(len(x), dtype=int)
    c = np.bincount(idx, minlength=max(len(edges) - 1, 1)).astype(float)
    return c / max(c.sum(), 1.0)


def make_reference(feats: pd.DataFrame, scores: np.ndarray, bins: int = 10) -> dict:
    ref = {}
    for name, x in [*((f, feats[f].to_numpy()) for f in FEATURES), (SCORE, scores)]:
        e = _edges(x, bins)
        ref[name] = {"edges": e.tolist(), "props": _props(x, e).tolist()}
    return ref


def psi(ref: dict, x: np.ndarray) -> float:
    e = np.array(ref["edges"])
    a = np.clip(_props(x, e), 1e-4, None)
    r = np.clip(np.array(ref["props"]), 1e-4, None)
    return float(np.sum((a - r) * np.log(a / r)))


def flag(value: float, warn: float, alert: float) -> str:
    return "alert" if value >= alert else "warn" if value >= warn else "ok"


def report(ref: dict, feats: pd.DataFrame, scores: np.ndarray, warn: float, alert: float) -> dict:
    out = {}
    for name, x in [*((f, feats[f].to_numpy()) for f in FEATURES), (SCORE, scores)]:
        v = psi(ref[name], x)
        out[name] = {"psi": v, "flag": "ignored" if name in TRENDING else flag(v, warn, alert)}
    return out
