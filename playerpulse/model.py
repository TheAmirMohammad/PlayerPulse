"""Logistic-regression baseline vs HistGradientBoosting, isotonic calibration, time-ordered split."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from playerpulse import drift
from playerpulse.features import FEATURES, HORIZON


def _slog(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.log1p(np.abs(x))


def make_estimator(kind: str):
    if kind == "logreg":
        return make_pipeline(
            FunctionTransformer(_slog), StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)
        )
    if kind == "hgb":
        return HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.05,
            max_leaf_nodes=15,
            early_stopping=False,
            random_state=0,
        )
    raise ValueError(kind)


@dataclass
class ModelBundle:
    kind: str
    estimator: object
    calibrator: IsotonicRegression
    medians: dict[str, float]
    reference: dict = field(default_factory=dict)

    def predict(self, X: pd.DataFrame, calibrated: bool = True) -> np.ndarray:
        raw = self.estimator.predict_proba(X[FEATURES].to_numpy())[:, 1]  # type: ignore[attr-defined]
        return self.calibrator.predict(raw) if calibrated else raw

    def explain(self, row: pd.Series, top: int = 3) -> list[dict]:
        """Occlusion: change in risk when one feature is replaced by its training median."""
        x = row[FEATURES].to_frame().T.astype(float)
        base = float(self.predict(x)[0])
        occl = pd.concat([x.assign(**{f: self.medians[f]}) for f in FEATURES], ignore_index=True)
        delta = base - self.predict(occl)
        order = np.argsort(-np.abs(delta))[:top]
        return [
            {
                "feature": FEATURES[i],
                "value": float(x.iloc[0][FEATURES[i]]),
                "contribution": float(delta[i]),
            }
            for i in order
        ]


def split_days(days: list[int], horizon: int = HORIZON) -> dict[str, list[int]]:
    """Train | calibration | validation | test, in time order, with a purge gap >= horizon between
    blocks so no label window of an earlier block overlaps the feature dates of a later one."""
    days = sorted(days)
    n = len(days)
    step = days[1] - days[0]
    g = math.ceil(horizon / step)
    k = max(2, n // 8)
    a = round(0.35 * n)
    b, c = a + g + k, a + g + k + g + k
    out = {
        "train": days[:a],
        "calib": days[a + g : b],
        "val": days[b + g : c],
        "test": days[c + g :],
    }
    seq = [out[x] for x in ("train", "calib", "val", "test")]
    for prev, nxt in itertools.pairwise(seq):
        assert nxt[0] - prev[-1] > horizon, "purge gap violated"
    return out


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    idx = np.minimum((p * bins).astype(int), bins - 1)
    tot = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            tot += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(tot)


def reliability(y: np.ndarray, p: np.ndarray, bins: int = 10) -> list[dict]:
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return [
        {
            "bin": f"{b / bins:.1f}-{(b + 1) / bins:.1f}",
            "n": int(m.sum()),
            "mean_pred": float(p[m].mean()),
            "observed": float(y[m].mean()),
        }
        for b in range(bins)
        if (m := idx == b).any()
    ]


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {
        "n": len(y),
        "base_rate": float(y.mean()),
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p)),
        "ece": ece(y, p),
    }


def train_models(data: pd.DataFrame, days: list[int], horizon: int = HORIZON) -> dict:
    """``data`` = labelled snapshot rows. Returns bundles, metrics, reliability tables, champion."""
    sp = split_days(days, horizon)
    blk = {k: data[data["as_of_day"].isin(v)] for k, v in sp.items()}
    Xtr, ytr = blk["train"][FEATURES].to_numpy(), blk["train"]["churn"].to_numpy()
    bundles: dict = {}
    mets: dict = {}
    rel: dict = {}
    for kind in ("logreg", "hgb"):
        est = make_estimator(kind).fit(Xtr, ytr)
        raw_cal = est.predict_proba(blk["calib"][FEATURES].to_numpy())[:, 1]
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(
            raw_cal, blk["calib"]["churn"].to_numpy()
        )
        b = ModelBundle(
            kind,
            est,
            iso,
            medians={str(k): float(v) for k, v in blk["train"][FEATURES].median().items()},
        )
        vp = b.predict(blk["val"])
        b.reference = drift.make_reference(blk["val"], vp)
        bundles[kind] = b
        mets[kind], rel[kind] = {}, {}
        for part in ("val", "test"):
            y = blk[part]["churn"].to_numpy()
            for cal in (False, True):
                p = b.predict(blk[part], calibrated=cal)
                tag = f"{part}_{'calibrated' if cal else 'raw'}"
                mets[kind][tag] = metrics(y, p)
                rel[kind][tag] = reliability(y, p)
    base = float(blk["train"]["churn"].mean())
    yt = blk["test"]["churn"].to_numpy()
    mets["train_base_rate_predictor"] = {"test": metrics(yt, np.full(len(yt), base))}
    champion = min(("logreg", "hgb"), key=lambda k: mets[k]["val_calibrated"]["brier"])
    return {
        "bundles": bundles,
        "metrics": mets,
        "reliability": rel,
        "champion": champion,
        "split": {k: [int(d) for d in v] for k, v in sp.items()},
        "rows": {k: len(v) for k, v in blk.items()},
    }
