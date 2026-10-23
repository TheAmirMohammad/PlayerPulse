"""Deterministic assignment and two-proportion A/B analysis.

The retention offer is SIMULATED: control outcomes are the generator's real future behaviour
(session in the next horizon or not); for treated players who would have churned, the offer
"saves" each one with probability ``true_uplift``. The measured effect therefore follows from
that assumption by construction; the point is the assignment and the uncertainty, not the number.
"""

from __future__ import annotations

import hashlib
import math

import numpy as np
from scipy.stats import norm


def assign(player_id: str, salt: str, treat_fraction: float) -> str:
    """Stable hash bucket in [0, 1): same player + salt always lands in the same group."""
    h = int.from_bytes(hashlib.sha256(f"{salt}:{player_id}".encode()).digest()[:8], "big")
    return "treatment" if h / 2**64 < treat_fraction else "control"


def simulate_retained(
    would_retain: np.ndarray, treated: np.ndarray, true_uplift: float, seed: int
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    saved = treated & ~would_retain & (rng.random(len(would_retain)) < true_uplift)
    return would_retain | saved


def analyze(retained_t: np.ndarray, retained_c: np.ndarray, alpha: float = 0.05) -> dict:
    """Difference in retention rate (treatment - control), Wald CI, two-sided z-test p-value."""
    nt, nc = len(retained_t), len(retained_c)
    if nt == 0 or nc == 0:
        return {"n_treatment": nt, "n_control": nc, "error": "empty group"}
    pt, pc = float(retained_t.mean()), float(retained_c.mean())
    diff = pt - pc
    se = math.sqrt(pt * (1 - pt) / nt + pc * (1 - pc) / nc)
    z = norm.ppf(1 - alpha / 2)
    pool = (retained_t.sum() + retained_c.sum()) / (nt + nc)
    se0 = math.sqrt(pool * (1 - pool) * (1 / nt + 1 / nc))
    p = float(2 * norm.sf(abs(diff) / se0)) if se0 > 0 else 1.0
    lo, hi = diff - z * se, diff + z * se
    return {
        "n_treatment": nt,
        "n_control": nc,
        "retention_treatment": pt,
        "retention_control": pc,
        "effect": diff,
        "ci_low": lo,
        "ci_high": hi,
        "confidence": 1 - alpha,
        "p_value": p,
        "distinguishable_from_zero": bool(lo > 0 or hi < 0),
    }
