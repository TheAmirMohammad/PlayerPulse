"""Synthetic player telemetry. Everything here is invented; no real player data is used.

Assumptions (also in README):

* Four archetypes (casual, regular, whale, social) differ in session rate, purchase
  propensity/size, social activity and baseline disengagement decay.
* Each player has a latent engagement multiplier ``m`` (starts at 1). It decays daily at an
  archetype rate, gets an extra decay when the player has not levelled up for 7+ days
  (frustration), gets random life-event shocks (m *= 0.4, p=0.4%/day) and noise.
* Daily sessions ~ Poisson(rate * m * weekend_factor). Purchases, level-ups, currency flows and
  social events are generated per session, scaled by m.
* CHURN MECHANISM BUILT IN: when m < 0.12 a player quits for good with prob 0.35/day; every
  active player also has a 0.2%/day random quit hazard. After quitting there are no events.
* So churn is *predictable from behaviour* (falling sessions, stalled progression, spend dying
  off) plus irreducible noise (shocks, random hazard). The observable label used by the model is
  "no session in the next 14 days", which is a proxy for the latent quit.
* Optional drift scenario: purchase amounts multiplied by ``spend_mult_after`` from day
  ``drift_start_day`` (used to test drift monitoring).

Ids are pseudonymous: HMAC-SHA256(salt, raw_index), truncated.
"""

from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

SESSION, LEVEL_UP, PURCHASE = "session", "level_up", "purchase"
CURR_EARN, CURR_SPEND, SOCIAL = "currency_earn", "currency_spend", "social"
EVENT_TYPES = [SESSION, LEVEL_UP, PURCHASE, CURR_EARN, CURR_SPEND, SOCIAL]

# share, sessions/day, daily decay, purchase prob/session, mean spend (usd), social prob/session
ARCHETYPES = {
    "casual": (0.50, 0.7, 0.020, 0.005, 3.0, 0.05),
    "regular": (0.30, 1.6, 0.008, 0.020, 5.0, 0.15),
    "whale": (0.05, 2.5, 0.004, 0.120, 25.0, 0.20),
    "social": (0.15, 1.2, 0.010, 0.030, 4.0, 0.60),
}


@dataclass(frozen=True)
class GenConfig:
    n_players: int = 3000
    n_days: int = 210
    start: date = date(2026, 1, 1)
    seed: int = 7
    id_salt: str = "change-me-too"
    drift_start_day: int | None = None
    spend_mult_after: float = 1.0


def pseudonymize(raw: str, salt: str) -> str:
    return "p_" + hmac.new(salt.encode(), raw.encode(), hashlib.sha256).hexdigest()[:16]


def generate(cfg: GenConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (events, truth). ``truth`` holds archetype/signup/latent quit day, for validation only."""
    rng = np.random.default_rng(cfg.seed)
    n = cfg.n_players
    names = list(ARCHETYPES)
    arch = rng.choice(len(names), size=n, p=[ARCHETYPES[k][0] for k in names])
    p = np.array([ARCHETYPES[k][1:] for k in names])[arch]
    rate, decay, p_buy, spend_mu, p_soc = p.T
    signup = rng.integers(0, max(cfg.n_days - 14, 1), size=n)  # continuous signups: stationary-ish
    m = np.ones(n)
    level = np.ones(n)
    last_up = signup.astype(float)
    quit_day = np.full(n, -1)
    active = np.zeros(n, dtype=bool)
    chunks: list[pd.DataFrame] = []
    ids = np.array([pseudonymize(f"user-{i}", cfg.id_salt) for i in range(n)])
    t0 = datetime.combine(cfg.start, datetime.min.time())

    def emit(idx: np.ndarray, day: int, etype: str, values: np.ndarray, secs: np.ndarray) -> None:
        if len(idx):
            ts = pd.to_datetime(t0 + timedelta(days=day)) + pd.to_timedelta(secs, unit="s")
            chunks.append(
                pd.DataFrame(
                    {"player_id": ids[idx], "ts": ts, "event_type": etype, "value": values}
                )
            )

    for d in range(cfg.n_days):
        active |= signup == d
        if d > 0:
            frustrated = (d - last_up) > 7
            m = m * (1 - decay - 0.03 * frustrated) + rng.normal(0, 0.03, n)
            m = np.where(rng.random(n) < 0.004, m * 0.4, m)
            m = np.clip(m, 0.0, 1.5)
            q = active & (((m < 0.12) & (rng.random(n) < 0.35)) | (rng.random(n) < 0.002))
            quit_day[q] = d
            active &= ~q
        weekend = 1.25 if (cfg.start + timedelta(days=d)).weekday() >= 5 else 1.0
        cnt = np.where(active, rng.poisson(rate * m * weekend), 0)
        idx = np.repeat(np.arange(n), cnt)
        if len(idx) == 0:
            continue
        k = len(idx)
        secs = rng.uniform(0, 86399, k)
        emit(idx, d, SESSION, rng.lognormal(1.5, 0.5, k), secs)
        mm = m[idx]
        buy = rng.random(k) < p_buy[idx] * (0.5 + mm)
        mult = (
            cfg.spend_mult_after
            if cfg.drift_start_day is not None and d >= cfg.drift_start_day
            else 1.0
        )
        emit(
            idx[buy],
            d,
            PURCHASE,
            rng.lognormal(np.log(spend_mu[idx[buy]]), 0.4) * mult,
            np.clip(secs[buy] + 60, 0, 86399),
        )
        emit(
            idx,
            d,
            CURR_EARN,
            rng.lognormal(4.0, 0.5, k) * (0.5 + mm),
            np.clip(secs + 120, 0, 86399),
        )
        sp = rng.random(k) < 0.4
        emit(
            idx[sp],
            d,
            CURR_SPEND,
            rng.lognormal(3.8, 0.5, sp.sum()),
            np.clip(secs[sp] + 180, 0, 86399),
        )
        soc = rng.random(k) < p_soc[idx] * mm
        emit(idx[soc], d, SOCIAL, np.ones(soc.sum()), np.clip(secs[soc] + 240, 0, 86399))
        ups = rng.binomial(cnt, np.clip(0.12 / (1 + level / 20) * m, 0, 1))
        upi = np.flatnonzero(ups > 0)
        level[upi] += ups[upi]
        last_up[upi] = d
        emit(upi, d, LEVEL_UP, level[upi], rng.uniform(0, 86399, len(upi)))

    ev = (
        pd.concat(chunks, ignore_index=True).sort_values("ts", kind="stable").reset_index(drop=True)
    )
    truth = pd.DataFrame(
        {
            "player_id": ids,
            "archetype": [names[a] for a in arch],
            "signup_day": signup,
            "latent_quit_day": quit_day,
        }
    )
    return ev, truth
