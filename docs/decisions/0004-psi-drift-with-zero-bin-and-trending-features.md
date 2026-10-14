# 0004: PSI drift monitoring with a zero bin; trending features ignored

## Status
Accepted

## Context
The reference distribution is the champion's validation block. Most spend features are 0 for ~90% of players,
so plain decile edges collapse to two bins and a 3x change in purchase amounts was invisible. Account age, max
level and days since level-up grow with calendar time, so their PSI flags ageing, not drift.

## Decision
Zero-inflated features get a dedicated zero bin plus quantile bins over the non-zero part. `account_age_days`,
`level_max`, `days_since_levelup` are reported with flag `ignored`. Thresholds: warn 0.1, alert 0.25 (config).

## Consequences
On ~1,000 active players PSI is noisy: without any injected shift some session and spend features reach `warn`.
The eval gate therefore checks that an injected 3x spend shift raises mean spend-feature PSI over the same world
without the shift (measured lift 0.108), not that no flag ever fires. A per-feature bootstrap noise floor is the
next step.
