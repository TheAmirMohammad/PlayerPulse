# 0006: End-to-end eval as a CI regression gate

## Status
Accepted

## Context
Thresholds and features were chosen while looking at the same generator, so the numbers are not a claim about
real players.

## Decision
`playerpulse eval --gate` builds two fresh synthetic worlds (seed 7, 3,000 players; one with a 3x spend shift
from day 190), runs the full pipeline, and fails CI if: champion test ROC AUC < 0.75, champion test Brier does
not beat the base-rate predictor, test ECE > 0.12, any offline/online mismatch, the point-in-time check fails,
A/A false-positive rate > 12%, or the spend shift raises spend PSI by less than 0.05.

## Consequences
Thresholds sit below measured values to catch regressions, not to certify quality.
