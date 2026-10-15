# 0007: Pseudonymous ids, retention window, deletion

## Status
Accepted

## Context
Player telemetry in the EU is personal data even without names.

## Decision
The generator emits only `p_<16 hex>` ids: HMAC-SHA256 of the raw index keyed with `PLAYERPULSE_ID_SALT`. The API
validates that shape on every path parameter. `DELETE /players/{id}` (admin token) and
`playerpulse delete-player` remove the player from events, features, scores, experiment assignments, outcomes
and the online store. `playerpulse purge` drops events older than `PLAYERPULSE_RETENTION_DAYS`.

## Consequences
Trained model artifacts are not retrained on deletion; a deleted player's influence stays in the current model
until the next training run. Logs never contain player ids. The admin token is a shared secret, not real auth.
