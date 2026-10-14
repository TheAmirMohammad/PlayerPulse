# 0002: One feature function; online store is a copy, not a recomputation

## Status
Accepted

## Context
Training/serving skew usually comes from computing a feature twice, once in a batch job and once in the request
path.

## Decision
`features.build_features(events, as_of_day)` is the only feature code. The nightly job writes its output to
`features_daily`, then `pipeline.sync_online` copies that snapshot to Redis (`pp:f:<player_id>` hashes) or to an
in-process dict when no Redis URL is set. The API reads only the online store. `pipeline.parity` compares the
two stores value by value for every player of a date; the eval gate requires 0 mismatches.

## Consequences
Online features are as fresh as the last batch (daily), not real-time. A streaming update would need a second
code path, which is exactly what this decision avoids; it would need its own parity check.
