# 0005: Experiment outcomes are simulated and labelled as such

## Status
Accepted

## Context
There is no real retention offer. Any measured effect follows from what the simulation assumes.

## Decision
Assignment is real: SHA-256 of `salt:player_id` mapped to [0,1), so it is deterministic and independent of the
risk score. Control outcomes are real generator behaviour (did the player have a session in the 14 days after
the snapshot). Treated players who would have churned are "saved" with probability `true_uplift`, a request
parameter. Every result carries `outcome_source: "simulated"`. The analysis is a two-proportion difference with
a 95% Wald interval and a pooled z-test.

## Consequences
The interesting outputs are the uncertainty and the A/A behaviour, not the effect size. The eval reports a run
with uplift 0.3 and runs with uplift 0; 100 A/A re-randomizations measure the false-positive rate (1 of 100 at
seed 7). One of the two documented uplift-0 runs is itself a false positive (p = 0.049), which is the point:
small segments (~120 players) give wide intervals.
