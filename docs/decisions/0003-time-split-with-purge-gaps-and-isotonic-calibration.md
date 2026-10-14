# 0003: Time-ordered split with purge gaps; isotonic calibration on a separate block

## Status
Accepted

## Context
Rows are (player, weekly snapshot day). A random split would put the same player's neighbouring weeks in train
and test, and a label window (next 14 days) of a training row could overlap features of a test row.

## Decision
`model.split_days` cuts snapshot days into train | calibration | validation | test in time order, with a gap of
at least the 14-day horizon between blocks (asserted). Both models (logistic regression with log-scaled inputs,
histogram gradient boosting) are fit on train, calibrated with isotonic regression on the calibration block, and
the champion is chosen by validation Brier score. Test is reported, never used for a choice.

## Consequences
Test is the latest period, so it also measures decay: the test churn base rate (0.49) is higher than validation
(0.44), and calibration error rises from 0.042 to 0.094. That is reported, not hidden. Players appear in several
blocks (different dates); that is how the model is used, but it is not a cold-start evaluation.
