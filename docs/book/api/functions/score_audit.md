# `score_audit`

Defined in `mboostrs.score_audit`; exported as `mboostrs.score_audit`.


*Function*

```python
score_audit(
    data,
    outcome,
    score,
    by=None,
    fp_cost=None,
    fn_cost=None,
    bins=10,
    folds=5,
    seed=0
)
```

Audit an external probability score: calibration, recalibration, costs.

**Parameters**

- `data` (frame with the outcome and the score.)
- `outcome` (name of a 0/1 outcome column.)
- `score` (name of the score column, a probability in [0, 1].)
- `by` (optional name of a grouping column (a channel, a region). Calibration): is reported and the recalibration fitted within each group.
- `fp_cost, fn_cost` (cost of a false alarm and of a missed positive. With): both, the result compares alert policies on expected cost.
- `bins` (equal-count score bins per group in the calibration table.)
- `folds` (folds for the out-of-fold recalibration and threshold choice.)
- `seed` (seed of the fold assignment.)

**Returns**

ScoreAudit
    `groups` (prevalence, mean score, calibration intercept and slope,
    Brier before and after recalibration, the raw threshold),
    `calibration` (binned observed rates with Wilson intervals),
    `costs` (policies scored out of fold) and the per-row
    `recalibrated` probabilities.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

**Notes**

With a calibrated probability `p`, alerting costs `fp_cost * (1 - p)`
in expectation and not alerting costs `fn_cost * p`, so the cost-optimal
rule alerts when `p >= fp_cost / (fp_cost + fn_cost)`. The audit applies
that cutoff to the recalibrated probabilities. The policies compared are:
alert on no row, alert on every row, alert when the raw score is at least
0.5, alert at the raw-score threshold with the lowest cost on the training
folds (one threshold per group), and alert at the cutoff on the
recalibrated probability. Each is scored on rows its choices did not see.

Source: [`python/mboostrs/score_audit.py` lines 212-359](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/score_audit.py#L212-L359)
