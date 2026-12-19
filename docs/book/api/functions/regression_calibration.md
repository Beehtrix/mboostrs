# `regression_calibration`

Defined in `mboostrs._measurement`; exported as `mboostrs.causal.regression_calibration`.


*Function*

```python
regression_calibration(
    data,
    outcome,
    measured,
    gold=None,
    covariates=(),
    level=0.95,
    n_boot=500,
    seed=0
)
```

Slope of an outcome on an exposure that is measured with error.

**Parameters**

- `data` (frame with the outcome, the measurement(s), the covariates and,): for the validation design, the gold-standard column.
- `outcome` (name of the numeric outcome column.)
- `measured` (name of the error-prone measurement, or a tuple of two or more): names of replicate measurements of the same exposure.
- `gold` (name of the true exposure, observed on a subset of rows (missing): elsewhere). With `gold` the validation design is used; without it,
  `measured` must hold at least two replicates.
- `covariates` (names of columns adjusted for in both stages, linearly.)
- `level` (coverage of the bootstrap percentile interval.)
- `n_boot` (bootstrap draws; each resamples rows and repeats both stages.)
- `seed` (random seed of the bootstrap.)

**Returns**

MeasurementErrorResult
    The corrected slope with its interval, the naive slope, the
    reliability and the assumptions.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

**Notes**

Both designs assume classical, non-differential error and an outcome
linear in the true exposure. For an exposure with a replicate that may
also act as an instrument, `mboostrs.causal.iv_effect` with
`continuous_treatment=True` gives the same slope with flexible
covariate adjustment.

Source: [`python/mboostrs/_measurement.py` lines 146-231](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/_measurement.py#L146-L231)
