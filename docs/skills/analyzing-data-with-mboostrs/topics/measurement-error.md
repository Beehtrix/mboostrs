# An exposure measured with error

When a continuous exposure is observed only through a noisy measurement
(a sensor, a self-report, a single lab draw), a model fitted on the
measurement understates the exposure's effect. With classical error,
`W = X + U` and `U` independent of everything else, the slope on `W` is the
slope on the true `X` times the reliability: the variance of `X` divided by
the variance of `W`, after the covariates. The interval is not widened to match: a fit on `W` reports the
attenuated slope with full confidence. A boosted or REML fit on `W` is
attenuated in the same way; flexibility does not remove the error.

Look for this when the exposure is known to be noisy, when two measurements
of it disagree, or when a validation study gives its reliability. The data
cannot reveal the error from one measurement alone.

## Two corrections

`mb.causal.regression_calibration(data, outcome, measured, gold=None,
covariates=())` replaces the measurement by an estimate of `E[X | W, Z]` and
refits the outcome on it. It needs one of two designs:

- replicates: `measured=("sensor_a", "sensor_b")`, two or more
  measurements of the same exposure per row with independent errors of equal
  variance. Their disagreement measures the error variance.
- a validation subset: `measured="sensor_a", gold="x_true"`, the true
  exposure on some rows and missing elsewhere. The rows with it must be a
  random subset.

The result gives `estimate` with a bootstrap `interval` that repeats both
stages, `naive_estimate` (the slope on the measurement as observed),
`reliability` and the assumptions. The outcome model is linear in the
exposure and the covariates. On 300 simulated data sets of 2,000 rows with
reliability about 0.5 the 95% intervals covered 92% (replicates) and 94%
(validation subset).

`mb.causal.iv_effect(data, spec, "sensor_b", continuous_treatment=True)` with
`spec.treatment="sensor_a"` uses the second replicate as an instrument for
the first. The covariates enter through boosted nuisance models, so their
effect need not be linear; the instrument's error must be independent of the
first measurement's. Read `causal-instruments` for its assumptions and the
first-stage check.

```python
import numpy as np
import mboostrs as mb

rng = np.random.default_rng(7)
n = 3000
z = rng.normal(size=n)
x = 0.6 * z + rng.normal(0, 0.8, n)
y = 2.25 * x + 0.8 * z + rng.normal(0, 1.5, n)
data = {"y": y, "z": z,
        "sensor_a": x + rng.normal(0, 1.06, n),
        "sensor_b": x + rng.normal(0, 1.06, n)}

res = mb.causal.regression_calibration(data, "y", ("sensor_a", "sensor_b"),
                                       covariates=("z",), n_boot=200)
print(res.describe())
```
