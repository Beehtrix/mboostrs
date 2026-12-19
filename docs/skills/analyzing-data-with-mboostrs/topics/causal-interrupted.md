# Interrupted time series

For one series, one row per period, with an intervention that starts at a
known time: a policy from a given month, a price change on a given day. The
question is how the series moved at and after that time, against the trend
it was on.

## The estimate with its

`mb.causal.its(data, outcome, time, start=...)` fits the segmented
regression

```
outcome ~ 1 + time + post + ramp + seasonal terms + covariates
```

where `post` is 1 from `start` on and `ramp` is the time since the last
period before `start`. The result gives:

- `level_change`: the jump at the interruption, with standard error and
  interval.
- `slope_change`: the change in slope per unit of `time`.
- `effects` and `to_frame()`: the effect `level_change + slope_change * h`
  at each of `horizons` (default: the end of the series), with
  `observed_after` False for a horizon past the data.
- `diagnostics`: the periods before and after, the AR(1) coefficient, the
  residual lag-1 autocorrelation and a Ljung-Box test.

`period=12` with monthly data adds `harmonics` sine and cosine pairs for the
season; `covariates=` adds columns entered linearly. `errors="ar1"` (the
default) fits AR(1) errors with the autocorrelation chosen by REML;
`errors="hac"` keeps least squares and takes a Newey-West covariance. With
72 monthly values and AR(1) errors at 0.6, the AR(1) intervals covered 94%
of the time in simulation and the Newey-West ones about 75%, so use `hac`
only for long series or when the AR(1) residual test fails.

The pre-intervention trend is a straight line on purpose. The estimate
assumes that this trend and the seasonal pattern would have continued
without the intervention, that nothing else changed at the same time, and
that the effect is a change in level and in slope. `result.describe()`
states them. For several units observed over time, use `did` (topic
`causal-panel`).

## The smooth-over-time trap

A formula such as `y ~ bbs(month) + bols(post) + bols(since)` lets the
smooth bend through the interruption and take the jump and the change in
slope, so `post` and `since` measure little whatever the intervention did.
`gam` and `gamboost` raise an `InterventionAbsorptionWarning` when a `bbs`
or `bmono` term over a column sits beside a term whose column is a step or
a ramp in it. The check reads the data, not the names.

```python
import numpy as np
import mboostrs as mb

rng = np.random.default_rng(1)
t = np.arange(1, 61)
noise = np.zeros(60)
for i in range(1, 60):
    noise[i] = 0.5 * noise[i - 1] + rng.normal()
since = np.maximum(t - 36, 0)
y = 20 + 0.1 * t + 3 * np.sin(2 * np.pi * t / 12) + 0.3 * since + noise
data = {"month": t, "y": y}

res = mb.causal.its(data, "y", "month", start=37, period=12, horizons=(6, 24))
print(res.describe())
print(res.to_frame())
```
