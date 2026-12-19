# `its`

Defined in `mboostrs._its`; exported as `mboostrs.causal.its`.


*Function*

```python
its(
    data,
    outcome,
    time,
    start,
    period=None,
    harmonics=2,
    covariates=(),
    horizons=None,
    errors='ar1',
    lags=None,
    level=0.95
)
```

Level and slope change of an interrupted time series.

Fits one series, one row per period, by segmented regression:

```python
outcome ~ 1 + time + post + ramp + seasonal terms + covariates
```

where `post` is 1 from `start` on and `ramp` is the time since the
last period before `start` (zero before it). The pre-intervention trend
is a straight line, on purpose: a smooth over time can bend through the
interruption and absorb the effect (`gam` and `gamboost` warn when a
formula does that).

**Parameters**

- `data` (frame with one row per period.)
- `outcome` (name of the outcome column.)
- `time` (name of the time column (numbers or dates), one row per value.)
- `start` (the first time value under the intervention.)
- `period` (seasonal period in units of ``time`` (12 for months in a year),): or None for no seasonal terms. Seasonality enters as `harmonics`
  sine and cosine pairs.
- `harmonics` (sine and cosine pairs of the seasonal period.)
- `covariates` (names of further columns entered linearly.)
- `horizons` (times since the last pre-intervention time at which to report): the effect; by default the end of the observed series.
- `errors` (``"ar1"`` (default) fits AR(1) errors, with the autocorrelation): chosen by restricted maximum likelihood, and takes the generalized
  least squares covariance; `"hac"` keeps ordinary
  least squares and uses the Newey-West covariance with `lags` lags
  (default `floor(4 * (n / 100) ** (2 / 9))`).
- `level` (interval coverage; intervals use a t distribution on the): residual degrees of freedom.

**Returns**

ITSResult

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/_its.py` lines 375-540](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/_its.py#L375-L540)
