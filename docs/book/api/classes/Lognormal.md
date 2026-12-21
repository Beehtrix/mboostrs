# `Lognormal`

Defined in `mboostrs.families`; exported as `mboostrs.Lognormal`.


*Class*

```python
Lognormal()
```

Log-normal accelerated-failure-time model for right-censored data.

Takes a `Surv(time, status)` response and models log survival time as
normal, which gives a hazard that rises and then falls — appropriate when
risk peaks some time after the origin rather than decaying monotonically.

For a positive response that is not a survival time, such as a duration,
cost or price, use `LogNormalLSS`, which models the mean and the
standard deviation of `log(y)` and gives conditional quantiles, or
`mb.autofit(data, "y", family="lognormallss")`.

Source: [`python/mboostrs/families.py` lines 349-360](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/families.py#L349-L360)
