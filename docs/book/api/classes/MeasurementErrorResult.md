# `MeasurementErrorResult`

Defined in `mboostrs._measurement`; exported as `mboostrs.causal.MeasurementErrorResult`.


*Class*

```python
MeasurementErrorResult(
    estimate: float,
    standard_error: float,
    interval: tuple[float, float],
    level: float,
    naive_estimate: float,
    reliability: float,
    design: str,
    outcome: str,
    measured: tuple[str, ...],
    gold: str | None,
    covariates: tuple[str, ...],
    n: int,
    n_validation: int | None,
    n_boot: int,
    assumptions: tuple[str, ...],
    notes: tuple[str, ...] = <factory>
) -> None
```

A slope corrected for measurement error in the exposure.

`estimate` is the corrected slope of the outcome on the true exposure,
`naive_estimate` the slope on the measurement as observed (the mean of
the replicates for that design). `reliability` is the share of the
measurement's variance, after the covariates, that is true exposure: the
factor by which the naive slope is attenuated.

Source: [`python/mboostrs/_measurement.py` lines 45-100](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/_measurement.py#L45-L100)

## Members

| Member | Kind | Summary |
|---|---|---|
| `to_dict` | Method | A JSON-safe record of the estimates and the design. |
| `describe` | Method | The corrected slope, the naive one, and what the correction rests on. |

(measurementerrorresult-to_dict)=
## `MeasurementErrorResult.to_dict`

*Method* of `MeasurementErrorResult`

```python
MeasurementErrorResult.to_dict(*, include_arrays=False)
```

A JSON-safe record of the estimates and the design.

Source: [`python/mboostrs/_measurement.py` lines 73-75](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/_measurement.py#L73-L75)

(measurementerrorresult-describe)=
## `MeasurementErrorResult.describe`

*Method* of `MeasurementErrorResult`

```python
MeasurementErrorResult.describe() -> str
```

The corrected slope, the naive one, and what the correction rests on.

Source: [`python/mboostrs/_measurement.py` lines 83-100](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/_measurement.py#L83-L100)
