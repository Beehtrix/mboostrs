# `MarginalEffectResult`

Defined in `mboostrs.effects`; exported as `mboostrs.results.MarginalEffectResult`.


*Class*

```python
MarginalEffectResult(
    estimate: float,
    individual: numpy.ndarray,
    lower_value: numpy.ndarray,
    upper_value: numpy.ndarray,
    lower_prediction: numpy.ndarray,
    upper_prediction: numpy.ndarray,
    weights: numpy.ndarray,
    observation_ids: numpy.ndarray,
    variable: str,
    scale: str,
    parameter: str | None,
    population: str,
    step: float,
    support: dict,
    uncertainty: str = 'none',
    causal: bool = False,
    dependence: dict | None = None
) -> None
```

Average and row-specific finite derivatives of the full prediction.

Source: [`python/mboostrs/effects.py` lines 627-720](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/effects.py#L627-L720)

## Members

| Member | Kind | Summary |
|---|---|---|
| `interval` | Property | ``(lower, upper)`` of the cluster-bootstrap interval, or None. |
| `to_frame` | Method | One row per local finite derivative. |
| `to_dict` | Method | A JSON-safe record; the per-row evidence only on request. |
| `describe` | Method | State the derivative target, scale, step, population, and limits. |

(marginaleffectresult-interval)=
## `MarginalEffectResult.interval`

*Property* of `MarginalEffectResult`

```python
MarginalEffectResult.interval
```

`(lower, upper)` of the cluster-bootstrap interval, or None.

Source: [`python/mboostrs/effects.py` lines 670-675](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/effects.py#L670-L675)

(marginaleffectresult-to_frame)=
## `MarginalEffectResult.to_frame`

*Method* of `MarginalEffectResult`

```python
MarginalEffectResult.to_frame(output='auto')
```

One row per local finite derivative.

Source: [`python/mboostrs/effects.py` lines 677-690](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/effects.py#L677-L690)

(marginaleffectresult-to_dict)=
## `MarginalEffectResult.to_dict`

*Method* of `MarginalEffectResult`

```python
MarginalEffectResult.to_dict(*, include_arrays=False)
```

A JSON-safe record; the per-row evidence only on request.

Source: [`python/mboostrs/effects.py` lines 699-706](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/effects.py#L699-L706)

(marginaleffectresult-describe)=
## `MarginalEffectResult.describe`

*Method* of `MarginalEffectResult`

```python
MarginalEffectResult.describe() -> str
```

State the derivative target, scale, step, population, and limits.

Source: [`python/mboostrs/effects.py` lines 708-720](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/effects.py#L708-L720)
