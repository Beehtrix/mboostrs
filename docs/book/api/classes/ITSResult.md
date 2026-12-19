# `ITSResult`

Defined in `mboostrs._its`; exported as `mboostrs.causal.ITSResult`.


*Class*

```python
ITSResult(
    level_change: dict,
    slope_change: dict,
    effects: tuple[dict, ...],
    coefficients: dict,
    level: float,
    outcome: str,
    time: str,
    start: float,
    errors: str,
    diagnostics: dict,
    assumptions: tuple[str, ...] = ('the pre-intervention trend, with its seasonal terms, would have continued without the intervention', 'the intervention starts at the stated time, with no anticipation before it', 'nothing else that changes the outcome starts at the same time', 'the effect is a change in level and a change in slope; any other shape is averaged into those two numbers'),
    notes: tuple[str, ...] = <factory>
) -> None
```

Segmented regression of an interrupted series.

`level_change` is the jump at the interruption: the post-intervention
line minus the pre-intervention line, at the last pre-intervention time.
`slope_change` is the change in slope per unit of `time`. `effects`
gives the effect at each horizon, `level_change + slope_change * h`,
where `h` is the time since the last pre-intervention time. Standard
errors come from `errors`: `"ar1"` (generalized least squares with
AR(1) errors, the autocorrelation chosen by REML) or `"hac"`
(Newey-West).

Source: [`python/mboostrs/_its.py` lines 217-288](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/_its.py#L217-L288)

## Members

| Member | Kind | Summary |
|---|---|---|
| `to_frame` | Method | The effect at each horizon, one row per horizon. |
| `to_dict` | Method | A JSON-safe record of the estimates and diagnostics. |
| `describe` | Method | The estimates, their uncertainty and what they rest on. |

(itsresult-to_frame)=
## `ITSResult.to_frame`

*Method* of `ITSResult`

```python
ITSResult.to_frame(output='auto')
```

The effect at each horizon, one row per horizon.

Source: [`python/mboostrs/_its.py` lines 244-247](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/_its.py#L244-L247)

(itsresult-to_dict)=
## `ITSResult.to_dict`

*Method* of `ITSResult`

```python
ITSResult.to_dict(*, include_arrays=False)
```

A JSON-safe record of the estimates and diagnostics.

Source: [`python/mboostrs/_its.py` lines 249-251](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/_its.py#L249-L251)

(itsresult-describe)=
## `ITSResult.describe`

*Method* of `ITSResult`

```python
ITSResult.describe() -> str
```

The estimates, their uncertainty and what they rest on.

Source: [`python/mboostrs/_its.py` lines 259-288](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/_its.py#L259-L288)
