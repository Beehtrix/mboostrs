# `DiDResult`

Defined in `mboostrs._did`; exported as `mboostrs.causal.DiDResult`.


*Class*

```python
DiDResult(
    estimate: float,
    standard_error: float,
    interval: tuple[float, float],
    level: float,
    outcome: str,
    entity: str,
    time: str,
    control: str,
    group_time: tuple[dict, ...],
    event_study: tuple[dict, ...],
    by_cohort: tuple[dict, ...],
    pretrend: dict,
    twfe: dict,
    diagnostics: dict,
    assumptions: tuple[str, ...] = ("parallel trends: without treatment, the average outcome of each cohort would have changed over time as the comparison entities' did", "no anticipation: an entity's outcome before its adoption period does not respond to the coming treatment", 'absorbing treatment: once an entity is treated it stays treated', "no interference: one entity's treatment does not change another's outcome"),
    notes: tuple[str, ...] = <factory>
) -> None
```

Group-time ATTs under staggered adoption and their averages.

`estimate` is the overall ATT: the average of the post-adoption
group-time effects, each cohort weighted by its number of entities, so
it is the average effect over treated entity-periods. `event_study`
averages the same cells by periods since adoption, `by_cohort` by
cohort. `pretrend` tests whether the pre-adoption placebo cells are
zero, by their largest |t| and by their mean; a small p-value is
evidence against parallel trends.

Source: [`python/mboostrs/_did.py` lines 52-152](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/_did.py#L52-L152)

## Members

| Member | Kind | Summary |
|---|---|---|
| `to_frame` | Method | One of the result's tables as a frame. |
| `to_dict` | Method | A JSON-safe record of the estimates, tables and diagnostics. |
| `describe` | Method | The estimate, its design and what it rests on, in plain text. |

(didresult-to_frame)=
## `DiDResult.to_frame`

*Method* of `DiDResult`

```python
DiDResult.to_frame(what='group_time', output='auto')
```

One of the result's tables as a frame.

`what` is `"group_time"` (one row per cohort and period),
`"event_study"` (one row per period relative to adoption) or
`"by_cohort"`.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/_did.py` lines 82-95](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/_did.py#L82-L95)

(didresult-to_dict)=
## `DiDResult.to_dict`

*Method* of `DiDResult`

```python
DiDResult.to_dict(*, include_arrays=False)
```

A JSON-safe record of the estimates, tables and diagnostics.

Source: [`python/mboostrs/_did.py` lines 97-99](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/_did.py#L97-L99)

(didresult-describe)=
## `DiDResult.describe`

*Method* of `DiDResult`

```python
DiDResult.describe() -> str
```

The estimate, its design and what it rests on, in plain text.

Source: [`python/mboostrs/_did.py` lines 108-152](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/_did.py#L108-L152)
