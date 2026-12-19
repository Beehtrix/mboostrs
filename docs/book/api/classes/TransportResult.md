# `TransportResult`

Defined in `mboostrs._transport`; exported as `mboostrs.causal.TransportResult`.


*Class*

```python
TransportResult(
    estimate: float,
    standard_error: float | None,
    interval: tuple[float, float] | None,
    level: float,
    extrapolation: str,
    n_target: int,
    share_outside_range: float,
    share_outside_overlap: float | None,
    outside_by_modifier: dict,
    scenarios: dict,
    inside: dict,
    source_average: float,
    rows: tuple[dict, ...] = (),
    assumptions: tuple[str, ...] = ('transportability: at the same values of the modifiers, the effect is the same in the source and the target population, so the modifiers capture every difference in the effect between them', "the source estimate's own assumptions (consistency, conditional exchangeability, positivity, no interference) hold in the source", "where the target lies outside the source's range, the effect follows the stated extrapolation; the data say nothing about it there"),
    notes: tuple[str, ...] = <factory>
) -> None
```

The average of a fitted effect over a target population.

`estimate` is the target average under `extrapolation`.
`scenarios` gives it under both extrapolations, `"continued"` (the
fitted curve's slope continues past the source's range) and
`"clipped"` (the effect stays at its value at the edge), each with the
contribution of the rows outside the source's range. `inside` is the
average over the target rows inside the range. `share_outside_range`
is the share of target rows with a modifier outside the source's range;
it is a statement about covariate support, which `share_outside_overlap`
(the treatment propensity) is not.

Source: [`python/mboostrs/_transport.py` lines 44-130](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/_transport.py#L44-L130)

## Members

| Member | Kind | Summary |
|---|---|---|
| `to_frame` | Method | One row per target row: the effect under each extrapolation and |
| `to_dict` | Method | A JSON-safe record; the per-row table only on request. |
| `describe` | Method | The target average, how much of it is extrapolation, and the |

(transportresult-to_frame)=
## `TransportResult.to_frame`

*Method* of `TransportResult`

```python
TransportResult.to_frame(output='auto')
```

One row per target row: the effect under each extrapolation and
the support flags.

Source: [`python/mboostrs/_transport.py` lines 75-78](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/_transport.py#L75-L78)

(transportresult-to_dict)=
## `TransportResult.to_dict`

*Method* of `TransportResult`

```python
TransportResult.to_dict(*, include_arrays=False)
```

A JSON-safe record; the per-row table only on request.

Source: [`python/mboostrs/_transport.py` lines 80-82](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/_transport.py#L80-L82)

(transportresult-describe)=
## `TransportResult.describe`

*Method* of `TransportResult`

```python
TransportResult.describe() -> str
```

The target average, how much of it is extrapolation, and the
assumptions it rests on.

Source: [`python/mboostrs/_transport.py` lines 91-124](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/_transport.py#L91-L124)
