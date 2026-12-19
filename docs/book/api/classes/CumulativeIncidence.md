# `CumulativeIncidence`

Defined in `mboostrs.competing`; exported as `mboostrs.results.CumulativeIncidence`.


*Class*

```python
CumulativeIncidence(
    time: str,
    event: str,
    by: str | None,
    causes: tuple,
    times: tuple[float, ...],
    table: tuple[dict, ...],
    differences: tuple[dict, ...],
    level: float,
    n: int,
    n_boot: int,
    notes: tuple[str, ...] = <factory>
) -> None
```

Cumulative incidence of each cause, by group, at stated times.

`table` has one row per group, cause and time: the Aalen-Johansen
cumulative incidence with a bootstrap percentile interval, and
`one_minus_km`, one minus the Kaplan-Meier curve that treats the other
causes as censoring, which overstates the incidence when the other causes
are common. `differences` gives, for two groups, the difference in
incidence of each cause at each time with its interval.

Source: [`python/mboostrs/competing.py` lines 40-99](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/competing.py#L40-L99)

## Members

| Member | Kind | Summary |
|---|---|---|
| `to_frame` | Method | The incidence table as a frame. |
| `to_dict` | Method | A JSON-safe record of the tables. |
| `describe` | Method | The incidence at the last time, per group and cause. |

(cumulativeincidence-to_frame)=
## `CumulativeIncidence.to_frame`

*Method* of `CumulativeIncidence`

```python
CumulativeIncidence.to_frame(output='auto')
```

The incidence table as a frame.

Source: [`python/mboostrs/competing.py` lines 64-66](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/competing.py#L64-L66)

(cumulativeincidence-to_dict)=
## `CumulativeIncidence.to_dict`

*Method* of `CumulativeIncidence`

```python
CumulativeIncidence.to_dict(*, include_arrays=False)
```

A JSON-safe record of the tables.

Source: [`python/mboostrs/competing.py` lines 68-70](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/competing.py#L68-L70)

(cumulativeincidence-describe)=
## `CumulativeIncidence.describe`

*Method* of `CumulativeIncidence`

```python
CumulativeIncidence.describe() -> str
```

The incidence at the last time, per group and cause.

Source: [`python/mboostrs/competing.py` lines 76-99](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/competing.py#L76-L99)
