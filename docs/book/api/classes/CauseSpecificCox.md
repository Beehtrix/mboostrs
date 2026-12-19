# `CauseSpecificCox`

Defined in `mboostrs.competing`; exported as `mboostrs.results.CauseSpecificCox`.


*Class*

```python
CauseSpecificCox(
    time: str,
    event: str,
    cause: object,
    covariates: tuple[str, ...],
    table: tuple[dict, ...],
    loglik: float,
    n: int,
    n_events: int,
    level: float,
    iterations: int,
    notes: tuple[str, ...] = <factory>
) -> None
```

A Cox model of one cause's hazard, the other causes censored.

`table` has one row per covariate: the log hazard ratio, its standard
error from the observed information of the partial likelihood (Breslow
ties), the hazard ratio with its Wald interval, and the Wald test.

Source: [`python/mboostrs/competing.py` lines 222-269](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/competing.py#L222-L269)

## Members

| Member | Kind | Summary |
|---|---|---|
| `to_frame` | Method | The coefficient table as a frame. |
| `to_dict` | Method | A JSON-safe record. |
| `describe` | Method | The hazard ratios in plain text. |

(causespecificcox-to_frame)=
## `CauseSpecificCox.to_frame`

*Method* of `CauseSpecificCox`

```python
CauseSpecificCox.to_frame(output='auto')
```

The coefficient table as a frame.

Source: [`python/mboostrs/competing.py` lines 243-245](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/competing.py#L243-L245)

(causespecificcox-to_dict)=
## `CauseSpecificCox.to_dict`

*Method* of `CauseSpecificCox`

```python
CauseSpecificCox.to_dict(*, include_arrays=False)
```

A JSON-safe record.

Source: [`python/mboostrs/competing.py` lines 247-249](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/competing.py#L247-L249)

(causespecificcox-describe)=
## `CauseSpecificCox.describe`

*Method* of `CauseSpecificCox`

```python
CauseSpecificCox.describe() -> str
```

The hazard ratios in plain text.

Source: [`python/mboostrs/competing.py` lines 255-269](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/competing.py#L255-L269)
