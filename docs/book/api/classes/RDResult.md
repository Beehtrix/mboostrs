# `RDResult`

Defined in `mboostrs._rd`; exported as `mboostrs.causal.RDResult`.


*Class*

```python
RDResult(
    outcome: str,
    running: str,
    cutoff: float,
    treatment: str | None,
    design: str,
    estimate: float,
    standard_error: float,
    lower: float,
    upper: float,
    robust: dict,
    bandwidth: float,
    n_below: int,
    n_above: int,
    reduced_form: dict,
    first_stage: dict | None,
    density: dict,
    balance: tuple[dict, ...],
    sensitivity: tuple[dict, ...],
    level: float,
    n: int,
    notes: tuple[str, ...] = <factory>
) -> None
```

The jump at the cutoff, its intervals, and the design checks.

`estimate` is the local linear jump (sharp) or ratio of jumps (fuzzy)
with its conventional `standard_error` and interval; `robust` is the
bias-aware estimate and interval from a local quadratic fit at the same
bandwidth. `reduced_form` is the outcome jump and `first_stage` the
treatment jump (fuzzy only). `density` is the McCrary test of a jump
in the density of the running variable at the cutoff. `balance` holds
the jump of each covariate. `sensitivity` repeats the estimate at
half, one and two times the bandwidth.

Source: [`python/mboostrs/_rd.py` lines 44-145](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/_rd.py#L44-L145)

## Members

| Member | Kind | Summary |
|---|---|---|
| `to_frame` | Method | ``"sensitivity"`` (estimates by bandwidth) or ``"checks"`` (density |
| `to_dict` | Method | A JSON-safe record of the estimate and the checks. |
| `describe` | Method | The findings in plain text. |

(rdresult-to_frame)=
## `RDResult.to_frame`

*Method* of `RDResult`

```python
RDResult.to_frame(what: str = 'sensitivity', output='auto')
```

`"sensitivity"` (estimates by bandwidth) or `"checks"` (density
and covariate balance).

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/_rd.py` lines 85-95](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/_rd.py#L85-L95)

(rdresult-to_dict)=
## `RDResult.to_dict`

*Method* of `RDResult`

```python
RDResult.to_dict(*, include_arrays=False)
```

A JSON-safe record of the estimate and the checks.

Source: [`python/mboostrs/_rd.py` lines 97-99](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/_rd.py#L97-L99)

(rdresult-describe)=
## `RDResult.describe`

*Method* of `RDResult`

```python
RDResult.describe() -> str
```

The findings in plain text.

Source: [`python/mboostrs/_rd.py` lines 105-145](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/_rd.py#L105-L145)
