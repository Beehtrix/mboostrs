# `SampleSelectionResult`

Defined in `mboostrs.sample_selection`; exported as `mboostrs.results.SampleSelectionResult`.


*Class*

```python
SampleSelectionResult(
    outcome: str,
    selected: str,
    outcome_terms: tuple[str, ...],
    selection_terms: tuple[str, ...],
    exclusion: tuple[str, ...],
    coefficients: tuple[dict, ...],
    rho: dict,
    sigma: dict,
    population_mean: dict,
    selected_mean: float,
    independence_test: dict,
    n: int,
    n_selected: int,
    level: float,
    loglik: float,
    notes: tuple[str, ...] = <factory>
) -> None
```

Outcome and selection equations fitted jointly.

`coefficients` has one row per term of each equation, with the
estimate, its standard error and interval, and for the outcome equation
the `naive` coefficient of a least-squares fit on the selected rows.
`rho` and `sigma` are the error correlation and the outcome error's
standard deviation, each with an interval. `population_mean` is the
mean of `x'beta` over every row, selected or not: the expected outcome
in the population the rows represent. `selected_mean` is the mean
outcome of the selected rows, for comparison. `independence_test` is
the likelihood-ratio test of `rho = 0`. `exclusion` names the
selection columns that the outcome equation leaves out.

Source: [`python/mboostrs/sample_selection.py` lines 45-125](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/sample_selection.py#L45-L125)

## Members

| Member | Kind | Summary |
|---|---|---|
| `to_frame` | Method | The coefficients of both equations as a frame. |
| `to_dict` | Method | A JSON-safe record of the fit. |
| `coefficient` | Method | The row of one term in one equation (``"outcome"`` or ``"selection"``). |
| `describe` | Method | The findings in plain text. |

(sampleselectionresult-to_frame)=
## `SampleSelectionResult.to_frame`

*Method* of `SampleSelectionResult`

```python
SampleSelectionResult.to_frame(output='auto')
```

The coefficients of both equations as a frame.

Source: [`python/mboostrs/sample_selection.py` lines 78-81](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/sample_selection.py#L78-L81)

(sampleselectionresult-to_dict)=
## `SampleSelectionResult.to_dict`

*Method* of `SampleSelectionResult`

```python
SampleSelectionResult.to_dict(*, include_arrays=False)
```

A JSON-safe record of the fit.

Source: [`python/mboostrs/sample_selection.py` lines 83-85](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/sample_selection.py#L83-L85)

(sampleselectionresult-coefficient)=
## `SampleSelectionResult.coefficient`

*Method* of `SampleSelectionResult`

```python
SampleSelectionResult.coefficient(term: str, equation: str = 'outcome') -> dict
```

The row of one term in one equation (`"outcome"` or `"selection"`).

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `KeyError`

Source: [`python/mboostrs/sample_selection.py` lines 87-92](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/sample_selection.py#L87-L92)

(sampleselectionresult-describe)=
## `SampleSelectionResult.describe`

*Method* of `SampleSelectionResult`

```python
SampleSelectionResult.describe() -> str
```

The findings in plain text.

Source: [`python/mboostrs/sample_selection.py` lines 98-125](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/sample_selection.py#L98-L125)
