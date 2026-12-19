# `sample_selection`

Defined in `mboostrs.sample_selection`; exported as `mboostrs.sample_selection`.


*Function*

```python
sample_selection(
    data,
    outcome,
    selected,
    outcome_covariates,
    selection_covariates,
    level=0.95
)
```

Fit an outcome observed only for selected rows, with Heckman's model.

**Parameters**

- `data` (frame with one row per unit, selected or not.)
- `outcome` (name of the outcome column; its value is ignored, and may be): missing, where `selected` is 0.
- `selected` (name of the 0/1 column that marks the rows whose outcome is): observed.
- `outcome_covariates` (names of the numeric columns of the outcome equation.)
- `selection_covariates` (names of the numeric columns of the selection): equation. It should contain every outcome covariate and at least one
  more (the exclusion restriction); without one a warning is raised.
- `level` (coverage of the intervals.)

**Returns**

SampleSelectionResult

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/sample_selection.py` lines 233-356](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/sample_selection.py#L233-L356)
