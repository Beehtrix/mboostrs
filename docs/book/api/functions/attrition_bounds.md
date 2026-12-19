# `attrition_bounds`

Defined in `mboostrs._attrition`; exported as `mboostrs.causal.attrition_bounds`.


*Function*

```python
attrition_bounds(
    data,
    outcome,
    treatment,
    observed=None,
    support=None,
    level=0.95,
    n_boot=999,
    seed=0
)
```

Bound a randomized effect when outcomes are missing at different rates.

**Parameters**

- `data` (frame with one row per randomized unit, responders or not.)
- `outcome` (name of the outcome column; a missing value marks a unit whose): outcome was not observed, unless `observed` is given.
- `treatment` (name of the randomized 0/1 treatment column.)
- `observed` (name of a 0/1 column marking the units whose outcome was): observed; by default, the rows where `outcome` is not missing.
- `support` (``(low, high)``, the smallest and largest values the outcome): can take, for the Manski bounds. By default the smallest and largest
  observed outcome, which can be narrower than the truth; give the
  real range when it is known (0 and 100 for a percentage score).
- `level` (coverage of the intervals.)
- `n_boot` (bootstrap replicates, resampled within each arm.)
- `seed` (seed of the bootstrap.)

**Returns**

AttritionBounds

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/_attrition.py` lines 173-274](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/_attrition.py#L173-L274)
