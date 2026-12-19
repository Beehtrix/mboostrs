# `shrink_effects`

Defined in `mboostrs.shrinkage`; exported as `mboostrs.shrink_effects`.


*Function*

```python
shrink_effects(
    data,
    estimate='estimate',
    standard_error='standard_error',
    label=None,
    null=0.0,
    level=0.95
)
```

Shrink many effect estimates and count the real ones.

**Parameters**

- `data` (frame with one row per unit (a channel, a site, a subgroup).)
- `estimate, standard_error` (names of the estimate and standard-error): columns. The defaults match the per-unit tables of mboostrs results,
  such as `subgroup_effects(...).to_frame()`.
- `label` (name of the column that identifies a unit; ``None`` numbers the): rows.
- `null` (the value an effect takes when there is none.)
- `level` (coverage of the posterior intervals and of the count's interval;): one minus it is the q-value cutoff that `describe` reports.

**Returns**

ShrunkEffects

The estimates are taken to be independent and normal around their true
effects, with the standard errors known. Estimates from overlapping
samples, or standard errors from very small samples, break that.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/shrinkage.py` lines 201-272](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/shrinkage.py#L201-L272)
