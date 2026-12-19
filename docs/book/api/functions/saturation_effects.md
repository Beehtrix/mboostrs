# `saturation_effects`

Defined in `mboostrs._saturation`; exported as `mboostrs.causal.saturation_effects`.


*Function*

```python
saturation_effects(
    data,
    outcome,
    treated,
    group,
    share=None,
    covariates=(),
    level=0.95
)
```

Direct and spillover effects in a design that randomizes treated shares.

**Parameters**

- `data` (frame with one row per unit.)
- `outcome` (name of the numeric outcome column.)
- `treated` (name of the unit's 0/1 treatment column.)
- `group` (name of the column naming each unit's group (village, school).)
- `share` (name of the column holding the group's assigned treated share,): constant within a group. `None` uses the share of treated units
  observed in each group, which is only as good as its randomization.
- `covariates` (names of numeric baseline covariates, adjusted for linearly.)
- `level` (coverage of the intervals.)

**Returns**

SaturationEffects

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/_saturation.py` lines 139-288](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/_saturation.py#L139-L288)
