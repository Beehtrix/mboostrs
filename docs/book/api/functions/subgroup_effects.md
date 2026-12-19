# `subgroup_effects`

Defined in `mboostrs._subgroups`; exported as `mboostrs.causal.subgroup_effects`.


*Function*

```python
subgroup_effects(
    data,
    outcome,
    treatment,
    by,
    covariates=(),
    prior='sparse',
    level=0.95,
    min_per_arm=5
)
```

Treatment effect in each subgroup, with multiplicity and shrinkage.

**Parameters**

- `data` (frame with the outcome, a 0/1 treatment and the subgroup column.)
- `outcome` (name of the numeric outcome column.)
- `treatment` (name of the 0/1 treatment column.)
- `by` (name of the subgroup column (a region, a site, a segment).)
- `covariates` (names of numeric covariates adjusted for linearly within each): subgroup. With randomized treatment none are needed.
- `prior` (``"sparse"`` (default): most subgroups share one effect and a few): depart from it; `"normal"`: the effects spread normally around a
  common one. Both are fitted to the estimates by maximum likelihood.
- `level` (coverage of the posterior intervals, and one minus the): significance level of the adjusted tests.
- `min_per_arm` (rows each arm needs within a subgroup; a subgroup with fewer): is left out and named in the notes.

**Returns**

SubgroupEffects

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/_subgroups.py` lines 195-305](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/_subgroups.py#L195-L305)
