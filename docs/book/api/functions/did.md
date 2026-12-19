# `did`

Defined in `mboostrs._did`; exported as `mboostrs.causal.did`.


*Function*

```python
did(
    data,
    outcome,
    entity,
    time,
    treatment=None,
    adoption=None,
    control='never',
    level=0.95,
    n_boot=999,
    seed=0
)
```

Average effect of a treatment adopted at different times (staggered DiD).

For panel data -- each entity observed over several periods -- where
entities start a treatment at different periods and stay treated. The
estimate is built from group-time effects ATT(g, t): for the cohort that
adopts at period `g`, the change in the mean outcome from the last
period before `g` to period `t`, minus the same change among
comparison entities. Comparing each cohort only with entities untreated
at both periods avoids the "forbidden comparisons" that make the
two-way fixed-effects coefficient a poor summary when effects change
over time or differ between cohorts.

**Parameters**

- `data` (frame with one row per entity and period.)
- `outcome` (name of the outcome column.)
- `entity` (name of the column identifying the entity (store, patient,): county).
- `time` (name of the period column: numbers, dates or an ordered): categorical.
- `treatment` (name of a 0/1 column that is 1 from the adoption period on.): Give this or `adoption`.
- `adoption` (name of a column holding each entity's first treated period,): constant within the entity. 0, a missing value or a value after the
  last period marks a never-treated entity.
- `control` (``"never"`` compares with entities never treated in the data;): `"not_yet"` also uses entities treated later, until they adopt.
- `level` (interval coverage.)
- `n_boot` (bootstrap draws; each draw resamples entities with replacement): within their adoption cohort (the never-treated are one cohort).
- `seed` (random seed of the bootstrap.)

**Returns**

DiDResult
    Overall ATT with standard error and interval, the group-time table,
    the event-time and per-cohort averages, a joint test of the
    pre-adoption placebo cells, and the two-way fixed-effects coefficient
    for comparison.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`
- `TypeError`

Source: [`python/mboostrs/_did.py` lines 246-520](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/_did.py#L246-L520)
