# Panels and staggered adoption

For panel data: each entity (a store, a county, a patient) is observed in
several periods, and a treatment starts in some entities at some period and
stays on. Here `aipw` does not apply, because its rows are independent units
with one treatment status each.

## The estimate with did

`mb.causal.did(data, outcome, entity, time, treatment="treated")` estimates the
average effect on the treated under staggered adoption. Pass either
`treatment`, a 0/1 column that is 1 from the adoption period on, or
`adoption`, a column holding each entity's first treated period (0, a missing
value or a value after the last period for a never-treated entity).

The building block is the group-time effect ATT(g, t) of Callaway and
Sant'Anna (2021): for the cohort that adopts at period `g`, the change in its
mean outcome from period `g - 1` to period `t`, minus the same change among
comparison entities. `control="never"` (the default) compares with entities
that are never treated; `control="not_yet"` also uses entities that adopt
later, until they do. The cells are then averaged:

- `estimate`, `standard_error`, `interval`: the overall ATT, each cohort
  weighted by its number of entities, so it is the average over treated
  entity-periods.
- `to_frame("event_study")`: the effect by periods since adoption. Negative
  event times are placebo cells, which should be near zero.
- `to_frame("by_cohort")`: one average per adoption cohort.
- `to_frame("group_time")`: every cell with its comparison counts.
- `pretrend`: a test that the placebo cells are zero, by their largest |t|
  (one cell far off) and by their mean (a steady drift). A small `p_value` is
  evidence against parallel trends; a large one does not prove them.
- `twfe`: the coefficient of the treatment indicator in a regression with
  entity and period effects, for comparison only. Under staggered adoption
  it uses already-treated entities as controls, and with effects that grow
  over time it can be far from the ATT.

Standard errors come from a bootstrap that resamples entities within their
cohort (`n_boot`, `seed`), so the outcomes of one entity may be correlated
across periods. The estimate assumes parallel trends, no anticipation, a
treatment that stays on, and no interference between entities;
`result.describe()` states them. Covariates are not adjusted for: the trends
are compared unconditionally.

## What insights does with a panel

`mb.insights` reads the design first. When an entity column and a time column
index the rows, the entity column is left out of the fit, because a smooth
over an id fits the order the ids were assigned in. When a 0/1 column turns
on within entities over time, `insights` raises a `PanelDesignWarning` and
puts a finding with basis `"design"` first: it carries the `did` estimate and
the call that reproduces it. The fitted term for that column stays in the list
as a predictor; its coefficient is not the treatment's effect.

```python
import numpy as np
import mboostrs as mb

rng = np.random.default_rng(0)
rows = {"store": [], "month": [], "treated": [], "sales": []}
cohort = np.repeat([5, 9, 0], 15)
level = rng.normal(50, 5, 45)
for i in range(45):
    for t in range(1, 13):
        on = cohort[i] > 0 and t >= cohort[i]
        effect = 1.0 + 0.5 * (t - cohort[i]) if on else 0.0
        rows["store"].append(i)
        rows["month"].append(t)
        rows["treated"].append(int(on))
        rows["sales"].append(level[i] + 0.3 * t + effect + rng.normal(0, 1))

res = mb.causal.did(rows, "sales", "store", "month", treatment="treated",
                    n_boot=199, seed=0)
print(res.describe())
print(res.to_frame("by_cohort"))
print("two-way fixed effects:", round(res.twfe["estimate"], 2))
```
