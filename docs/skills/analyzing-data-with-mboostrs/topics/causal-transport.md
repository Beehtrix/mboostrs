# Applying an effect to another population

An effect estimated in one population (a trial, a pilot region) is often
wanted for another whose covariates differ. When the effect varies with the
covariates, the target's average effect is the source's conditional effect
`tau(x)` averaged over the target's rows, and part of the target may lie
where the source has few rows or none.

## transport on a fitted effect_model

`fit.transport(target)` takes an `effect_model` result and the target's rows
(the modifier columns; with the spec's covariates as well, it also flags rows
outside the propensity overlap bounds). It returns:

- `estimate`, `interval`: the mean of `tau(x)` over the target rows,
  weighted by `weights=` when given. The interval is conditional on the
  fitted nuisances and follows the fit's `interval_method`; a boosted effect
  (`terms="stumps"` or `"joint"`) has none.
- `share_outside_range` and `outside_by_modifier`: the share of target rows
  with a modifier outside the range the effect was fitted on.
- `scenarios`: the average under `"continued"` (the fitted slope continues
  past the range) and `"clipped"` (the effect stays at its value at the
  edge), each with `outside_contribution`, the part of the average that
  comes from the rows outside. The data do not choose between the two; a
  large gap means the target average rests on an assumption.
- `inside`: the average over the target rows inside the range.
- `share_outside_overlap`: rows whose estimated propensity is outside the
  overlap bounds. This is about treatment assignment in the source, not
  about covariate support: a row can be inside the overlap bounds and far
  outside the source's range.
- `to_frame()`: one row per target row with both effects and both flags.

`extrapolation=` picks which scenario `estimate` reports: `"clip"`, the
default for a smooth effect, as in `predict`, or `"allow"`.

The result assumes transportability: at the same modifier values the effect
is the same in both populations, so the modifiers capture every difference
in the effect between them. `res.describe()` states it. Choose the modifiers
with that in mind: a covariate whose distribution differs between source and
target and that changes the effect has to be among them.

```python
import numpy as np
import mboostrs as mb

rng = np.random.default_rng(3)
n = 2000
x = rng.normal(0, 1, n)
t = rng.integers(0, 2, n)
y = 10 + 3 * x + (2 + 4 * x) * t + rng.normal(0, 2, n)
source = {"x": x, "treated": t, "outcome": y}
target = {"x": np.concatenate([rng.normal(1.0, 1, 900), rng.uniform(3, 4, 100)])}

spec = mb.causal.CausalSpec(
    treatment="treated", outcome="outcome", covariates=("x",),
    time_zero="randomization", follow_up="end of trial",
    adjustment_rationale="randomized; x is the baseline covariate")
fit = mb.causal.effect_model(source, spec, terms="smooth", extrapolation="allow")
res = fit.transport(target)
print(res.describe())
print(res.scenarios)
```
