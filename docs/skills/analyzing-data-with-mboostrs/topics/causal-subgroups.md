# Effects by subgroup

For "which regions (sites, segments) does the treatment work in, and what
should we expect where we roll it out". Three things are needed together:
an effect per subgroup, an adjustment for the number of subgroups scanned,
and shrinkage that matches what the effects look like. When most subgroups
have no effect and a few have a large one, ridge-type shrinkage (`brandom`
random effects, or a normal prior) pulls the real effect down with the
noise and leaves noise subgroups with much of their noise; the amount
depends on `df` and `mstop`, not on the data. Do not report subgroup
effects from a `brandom(treated x subgroup)` term.

## subgroup_effects

`mb.causal.subgroup_effects(data, outcome, treatment, by, covariates=(),
prior="sparse")` returns a `SubgroupEffects`:

- `to_frame()`: per subgroup the raw effect (a regression of the outcome on
  the 0/1 treatment within the subgroup, adjusted for `covariates`) with an
  HC2 standard error and p-value, `p_holm` (Holm) and `q_value`
  (Benjamini-Hochberg) over the subgroups, and `shrunk` with a posterior
  interval under the prior. With the sparse prior, `departs` is the
  posterior probability that the subgroup's effect differs from the common
  one. `shrunk_normal` is the normal-prior estimate, for comparison.
- `heterogeneity`: Cochran's Q test that every subgroup has the same effect.
- `prior_fit`: the common effect, the spread of departures and, for the
  sparse prior, the share of subgroups that depart, all fitted to the
  estimates by maximum likelihood.
- `selected`: the subgroup with the largest raw estimate and its posterior
  mean, the effect to expect there. Selecting the largest estimate selects
  noise with it, so the expected effect is below the raw one.

`prior="sparse"` is a spike at a common effect plus a normal slab;
`prior="normal"` is the random-effects model. The intervals are Bayesian
under the fitted prior. With one departing subgroup among many, the prior
is estimated from little: in 60 simulated trials like the one below, the
departing region's interval held its true effect in 39. Read the raw
estimate and its Holm-adjusted test next to it.

```python
import numpy as np
import mboostrs as mb

rng = np.random.default_rng(11)
region, treated, outcome = [], [], []
for r in range(30):
    n = int(rng.integers(80, 300))
    t = rng.integers(0, 2, n)
    region += [r] * n
    treated += t.tolist()
    outcome += (50 + (6.0 if r == 17 else 0.0) * t + rng.normal(0, 10, n)).tolist()
data = {"region": region, "treated": treated, "outcome": outcome}

sub = mb.causal.subgroup_effects(data, "outcome", "treated", "region")
print(sub.describe())
print(sub.to_frame().sort("estimate", descending=True).head(3))
```
