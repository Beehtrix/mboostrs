# Many effect estimates with standard errors

For summary statistics rather than rows: one effect estimate and its
standard error per unit, such as a channel test, a site, a subgroup or a
published study. The questions are which units have a real effect, how many
there are, and what to expect from the units that look best. Taking the top
estimates at face value overstates their effect, because ranking selects
noise along with signal (the winner's curse). Do not fit `brandom` to these
numbers: it needs the rows.

## shrink_effects

`mb.shrink_effects(data, estimate="estimate", standard_error="standard_error",
label=None, null=0.0)` fits a two-groups prior by maximum likelihood: each
true effect is exactly `null` or comes from a normal distribution whose mean
and spread are estimated. It returns a `ShrunkEffects`:

- `to_frame()`: per unit, the p-value against `null`, the
  Benjamini-Hochberg `q_value`, `p_real` (the posterior probability of a
  real effect), and `shrunk`, the posterior mean, with an interval.
- `count`: the number of real effects, as the estimate and a
  profile-likelihood interval. The count is weakly identified: many small
  effects and a few large ones fit noisy estimates about equally well, so
  quote the interval with it.
- `fx.expected_gain(k)`: for the top `k` units by estimate, the sum of their
  raw estimates, their expected total (the sum of posterior means, which is
  already corrected for the selection) with its posterior standard
  deviation, and the expected number of real effects among them.
  `rank_by="shrunk"` ranks by the posterior mean instead.

The column names match the per-unit tables of mboostrs results, so a
`mb.causal.subgroup_effects(...).to_frame()` can be passed with
`label="group"`.

```python
import numpy as np
import mboostrs as mb

rng = np.random.default_rng(7)
m = 150
true = np.zeros(m)
true[[7, 23, 41, 58, 77, 96, 118, 139]] = 2.5
se = rng.uniform(0.7, 1.4, m)
tests = {"channel": [f"ch{i:03d}" for i in range(m)],
         "effect_estimate": true + rng.normal(0, 1, m) * se,
         "standard_error": se}

fx = mb.shrink_effects(tests, "effect_estimate", label="channel")
print(fx.describe())
print(fx.expected_gain(10))
```

The ten largest estimates sum to 22.1 and hold four of the eight real
effects, worth 10.0. `fx.expected_gain(10)` puts their expected total at 7.8
with a posterior standard deviation of 2.3, and the count's interval runs
from 0 to 52. In 200 draws of this design the expected total of the top ten
averaged 13.8 against a true 14.2, while the raw sum averaged 28.1; the
count's interval held the true 8 in 97% of the draws.

## Assumptions

The estimates are independent and normal around their true effects, with
the standard errors known. Estimates from overlapping samples (a control
group shared by every channel) are correlated, and standard errors from a
few dozen rows are themselves noisy; both make the posterior too confident.
The prior is fitted to these units, so it describes them and not other
units measured another way.
