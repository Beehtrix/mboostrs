# Direct and spillover effects in saturation designs

For a design in which groups (villages, schools, markets) are randomized to
a treated share, and units within each group are then randomized to
treatment at that share. When untreated units benefit from, or lose to,
treated neighbours, the difference between treated and untreated units is
neither the direct effect nor the spillover, and `aipw` on the unit
treatment answers neither. The other causal routes assume no interference.

## saturation_effects

`mb.causal.saturation_effects(data, outcome, treated, group, share)` takes
one row per unit, the 0/1 treatment, the group and the group's assigned
share (constant within a group; share 0 marks pure-control groups). It
returns a `SaturationEffects`:

- `to_frame("by_share")`: per share, the mean outcome of treated and
  untreated units, the direct effect (treated minus untreated in groups at
  that share), the spillover on the untreated (untreated at that share
  minus pure control), and the total effect of treating a group at that
  share, each with a standard error clustered by group.
- `to_frame("effects")`: from a line in the share, the direct effect at the
  mean treated share, the spillover on the untreated at full saturation,
  and `rollout`, treating everyone against treating no one. A share beyond
  the largest one in the design is marked `extrapolated`, and an
  `ExtrapolationWarning` is raised.

Intervals use a t reference on the number of groups minus one. Without
pure-control groups only the direct effects are identified. `share=None`
uses each group's observed treated share, which is an assigned share only
if it was randomized.

```python
import numpy as np
import polars as pl
import mboostrs as mb

rng = np.random.default_rng(20261219)
shares = np.repeat([0, 0.25, 0.5, 0.75], 30)
rng.shuffle(shares)
rows = []
for village, share in enumerate(shares):
    village_effect = rng.normal(0, 1.5)
    treated = (rng.random(40) < share).astype(int)
    y = 50 + 4 * treated + 6 * share + village_effect + rng.normal(0, 5, 40)
    rows += [(village, share, int(t), float(v)) for t, v in zip(treated, y)]
df = pl.DataFrame(rows, schema=["village", "share", "treated", "outcome"],
                  orient="row")

sat = mb.causal.saturation_effects(df, "outcome", "treated", "village", "share")
print(sat.describe())
print(sat.to_frame("by_share"))
```

Treated minus untreated is 6.1 here. The direct effect is 4.2 (true 4), the
spillover at full saturation 5.7 (true 6) and the rollout effect 10.3 (true
10); the last two extend the line from share 0.75 to 1. Over 300 draws of
this design the 95% intervals held the true direct, spillover and rollout
effects in 93%, 93.7% and 94.7% of draws.

## Assumptions

Units affect only units in their own group, and through the group's share
alone, not through which particular neighbours are treated. Spillover
across groups, such as neighbouring villages sharing a market, biases every
contrast toward zero. The line in the share is a model: compare its
spillovers with the per-share ones before quoting full saturation.
