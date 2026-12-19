# Bounds when a trial loses outcomes at different rates

For a randomized trial in which outcomes are missing for some units, more in
one arm than the other. The responders in the two arms are then no longer
comparable, and the difference in their mean outcome is not the effect.
`mb.causal.aipw(..., outcome_missing="ipw")` corrects it only if the outcomes are
missing at random given the covariates, which the data cannot check. Bounds
say what randomization still establishes under weaker assumptions; report
them beside any adjusted estimate.

## attrition_bounds

`mb.causal.attrition_bounds(data, outcome, treatment, observed=None,
support=None)` takes one row per randomized unit. A missing outcome marks a
unit that was not observed, unless `observed` names a 0/1 column. It returns
an `AttritionBounds`:

- `response`: each arm's size, responders and response rate.
- `naive`: the difference between responders, with its interval.
- `lee`: Lee bounds on the effect among units who would respond in either
  arm. They assume monotonicity: treatment moves every unit's chance of
  responding in the same direction. The arm with the higher response rate
  is trimmed by the excess share, from the top for the lower bound and from
  the bottom for the upper bound.
- `manski`: Manski bounds on the average effect over every unit, assuming
  only that outcomes lie in `support`. They are wide by design. The default
  support is the observed range; give the real one when it is known.
- `tipping`: for each arm, how far its missing outcomes would have to
  average from its responders for the effect to be zero.
  `bounds.shift(treated=, control=)` gives the effect for any such shift.

Each bound has an interval from a bootstrap within arms that covers the
whole bounded range with probability at least `level`.

```python
import numpy as np
import mboostrs as mb

rng = np.random.default_rng(1)
n = 4000
treated = rng.integers(0, 2, n)
y0 = rng.normal(50, 10, n)
score = y0 + 3 * treated
u = rng.random(n)
p0 = 1 / (1 + np.exp(-(0.75 + 0.08 * (y0 - 50))))
p1 = np.maximum(p0, 1 / (1 + np.exp(-(1.75 + 0.02 * (y0 - 50)))))
responded = np.where(treated == 1, u < p1, u < p0)
trial = {"score": np.where(responded, score, np.nan), "treated": treated}

bounds = mb.causal.attrition_bounds(trial, "score", "treated")
print(bounds.describe())
```

Here 84.8% of treated units and 64.1% of controls respond, and controls with
low scores drop out. The responders differ by 1.1 against a true effect of
3. The Lee bounds run from -3.1 to 5.1: the trial alone does not sign the
effect. Over 200 draws of this design the Lee interval held the true 3 in
every draw.

## Assumptions

Lee bounds need monotonicity, which fails when treatment makes some units
more likely to respond and others less (a reminder call that annoys some
participants). They bound the effect for always-responders, not for
everyone. Manski bounds need nothing but the support, and so are often too
wide to act on; a known, narrow support helps most.
