# Regression discontinuity

For a treatment, or eligibility for it, that switches on at a cutoff of a
running variable: a scholarship at an exam score of 60, a programme at age
65, a subsidy below an income limit. Units just below and just above the
cutoff are comparable, so the jump in the outcome there identifies an effect
at the cutoff. A regression over the whole range, or `iv_effect` with
eligibility as the instrument, mixes in units far from the cutoff and
depends on how the outcome curves there.

## rd_effect

`mb.causal.rd_effect(data, outcome, running, cutoff, treatment=None,
bandwidth=None, covariates=())` fits a local linear regression on each side
of the cutoff with a triangular kernel. Units at or above the cutoff are on
the treated side.

- Sharp design (`treatment=None`): the cutoff decides treatment, and the
  effect is the jump in the outcome.
- Fuzzy design (`treatment=` a 0/1 column): the cutoff changes the chance
  of treatment. The effect is the outcome jump (`reduced_form`) divided by
  the treatment jump (`first_stage`), for units whose treatment the cutoff
  changes. A first-stage F below 10 is flagged.

The bandwidth is the Imbens-Kalyanaraman choice unless given. The
conventional interval of a local linear fit at that bandwidth is centred on
a biased estimate; `robust` is the estimate and interval of a local
quadratic fit at the same bandwidth, which allows for that bias. Quote the
robust interval.

The `RDResult` carries the checks: `density` is McCrary's test of a jump in
the density of the running variable (a jump suggests units sorted
themselves across the cutoff), `balance` the jump of each covariate given
in `covariates=` (fixed before the running variable, so none should jump),
and `to_frame("sensitivity")` the estimate at half, one and two times the
bandwidth.

```python
import numpy as np
import mboostrs as mb

rng = np.random.default_rng(7)
n = 6000
exam = np.clip(rng.normal(60, 15, n), 5, 100)
eligible = (exam >= 60).astype(int)
enrolled = rng.binomial(1, np.where(eligible == 1, 0.75, 0.15))
age = rng.normal(16, 1, n)
outcome = 40 + 0.30 * (exam - 60) + 6.0 * enrolled + rng.normal(0, 5, n)
df = {"exam_score": exam, "enrolled": enrolled, "outcome": outcome, "age": age}

rd = mb.causal.rd_effect(df, "outcome", "exam_score", 60, treatment="enrolled",
                         covariates=["age"])
print(rd.describe())
print(rd.to_frame("checks"))
```

The enrolment jump is 0.53 and the outcome jump 3.0, so the effect is 5.5
with a robust interval of 4.4 to 8.1, against a true 6. Over 300 draws of
this design the robust interval held 6 in 94.7% of draws for the fuzzy
design and 95.7% for the sharp one, and the density test rejected in 4%.

## What the estimate means

It is the effect at the cutoff, for the units there, and in a fuzzy design
only for those whose treatment the cutoff changes. Reporting it as the
effect for everyone needs an argument that the effect does not change
along the running variable. Sorting across the cutoff (a density jump, or
covariates that jump) breaks the comparison. When the running variable is
coarse, such as whole years of age, few distinct values sit near the
cutoff and the fit rests on them.
