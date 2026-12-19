# Outcomes observed only for a selected subsample

For an outcome recorded only when a selection indicator is 1: wages only for
people in work, scores only for admitted applicants, revenue only for firms
that survived. When the chance of being selected is related to the outcome's
error, a regression on the selected rows is biased for the population, and
so is their mean. Imputation does not help: the missing outcomes are missing
because of what they would have been.

## sample_selection

`mb.sample_selection(data, outcome, selected, outcome_covariates,
selection_covariates)` fits Heckman's model by maximum likelihood. Selection
is a probit on the selection covariates; the outcome is linear in the outcome
covariates; the two errors are jointly normal with correlation `rho`. It
returns a `SampleSelectionResult`:

- `to_frame()`: the coefficients of both equations with intervals, and for
  the outcome equation the `naive` coefficient of a regression on the
  selected rows.
- `population_mean`: the mean of the fitted outcome over every row, selected
  or not, with an interval; `selected_mean` is the mean of the observed
  outcomes.
- `rho`, `sigma`, and `independence_test`, the likelihood-ratio test of
  `rho = 0`. A small `rho` means the selected rows are a fair sample of the
  outcome given the covariates.

Covariates are numeric; code categories as 0/1 columns first.

```python
import numpy as np
import mboostrs as mb

rng = np.random.default_rng(20261219)
n = 8000
educ = np.clip(rng.normal(13, 2.5, n), 8, 20)
exper = np.clip(rng.normal(15, 8, n), 0, 40)
childcare = rng.gamma(2.0, 1.0, n)
u = rng.normal(0, 1, n)
e = 8 * (0.7 * u + np.sqrt(0.51) * rng.normal(0, 1, n))
wage = 10 + 2.0 * educ + 0.3 * exper + e
employed = (-0.2 + 0.22 * (educ - 13) + 0.02 * (exper - 15)
            - 0.55 * (childcare - 2) + u > 0)
data = {"wage": np.where(employed, wage, np.nan), "employed": employed.astype(int),
        "educ": educ, "exper": exper, "childcare": childcare}

fit = mb.sample_selection(data, "wage", "employed", ["educ", "exper"],
                          ["educ", "exper", "childcare"])
print(fit.describe())
```

The return to education is 1.93 (true 2.0), where a regression on the
employed gives 1.42, and the population mean wage is 40.8 (40.5 in this
sample), where the employed average 46.1. Over 200 draws of this design with
4,000 rows, the 95% intervals held the true education coefficient in 96% of
draws, `rho` in 94.5% and the population mean in 93%.

## What identifies the model

At least one selection covariate must be left out of the outcome equation:
a column that moves selection but has no direct effect on the outcome
(here, child-care costs). This exclusion restriction cannot be tested from
the data; argue it from how the data arose. Without one, the model is
identified only by the normal shape of the errors, the estimates are
fragile, and `sample_selection` warns. Every outcome covariate normally
belongs in the selection equation too.

The fit also relies on the joint normality of the two errors. With a heavy
tail or a skewed outcome, transform the outcome first (log wages), and
report the selection-corrected figures beside the naive ones so a reader
sees how much the correction moves them.
