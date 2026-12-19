# Survey samples: weights, strata and clusters

A column of sampling weights (each row's share of the population, often
named like `sample_weight` or `wt`), a stratum column and a cluster or PSU
column mark a designed sample. The unweighted mean then estimates the
sample's mean, and it differs from the population's whenever the inclusion
probability moves with the outcome: in a sample that took equal numbers from
strata of very different size, the unweighted mean income was 64.6 against a
population mean of 51.3. Weights fix the point estimate but not its standard
error. Rows in one cluster are alike, so a standard error that treats rows
as independent is too small; on that sample it was 0.52 against a design
standard error of 1.26.

## survey_mean

`mb.survey_mean(data, outcome, weights=, strata=None, psu=None, by=None)`
returns the weighted (Hajek) mean with a design standard error by Taylor
linearization: PSUs sampled with replacement within strata, as R's `svymean`
computes it. A 0/1 outcome gives a proportion. `by` gives one estimate per
domain, with the variance taken over the whole design. Each row of
`to_frame()` also has `iid_se`, the standard error if rows had been sampled
one by one, and `design_effect`, the ratio of the two variances. A stratum
with one PSU is refused unless `lonely_psu="adjust"` or `"remove"`.

## survey_regression

`mb.survey_regression(data, outcome, covariates, weights=, strata=, psu=)`
fits weighted least squares and gives sandwich standard errors from the PSU
totals of the scores, as `svyglm` with the Gaussian family does. The
coefficients describe the population's linear projection. Code categorical
covariates as indicators first.

## Weights in the modeling verbs

`autofit`, `staged`, `gamboost` and `glmboost` take `weights=`, which makes
the fitted function a population fit. Their intervals are model-based and
ignore strata and clusters: report design-based uncertainty for a mean, a
proportion or a linear summary from `survey_mean` or `survey_regression`.

```python
import numpy as np
import mboostrs as mb

rng = np.random.default_rng(7)
rows = {"stratum": [], "psu": [], "weight": [], "income": []}
for s, mu, w in zip("ABCD", [40, 55, 70, 90], [2.0, 1.2, 0.6, 0.2]):
    for c in range(20):
        effect = rng.normal(0, 8)
        for _ in range(25):
            rows["stratum"].append(s)
            rows["psu"].append(c)
            rows["weight"].append(w)
            rows["income"].append(mu + effect + rng.normal(0, 12))

est = mb.survey_mean(rows, "income", weights="weight", strata="stratum", psu="psu")
print(est.describe())
```
