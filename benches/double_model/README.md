# Double model: which residuals the spread search is fitted to

A double model fits the mean with a staged one-parameter search, then fits
the spread with a second staged search on squared residuals r_i^2 with
`GammaReg` and its log link: for a Gaussian response the mean of r_i^2 is
the variance sigma_i^2. Residuals from the mean model's own training fit are
too small, because the fit has partly absorbed each row's noise. This study
measures how much that matters, and whether the out-of-fold residuals that
`StagedBoostModel.oof_predictions()` already provides are good enough.

## Design

`residual_targets.py`. Simulated Gaussian data with four uniform predictors
on [-2, 2], 1500 training rows and 3000 test rows, three seeds per design:

- **smooth**: mean sin(x1) + 0.25 x2^2, log sd 0.5 x3 - 0.3.
- **wiggly**: mean sin(3 x1) + x1 x2 + 0.8 [x4 > 0], log sd 0.4 x1 +
  0.4 sin(2 x3) - 0.3. The mean needs a pair and a step, so the fit is more
  flexible and its leverage higher.

The mean model is `autofit(family="gaussian")` with five folds. Three
residual sources are compared:

- **insample**: y minus the mean model's prediction on its training rows.
- **oof**: y minus `oof_predictions()`. Each row is predicted by the fold fit
  that did not see it, but every row also helped choose the stopping
  iterations and stage gates.
- **nested**: y minus a fresh `autofit` fitted on the other four of five
  outer folds, which chooses its own stopping and gates without the row.
  This costs five more mean searches.

For each source, `autofit(family="gammareg")` is fitted to r_i^2 (floored at
1e-6 times its mean, which lifted 0 to 3 of the 1500 rows of each in-sample and out-of-fold target, about the 1.2 expected for chi-square(1) draws) and predicts the variance of
the test rows. The score is the Gaussian negative log-likelihood per test
row, with the full mean model's test predictions as the mean. Lower is
better. `oracle` uses the true sigma_i with the same estimated mean;
`constant` uses one variance, the mean of the out-of-fold r_i^2.

## Results

Means over three seeds. `r2/var` is the mean of r_i^2 over the mean of the
true sigma_i^2.

| design | source | r2/var | test NLL | oracle NLL | constant NLL |
|---|---|---|---|---|---|
| smooth | insample | 0.975 | 1.1480 | 1.1458 | 1.4262 |
| smooth | oof | 1.012 | 1.1478 | 1.1458 | 1.4262 |
| smooth | nested | 1.030 | 1.1474 | 1.1458 | 1.4262 |
| wiggly | insample | 0.822 | 1.2124 | 1.2107 | 1.4166 |
| wiggly | oof | 1.042 | 1.1952 | 1.2107 | 1.4166 |
| wiggly | nested | 1.104 | 1.1996 | 1.2107 | 1.4166 |

Test NLL minus nested, per seed:

| design | insample | oof |
|---|---|---|
| smooth | −0.0004, +0.0021, +0.0002 | 0.0000, +0.0014, −0.0002 |
| wiggly | +0.0106, +0.0261, +0.0017 | −0.0001, −0.0015, −0.0116 |

## What the results show

- In-sample residuals are too small where the mean fit is flexible: on the
  wiggly design their mean square is 18% below the true variance, and the
  spread fitted to them is worse on test rows than the nested one on all
  three seeds (by 0.013 per row on average). On the smooth design the
  shrinkage is 2.5% and costs nothing measurable.
- Out-of-fold residuals from `oof_predictions()` are not shrunk by the rows'
  part in choosing the stopping iterations and gates. Their mean square is
  1.01 to 1.04 times the true variance, and their test NLL is equal to the
  nested one on the smooth design and better on the wiggly design on all
  three seeds (by 0.004 per row on average).
- Nested residuals are larger still. The test residual includes the error of
  the final mean model, and a spread fitted to out-of-fold residuals beats
  one fitted to the true sigma_i (the oracle column) for that reason. The
  nested fits use a fifth fewer rows than the final model, so their errors
  overstate it.
- The spread search kept only its main-effect stage in every run, as the
  true log sd is additive in both designs.

So the double model can take its spread target from `oof_predictions()`;
nested folds cost five more mean searches and did not help.

## Limits

Gaussian responses only, two designs, 1500 training rows and three seeds.
The spread searches kept only main effects, so a spread with interactions
was not tested. Unit deviances for Gamma and negative binomial responses
were not tested.

## Files

- `residual_targets.py`, `results_residual_targets.jsonl` (one line per
  design, seed and source), `residual_targets.log`.

# Kumo's quantiles as a spread target: in context or cross-fitted

On the Kumo route a double model can take each training row's spread from
Kumo's predicted quantiles, for a Gaussian sigma_i ~ (q90 - q10)/2.56. Kumo
predicts a row from context rows. When all training rows are the context, a
training row's own outcome is among them, and if Kumo leans on near-exact
matches the band at that row could come out narrower than the true spread.

## Design

`kumo_context.py`, Kumo with 4 estimators, quantile levels 0.05 to 0.95.
For each data set and split the training rows' quantiles are predicted
twice: **in context**, with all training rows as context, and
**cross-fitted**, in five folds with each row's fold left out of the
context. Test rows are predicted with all training rows as context, to
check the calibration of the 10-90% band (target 0.80).

Data: the two simulated designs above (1500 training rows, 3000 test rows,
known sigma_i), Munich rent (2311 training rows), Dutch boys BMI (4000 of
its rows sampled, 3000 for training) and the motorcycle data (99 training
rows); three splits each, 75/25 for the real data. For the positive
responses (rent, BMI) the band is also measured on log y.

## Results

`width ratio` is the mean in-context band width over the mean cross-fitted
band width on the training rows. `own coverage` is the share of training
rows whose own outcome lies in their band.

| data | width ratio per split | ratio by quintile of cross-fitted width | own coverage, in context / cross-fitted | test coverage |
|---|---|---|---|---|
| simulated smooth | 1.002, 1.002, 1.007 | 0.99 to 1.01 | 0.82 / 0.81 | 0.809 |
| simulated wiggly | 0.988, 1.004, 0.995 | 0.97 to 1.01 | 0.85 / 0.81 | 0.803 |
| Munich rent | 0.936, 0.898, 0.944 | 0.91 to 0.95 | 0.87 / 0.80 | 0.808 |
| Dutch boys BMI | 0.998, 1.001, 0.997 | 0.99 to 1.01 | 0.80 / 0.80 | 0.805 |
| motorcycle | 1.025, 0.934, 0.999 | 0.93 to 1.10 | 0.94 / 0.75 | 0.716 (0.85, 0.62, 0.68) |

On the simulated designs both band widths match the truth: the mean
in-context width is 1.03 and 1.01 times 2.56 sigma_i, the cross-fitted
1.02 and 1.01, with correlations of log width and log sigma_i of 0.995 and
0.97 (in context) and 0.994 and 0.95 (cross-fitted). Test coverage by
quintile of the true sigma_i is 0.80 to 0.82, except 0.77 in the top
quintile of the wiggly design. On the log scale, Munich rent's ratio is
0.94, 0.90 and 0.95, and Dutch boys' 1.00.

## What the results show

- On the simulated designs and Dutch boys the in-context bands have the same
  width as the cross-fitted ones: within 1% overall and within 3% in every
  quintile.
- On Munich rent the in-context bands are 6 to 10% narrower on every split,
  by about the same factor in every quintile (0.91 to 0.95). Its predictors
  are mostly integers and codes (area, construction year, location, bath,
  kitchen, district), so many rows have near-exact matches in the context.
  A uniform factor would be absorbed by sigma's intercept, but the ratio
  also varies by row (standard deviation of its log 0.12) and correlates
  with single predictors up to 0.32.
- The in-context band covers the row's own outcome more often than the
  cross-fitted band (0.85 against 0.81 on the wiggly design, 0.87 against
  0.80 on Munich rent) even where the widths agree: Kumo moves the band
  toward the row's own outcome. That matters for a location target, not for
  the width.
- Held-out calibration is close to 0.80 on four data sets, overall and by
  quintile of the predicted width. On the motorcycle data (99 training
  rows) it is 0.72 on average and 0.62 on one split, so the calibration
  check would reject the quantile route there.
- Cross-fitting costs five Kumo calls instead of one: 3.6 s against about
  1 s for 1500 rows, 6 s for 2311.

## Limits

Five data sets, three splits each, 4 estimators. Only the 10-90% band was
compared; other levels and the asymmetry and tail ratios used for the family
shortlist were not. The test does not say how much a 7% narrowing changes a
fitted double model; that needs the spread search run on both targets.

## Files

- `kumo_context.py`, `results_kumo_context.jsonl` (one line per data set and
  split), `kumo_context.log`.
