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
