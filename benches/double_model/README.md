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

# Prototype: the double model against the copula and a hand-written LSS model

The double model in step 2 of the plan, built from existing tools, scored
on held-out rows against the arms of `benches/copula_vs_lss`.

## Design

`prototype.py`. Five random 75/25 splits per data set, the splits of
`benches/copula_vs_lss`:

- Munich rent (2352 training rows, 730 test), Dutch boys BMI (5541 / 1753)
  and a simulated log-normal response (1534 / 466): positive responses.
- The two simulated Gaussian designs from the first section, 2000 rows
  (1534 / 466).

Arms, all fitted on the training rows only:

- **gauss**: `autofit` with the Gaussian family; quantiles are the mean
  plus the quantiles of its out-of-fold residuals.
- **copula**: `autofit(copula=True)`, as in `benches/copula_vs_lss`.
- **lss_hand**: gamboostLSS with `bbs(·, df=4)` on every predictor for
  both parameters (`GammaLSS(stabilization="MAD")` on positive responses,
  `GaussianLSS` otherwise), mstop by `tune_mstop`.
- **dm_gauss**: the double model with a Gaussian mean. The mean is
  `autofit(family="gaussian")`; the variance is `autofit(family="gammareg")`
  on the out-of-fold squared residuals. Then the mean's kept stages are
  refitted through `staged` with weights 1/sigma_i^2 and the variance search
  is repeated on the new residuals, until the selected terms of both models
  are unchanged (at most three rounds).
- **dm_gamma** (positive responses only): the same with a Gamma mean
  (`family="gammareg"`) and the out-of-fold Gamma unit deviances as the
  dispersion target, weights 1/phi_i.
- **_reml**: the double model's mean and spread formulas refitted jointly
  by `mb.gamlss` (GaussianLSS or GammaLSS), one penalized likelihood with
  smoothing parameters chosen by REML. Skipped when a formula holds a
  `btree`, which `mb.gamlss` cannot fit; `brad`'s ARD weights are removed.
- **_boosting**: the same formulas refitted jointly by gamboostLSS, with
  each `bbs(x)` rewritten as `bols(x) + bbs(x, center=TRUE, df=1)`; `brad`
  keeps its df and `btree` is kept; mstop by `tune_mstop` up to 10000.

Scores on the test rows: CRPS from 99 quantiles, negative log-likelihood
per row (NLL; not for gauss and copula, which give quantiles), and the
coverage and width of the central 90% interval. Lower CRPS and NLL are
better.

## Results

Means over the five splits. `n` is the number of splits the arm was scored
on.

| data | arm | n | CRPS | NLL | cov90 |
|---|---|---|---|---|---|
| Munich rent | gauss | 5 | 71.91 | | 0.908 |
| | copula | 5 | 70.96 | | 0.914 |
| | lss_hand | 5 | 70.08 | 6.191 | 0.915 |
| | dm_gauss | 5 | 70.34 | 6.182 | 0.910 |
| | dm_gauss_reml | 0 | | | |
| | dm_gauss_boosting | 5 | 71.46 | 6.194 | 0.908 |
| | dm_gamma | 5 | 70.31 | 6.195 | 0.919 |
| | dm_gamma_reml | 2 | 70.59 | 6.205 | 0.907 |
| | dm_gamma_boosting | 5 | 71.30 | 6.209 | 0.920 |
| Dutch boys BMI | gauss | 5 | 1.1205 | | 0.903 |
| | copula | 5 | 1.1116 | | 0.913 |
| | lss_hand | 5 | 1.1155 | 2.0662 | 0.919 |
| | dm_gauss | 5 | 1.1053 | 2.0776 | 0.926 |
| | dm_gauss_reml | 5 | 1.0943 | 2.0649 | 0.924 |
| | dm_gauss_boosting | 5 | 1.1404 | 2.1093 | 0.924 |
| | dm_gamma | 5 | 1.0921 | 2.0384 | 0.921 |
| | dm_gamma_reml | 5 | 1.0895 | 2.0355 | 0.918 |
| | dm_gamma_boosting | 5 | 1.1234 | 2.0684 | 0.920 |
| log-normal sim | gauss | 5 | 1.3543 | | 0.903 |
| | copula | 5 | 1.2658 | | 0.899 |
| | lss_hand | 5 | 1.2125 | 1.7057 | 0.919 |
| | dm_gauss | 5 | 1.2484 | 1.9144 | 0.936 |
| | dm_gauss_reml | 5 | 1.2482 | 1.9161 | 0.930 |
| | dm_gauss_boosting | 5 | 1.2528 | 1.9278 | 0.937 |
| | dm_gamma | 5 | 1.2139 | 1.7075 | 0.928 |
| | dm_gamma_reml | 5 | 1.2130 | 1.7049 | 0.915 |
| | dm_gamma_boosting | 5 | 1.2136 | 1.7067 | 0.919 |
| simulated smooth | gauss | 5 | 0.5114 | | 0.899 |
| | copula | 5 | 0.5154 | | 0.906 |
| | lss_hand | 5 | 0.4838 | 1.1213 | 0.889 |
| | dm_gauss | 5 | 0.4839 | 1.1203 | 0.894 |
| | dm_gauss_reml | 5 | 0.4834 | 1.1198 | 0.882 |
| | dm_gauss_boosting | 5 | 0.4861 | 1.1300 | 0.887 |
| simulated wiggly | gauss | 5 | 0.5441 | | 0.903 |
| | copula | 5 | 0.5510 | | 0.916 |
| | lss_hand | 5 | 0.8930 | 1.6755 | 0.913 |
| | dm_gauss | 5 | 0.5233 | 1.2086 | 0.900 |
| | dm_gauss_reml | 3 | 0.5114 | 1.2301 | 0.840 |
| | dm_gauss_boosting | 5 | 0.5172 | 1.2188 | 0.897 |

Paired differences over the same splits, as mean and number of splits on
which the first arm is better. "Double model" is dm_gamma on the positive
responses and dm_gauss on the simulated Gaussian designs.

| data | double model − copula, CRPS | double model − lss_hand, CRPS | double model − lss_hand, NLL | reml − double model, CRPS | reml − double model, NLL | boosting − double model, CRPS | boosting − double model, NLL |
|---|---|---|---|---|---|---|---|
| Munich rent | −0.648, 5/5 | +0.234, 2/5 | +0.004, 2/5 | +0.464, 0/2 | +0.003, 0/2 | +0.995, 0/5 | +0.015, 0/5 |
| Dutch boys BMI | −0.0195, 5/5 | −0.0233, 5/5 | −0.0278, 5/5 | −0.0026, 5/5 | −0.0029, 5/5 | +0.0313, 0/5 | +0.0300, 0/5 |
| log-normal sim | −0.0518, 5/5 | +0.0014, 1/5 | +0.0019, 1/5 | −0.0009, 3/5 | −0.0026, 4/5 | −0.0003, 2/5 | −0.0009, 4/5 |
| simulated smooth | −0.0315, 5/5 | +0.0001, 2/5 | −0.0009, 3/5 | −0.0005, 3/5 | −0.0005, 2/5 | +0.0022, 1/5 | +0.0097, 0/5 |
| simulated wiggly | −0.0277, 5/5 | −0.3697, 5/5 | −0.4669, 5/5 | −0.0056, 2/3 | +0.0334, 0/3 | −0.0061, 3/5 | +0.0102, 1/5 |

The alternation stopped with unchanged terms in 38 of the 40 double-model
fits; 28 stopped after the first reweighted round. Two reached the
three-round limit with the spread's terms still changing (Munich rent
split 2, simulated smooth split 4). The mean
or spread held a `btree` in 10 fits, so 10 REML refits were skipped: all
five Gaussian fits on Munich rent, three Gamma fits there and two on the
wiggly design. The boosting refit stopped at its 10000-step limit on four
of five Dutch boys splits for both families.

## What the results show

- The double model beats the copula on CRPS on every split of every data
  set: by 0.9% on Munich rent, 1.8% on Dutch boys, 4.1% on the log-normal
  response and 5 to 6% on the simulated designs. The copula has one
  spread for all rows; the double model fits the spread to the predictors.
- Against the hand-written LSS model it is within 0.1% CRPS on the
  log-normal response and the smooth simulated design, better on Dutch boys (5 of 5 splits) and
  much better on the wiggly design, whose mean has an x1 x2 interaction
  that the additive LSS formulas cannot fit (CRPS 0.52 against 0.89). On
  Munich rent its CRPS is 0.3% worse and its NLL equal.
- The family matters on skewed data: on the log-normal response the Gamma
  double model's NLL is 0.21 per row better than the Gaussian one's, and
  its CRPS 2.8% better.
- The REML refit improves the double model on Dutch boys (on all five
  splits, by 0.2% CRPS with the Gamma mean and 1.0% with the Gaussian),
  changes little on the log-normal and smooth data, and is worse on Munich
  rent (0.7% CRPS on the two splits it could fit). On the wiggly design its
  CRPS is 1% better (on two of three splits) but its NLL is worse on all
  three and its 90%
  interval covers 0.84: on splits 1 and 2 its mean is closer to the truth
  (root mean squared error 0.23 against 0.50 and 0.30), with 114 and 133
  effective degrees of freedom in `brad`, but sigma is 3 to 6% below the
  true sigma, because the joint likelihood estimates it from in-sample
  residuals of that flexible mean. The double model's sigma is 7 to 13%
  above the truth there, because it also holds the mean's error.
- The boosting refit is worse than the double model on Munich rent and
  Dutch boys on every split. Elsewhere its NLL is 0.001 per row better on
  the log-normal response with the Gamma mean and 0.01 worse on the
  simulated designs. On Dutch
  boys its df=1 smooths were still improving at 10000 steps. Before `brad`
  kept its df (`boosting_refit.py`, below), it was also far worse on the
  wiggly design.
- Neither refit improves the double model on every data set, so the rule
  in the plan, to keep a refit only if it beats the double model on
  held-out rows, is needed.

## Limits

Five data sets, five splits each. The REML refit was scored on two Munich
rent splits and three wiggly splits only. The keep-a-refit-if-better rule
was not run: each refit was scored on the test rows, which the rule could
not see. The alternation was not compared with the first round alone, so
its effect is not measured. No Kumo spread target was used.

## Boosting refit settings

`boosting_refit.py` refits the Gaussian double model's formulas by
gamboostLSS on sim_wiggly, Dutch boys and Munich rent with `brad` at df=1
(the df-matching rewrite) and an mstop limit of 3000 or 10000, at df=4, or
at the df autofit chose (48 on the split inspected). Mean CRPS on sim_wiggly:
0.714 at df=1 with limit 3000, 0.654 with limit 10000, 0.544 at df=4,
0.517 at autofit's df; Munich rent was unchanged except a small gain at
autofit's df (71.52 to 71.46). At df=1 the radial basis moves so little per
step that the x1 x2 surface is not fitted within 10000 steps; the
centred-margin tensor `bbs(x1, center=TRUE) %X% bbs(x2, center=TRUE)` in
the same formula adds nothing for x1 x2 (test RMSE of a one-parameter fit
against the true mean 1.375 with it, 1.377 without), as expected: centring
removes the linear part of each margin, and x1 x2 is the product of the
two linear parts. On Dutch boys, which has no `brad`, every variant was
still improving at its limit; on two splits, a step length of 0.5 and the
unmatched `bbs(age, df=4)` were also still improving at 10000 steps.

## Files

- `prototype.py`, `results_prototype.jsonl` (one line per data set, split
  and arm), `prototype.log`.
- `boosting_refit.py`, `results_boosting_refit.jsonl`, `boosting_refit.log`.

## Production autofit on the five held-out splits

[Per-split scores](results_autofit.jsonl) use the same outer rows and 99
quantiles as the prototype. The production arm uses
`family="auto_lss", joint_refit="reml", folds=3, max_mstop=400` with the
default CPU search. The copula and hand-written GammaLSS scores come from the
prototype's stored baselines, which used caps of 2,000 and 4,000. Family
selection and the decision to keep a joint fit each use training-fold
predictions. The outer assessment set is used for scoring.

| Data | Autofit CRPS | Copula CRPS | Hand-written GammaLSS CRPS | Autofit 90% coverage | Joint refit kept |
| --- | ---: | ---: | ---: | ---: | ---: |
| Munich rent | 70.387 | 70.957 | 70.075 | 91.36% | 0/5 |
| Dutch boys BMI | 1.094 | 1.112 | 1.115 | 92.39% | 5/5 |
| Simulated log-normal | 1.212 | 1.266 | 1.213 | 91.34% | 1/5 |

All three mean CRPS scores beat the copula and are at most 1% above the
hand-written model. Mean coverage is inside the planned 87–93% band for
each dataset. The search chose GaussianLSS on Munich rent and Dutch boys
BMI and LogNormalLSS on the simulated data in all five splits. Mean runtime
per split under the measured settings was 50 seconds on Munich rent, 7
seconds on Dutch boys BMI and 55 seconds on the simulation while the
datasets were running concurrently.

The recorded Kumo pilot used Munich rent split 0, with joint refit disabled
to measure the expert spread route. The five cross-fitted 10–90% bands
covered 80.46% of training rows and passed the coverage check. On the
untouched test rows, central 90% coverage was 89.13% and CRPS was 73.711,
compared with 73.458 for the copula and 72.509 for the hand-written LSS.
This is one split.

Run from the repository root with a new output path.

```bash
for data in munich_rent dutchboys_bmi lognormal_sim; do
  .venv/bin/python benches/double_model/autofit.py "$data" --folds 3 \
    --max-mstop 400 --output /tmp/autofit-double-model.jsonl
done
```

## Five paired splits per dataset for the Kumo spread route

The [paired results](results_kumo_paired.jsonl) use the same five outer
splits for each route. Both arms use three training folds, a 400-step
cap and `joint_refit="none"`. The family is held fixed within each
dataset. Munich rent and Dutch boys BMI use GaussianLSS. The simulated
log-normal response uses LogNormalLSS. This comparison measures the
surrogate route at a fixed family and refit policy.

| Data | Local CRPS | Kumo-guided CRPS | Local 90% coverage | Kumo-guided 90% coverage | Kumo spread adopted |
| --- | ---: | ---: | ---: | ---: | ---: |
| Munich rent | 70.387 | 70.919 | 91.36% | 90.57% | 5/5 |
| Dutch boys BMI | 1.126 | 1.107 | 92.49% | 92.69% | 0/5 |
| Simulated log-normal | 1.212 | 1.212 | 91.62% | 90.74% | 5/5 |

Kumo's BMI quantiles did not pass the spread check. The arm therefore
used a Kumo-guided mean and residual-based spread. All three Kumo arms
met the coverage target. Munich's Kumo-guided CRPS was 1.20% above the
hand-written GammaLSS reference. The local model was within 1% on the
same dataset.

```bash
for route in none kumo; do
  python benches/double_model/autofit.py munich_rent --family gaussianlss \
    --surrogate "$route" --joint-refit none --folds 3 --max-mstop 400 \
    --output /tmp/munich-distributional-routes.jsonl
done
```
