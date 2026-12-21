# Intelligent use of mboostrs: the playbook

The failure mode this topic guards against is not the library. It is
calling `autofit` alone, once, and treating its output as the answer.
Follow these steps in order. Do not skip to fitting.

## 0. Declare the estimand before touching a model

Write down, in one sentence each: the response type and support
(continuous, count, proportion in (0,1), ordinal, censored, binary with
label noise, positive-unlabeled, dyadic/pairwise, joint/multivariate),
the quantity to predict (mean, full distribution, quantile, probability,
ranking), and the deployment population (new rows, new groups, future
time, cold entities).

Then check representability. If the response is ordinal, beta-distributed,
censored, dyadic, label-noise-corrupted, PU, or joint, `autofit` will
substitute a different estimand (usually Gaussian or Bernoulli) and answer
a question nobody asked. Those cases go straight to a hand-specified
family or structural model (step 3); `autofit` may still run as a
benchmark, never as the candidate of record.

## 1. Explore before fitting

Run `explore_table` / `discover` / `insights` (whichever the installed
version exposes; if `insights` raises, record the error and continue with
the others — do not abandon exploration). Record, in writing:

- the strongest marginal drivers and their functional shapes;
- candidate interactions, **including pure-product and symmetric effects**
  that marginal screens miss (a term like `x1*x2` with zero marginals, or
  `|x1 - x2|`, will not appear in univariate rankings — test products of
  top pairs explicitly);
- grouping structure, time structure, duplicated or near-duplicated rows,
  leakage suspects, and the missingness pattern per column.

This list is the raw material for the hand-specified candidate in step 3.
If exploration finds nothing you did not already know, say so; do not skip
the step silently.

## 2. Probe the family by support *and* shape

Family choice is not settled by support alone. A proportion needs a beta
family, but also check whether dispersion varies with covariates; a count
needs Poisson vs. negative binomial decided by overdispersion, not habit.
Use `scan_lss_families(..., metric="cvrisk")` where available, and check
prediction-interval coverage on held-out folds, not just point loss. If a
shape parameter (sigma, nu, tau) plausibly depends on covariates, that is
a `gamlss` candidate with shape covariates, not a location-only model.

## 3. Always fit a candidate set, never `autofit` alone

Minimum candidate set:

1. **`autofit`** — the automated search, with a time budget (step 8).
2. **Hand-specified `gam` / `gamlss`** built from step 1's findings, with
   agent-supplied terms the search will not invent: product terms,
   segment / piecewise terms, `brandom` partial-pooling terms for grouped
   data, and shape covariates from step 2.
3. **A simple baseline** — intercept-only, linear/logistic, or last-value
   — so every claimed improvement has a floor to beat.

A run that reports only `autofit` is incomplete, however good its score.

## 4. Compare honestly

- All candidates are scored on **the same folds**, with preprocessing
  refit inside each fold.
- The winner of a spec search (`autofit`, or your own hand search over
  many specs) must be re-scored with **nested CV** or on an untouched
  holdout. The search's own CV score is optimistically biased by
  selection.
- `cv_risk` from a fitted model is a **conditional** risk estimate for
  that spec: the specification was discovered using all the labels, so
  the number is optimistic as an estimate of the search procedure.
  Never compare it against an honest CV estimate or an untouched-holdout
  score, never use it to weight an ensemble, and never report it as the
  headline generalization number. `model.cv_risk_note` states what the
  rows behind `cv_risk` also chose; nested CV (or an untouched holdout)
  is required for an honest estimate of a searched spec.
- Adopt a more complex candidate only if it beats the simpler one by a
  pre-stated threshold relative to the **standard error of the paired
  fold-wise difference** (change-SE), not by any positive margin. Ties go
  to the simpler, more interpretable model.

## 5. Check deployment conditions, not just CV

Before finalizing, test the candidate under the conditions step 0
declared:

- **Groups / time:** if deployment is new groups or future periods, CV
  must be grouped or forward-chaining; random-fold scores do not answer
  the question. Consider a partial-pooling (`brandom`) candidate whenever
  grouped structure exists, even if random CV does not reward it.
- **NaN and unseen levels at predict time:** feed the fitted model rows
  with NaNs and with categorical levels absent from training, and record
  what `predict` actually returns (silent NaN predictions are a known
  failure mode — check for them explicitly; do not assume imputation).
- **Cold entities:** score performance on entities with no training
  history separately.
- **Invariance:** if a driver is plausibly a proxy that will not hold at
  deployment (leakage, policy-dependent, site-specific), fit a candidate
  without it and report both.

## 6. Ensemble by out-of-fold performance

If ensembling, set weights from **out-of-fold predictions** on shared
folds, never from `cv_risk`: `cv_risk` is conditional on a spec
discovered using all labels and optimistic, so weighting by it rewards
the search, not the model. Cap the `autofit` weight when its selected
spec drops drivers that step 1 identified as strong — a searched spec
that omits a known driver is usually exploiting fold noise or a proxy,
and full weight imports that error. Report the weights and each member's
standalone OOF score.

## 7. Interpret and calibrate

- Use `contribution` / effects output to state what the final model says:
  which terms carry the signal, their shapes, and whether they match
  step 1's exploration. A model whose terms cannot be stated is not
  finished.
- Check calibration **by subgroup** (group, time period, predicted-value
  band), not only overall. A well-calibrated average can hide a badly
  miscalibrated segment that deployment will hit.
- For distributional models, report interval coverage by subgroup too.

## 8. Respect the budget

- `autofit` has **no timeout argument**: wrap it in your own wall-clock
  budget (subprocess or signal timer) and record the budget used. An
  unbounded search that eats the session is a process failure, not
  thoroughness.
- Expect a cost cliff as predictor count grows (roughly p > 500):
  pre-screen or stage the search instead of feeding everything at once.
- After any `autofit` run, check `surrogate_used` (or the equivalent
  flag) and report whether the surrogate path actually ran or silently
  fell back. A fallback changes what the result means.
- Direct staged fitting and `glmboost` are legitimate candidates when
  the spec is known and speed or sparsity matters; "not `autofit`" does
  not mean "not mboostrs".

## Worked mini-example

Response: a proportion in (0,1) with dispersion varying by site.
Step 0: estimand is the full beta distribution for new sites — `autofit`
would substitute Gaussian, so it is benchmark-only. Step 1:
`explore_table` finds two drivers and a pure-product interaction with no
marginals. Step 2: `scan_lss_families(metric="cvrisk")` favors BetaLSS
with sigma depending on site size. Step 3: candidates are `autofit`,
hand-specified BetaLSS `gamlss` (product term + sigma covariate +
`brandom(site)`), and a mean-only baseline. Step 4: shared grouped folds;
the hand spec is re-scored nested because its terms came from exploration
of the same data; it wins by more than the change-SE. Step 5: NaN and
unseen-site rows are fed to `predict` and checked. Step 6: no ensemble —
single winner, stated plainly. Step 7: contributions and per-site
calibration reported. Step 8: `autofit` ran under a 120 s external cap;
`surrogate_used` checked and reported.

## Anti-patterns

- Calling `autofit` once and shipping its output as the final model.
- Comparing candidates on different folds, or by `cv_risk`.
- Letting `autofit` silently replace an ordinal / beta / censored / PU
  estimand with Gaussian or Bernoulli.
- Skipping exploration, then missing a pure-product interaction no
  marginal screen can see.
- Ensembling with weights from in-sample or conditional risk.
- Never feeding NaN / unseen-level rows to `predict` before deployment.
- Reporting a score with no baseline, no change-SE, and no statement of
  what the model's terms say.
