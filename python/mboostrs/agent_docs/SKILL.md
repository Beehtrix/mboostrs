---
name: analyzing-data-with-mboostrs
description: Explore a table with or without a target, review column roles, and fit, tune, interpret and save mboostrs models. Covers additive boosting, REML GAMs, distributional regression, causal analysis.
---

# Analyzing data with mboostrs

## Understand the table first

Before screening, choosing terms or calling an automatic fit, identify
what one row represents and review **every column** (data dictionary,
sample values). Record each field’s meaning, units, timing, role and
use or exclusion. Never assign meaning by name pattern, regex or dtype;
these and automatic suggestions are clues only. If renumbering a code
should leave predictions unchanged, fit no numeric trend to it. Resolve
material ambiguities with the analyst or state what you left out and why.

[Review column roles](topics/before-the-first-fit.md) first. With no
target, explore and propose questions without inventing an outcome. Use
[the runnable first analysis](topics/golden-path.md) ("golden-path") to
tune, predict and check a fit.

## Check the installed API

```sh
python -m mboostrs guide before-the-first-fit golden-path
python -m mboostrs sig tune_mstop
python -m mboostrs guide tasks task:panel
```

`mb.agent.agent_guide(name)` gives a topic; `mb.agent.api_card(name)`
a signature, return type and example. Check installed help and returned
fields before using a method.

## Choose the fitting route

`mb.agent.agent_guide(task="panel")` gives a task's calls, signatures
and forced decisions.

<!-- routes:start -->
| Task | Start with | Page |
|---|---|---|
| Explore a table, no target | `mb.explore_table` | `explore` |
| Predict with a formula | `mb.gamboost` + `mb.tune_mstop` | `predict` |
| Predict without a formula | `mb.autofit(data, 'y')` | `autofit` |
| REML smooth regression | `mb.gam` | `reml` |
| Location, scale and more | `mb.gamboostLSS` or `mb.gamlss` | `distributional` |
| Counts with excess zeros | `mb.gamboostLSS` with `ZIPoLSS` | `counts` |
| Time to one or more kinds of event | `mb.cumulative_incidence`; `mb.cause_specific_cox` | `survival` |
| Explore a specified outcome | `mb.discover` | `discover` |
| Average effect of a treatment | `mb.causal.CausalSpec` + `mb.causal.aipw` | `causal` |
| How the effect varies | `mb.causal.effect_model`; `mb.causal.subgroup_effects` | `heterogeneity` |
| Effect in another population | `EffectModel.transport` | `transport` |
| Staggered adoption in panel data | `mb.causal.did` | `panel` |
| One series, known interruption | `mb.causal.its` | `interrupted` |
| Exposure measured with error | `mb.causal.regression_calibration` | `measurement-error` |
| Audit an outside score | `mb.score_audit` | `score-audit` |
| Many estimates with standard errors | `mb.shrink_effects` | `estimates` |
| Outcome seen only on selected rows | `mb.sample_selection` | `selection` |
| Randomized treated shares | `mb.causal.saturation_effects` | `spillover` |
| Unequal attrition in a trial | `mb.causal.attrition_bounds` | `attrition` |
| Treatment switching at a cutoff | `mb.causal.rd_effect` | `discontinuity` |
| Bunching below a threshold | `mb.causal.bunching` | `bunching` |
<!-- routes:end -->

`mb.autofit(...)` is the default first call for a tabular target with no
formula: Kumo proposes the specification when `onceover_kumo` is
installed with weights downloaded, mboostrs fits it, and
`model.surrogate_used` states which route ran. Read "autofit" first;
never for a causal estimand. `mb.glmboost` fits linear learners;
`mb.staged` adds stages by hand; joint quantiles: `mb.quantile_boost`.
`mb.fit`/`mb.autospec` were removed in 0.3.0.

Work the playbook in "intelligent-use", not autopilot: declare the
estimand and check `autofit` can represent it; explore before fitting;
probe the family by support and shape; always fit a candidate set
(`autofit`, a hand-specified `gam`/`gamlss`, a simple baseline), never
`autofit` alone; compare on shared folds with nested CV for searched
specs — `cv_risk` is conditional on a spec discovered using all labels
and optimistic, so never compare it with honest CV or weight an
ensemble by it; check deployment conditions; interpret and calibrate
by subgroup; budget the search.

Respect a supplied formula; flag conflicts with the column review first.

## Decisions that affect correctness

- Reserve evaluation rows before screening, imputation, tuning or term
  selection. Split by deployment unit (rows, new groups, future times),
  likewise inside tuning. See
  [before the first fit](topics/before-the-first-fit.md).
- Match family to response support; binary is 0/1. Use
  `type="response"` for probabilities/means; link-scale differs for
  non-identity links.
- Terms are formula syntax, not Python constructors:
  `"y ~ bols(x) + bbs(z, df=4) + brandom(site, df=4)"`; a two-column
  surface is `bbs(x, z)` (= `bspatial(x, z)`); `bmrf(region, K=K)` is
  areal (0-based codes), `bmono(x)` monotone. Exclude IDs/post-outcome
  columns; set a missing-data policy; keep category dtypes consistent.
- Boosting: inspect `tune_mstop`'s `.mstop`/`.at_boundary`, use `.model`
  (reuses its fitted path); a boundary optimum needs more search or a
  reported budget limit. REML: inspect `.convergence`/warnings; no stop
  count to tune.
- Term gains, selection frequency, coefficient intervals and causal
  effects answer different questions; a CV standard error is not an
  effect interval. Read the uncertainty route before inferential claims.

## Open only the references needed

Each quoted name works with `python -m mboostrs guide NAME`.

| Need | Topics |
|---|---|
| First model and call conventions | "golden-path", "autofit", "intelligent-use", "quick-reference" |
| Data roles, missing values, categorical levels | "before-the-first-fit", "missing-data", "categoricals" |
| Draft or inspect a formula | "screen-and-draft", "interactions-and-terms" |
| Tune boosting and define evaluation folds | "fit-and-tune", "pitfalls" |
| REML and uncertainty after term search | "direct-reml-gam", "uncertainty", "uncertainty-selection" |
| Residual patterns or a weak held-out score | "diagnostics", "modeling-tactics", "specification-search" |
| Scores, estimates, noisy or missing data | "score-audit", "shrink-effects", "survey", "measurement-error", "sample-selection", "attrition-bounds", "competing-risks" |
| Distributions and scenario comparisons | "distributional-branch", "sensitivity-and-contrasts" |
| Interpret and report a fit | "reading-a-fit", "interpretation", "explain", "closing-the-analysis" |
| Automated exploration and compute budgets | "insights", "discover", "discover-limits", "costs", "unattended-pipelines" |
| Python, R and Rust names; saving a model | "task-map", "task-map-interpret-export" |
| Causal question and average effect | "causal", "causal-roles", "causal-average", "causal-outcome-models" |
| Other causal estimands and designs | "causal-heterogeneity", "causal-effect-model-checks", "causal-effect-modifiers", "causal-transport", "causal-subgroups", "causal-overlap-sensitivity", "causal-instruments", "causal-panel", "causal-interrupted", "causal-spillover", "causal-discontinuity", "causal-bunching" |

Worked analyses: "example:rent-analysis", "example:claims-distributional",
"example:readmissions-pitfalls", "example:pm25-reference-gap",
"example:disc-screening". Do not copy their thresholds.

## Finish at the requested scope

A first fit needs no exhaustive screen or reference booster. Diagnose
when it answers a live question; budget searches with "costs". A
`reference_gap` is a diagnostic, not proof of a missing mechanism. Keep
final test rows out of revisions.

Report formula, family, split, tuning/convergence status, measured
performance, warnings, limitations. Save with
`mb.save_model(model, path)`; verify a reload's predictions; retain
version, preprocessing, evaluation record.

`python -m mboostrs skill install` copies this folder to
`.claude/skills/` (`--dest DIR` for another directory).
