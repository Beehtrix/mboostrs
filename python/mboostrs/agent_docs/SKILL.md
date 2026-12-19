---
name: analyzing-data-with-mboostrs
description: Explore a table with or without a target, review column roles, and fit, tune, interpret and save mboostrs models in Python. Covers additive boosting, REML GAMs, distributional regression and causal analysis.
---

# Analyzing data with mboostrs

## Understand the table first

Before screening, choosing terms or calling an automatic fit, identify what
one row represents and review **every column**. Use the data dictionary,
collection process and sample values. Record each field’s meaning, units,
timing, role and use or exclusion. Never assign meaning by a name pattern,
regex or dtype. Use these and automatic suggestions only as clues. If
renumbering a code should leave predictions unchanged, avoid fitting a
numeric trend to it. Resolve material ambiguities with the analyst or
state what you left out and why.

[Review column roles](topics/before-the-first-fit.md) before preparing the
modeling frame. With no target, explore relationships and propose questions
without inventing an outcome. For prediction, reserve evaluation units first
and explore only training rows. Use [the runnable first analysis](topics/golden-path.md)
("golden-path") to tune, predict and check a fit.

## Check the installed API

```sh
python -m mboostrs guide before-the-first-fit golden-path
python -m mboostrs sig tune_mstop
python -m mboostrs sig GAMBoostModel.predict
python -m mboostrs guide index
```

Use `mb.agent.agent_guide("before-the-first-fit")` for the column review and
`mb.agent.api_card("tune_mstop")` for the signature, return type and example.
Check the installed help and returned fields before using a method.

## Choose the fitting route

| User's task | Start with | Read next |
|---|---|---|
| Explore a table without a target | Review column roles and investigate patterns | [before the first fit](topics/before-the-first-fit.md) |
| Additive prediction, shrinkage, or learner selection, with a formula | `mb.gamboost` + `mb.tune_mstop`; `mb.glmboost` for linear learners | [first analysis](topics/golden-path.md) |
| Prediction with a known target and no formula | `mb.autofit(data, "y")` | `help(mb.autofit)` |
| Stages added by hand: a smooth model, then a tree on its residual | `mb.staged(data, "y", formula)` then `.boost(...)` | `help(mb.staged)` |
| Penalized smooth regression with REML and effect intervals, without a boosting path | `mb.gam` | [direct REML](topics/direct-reml-gam.md) |
| Model location and scale or other distribution parameters | `mb.gamboostLSS` (boosting) or `mb.gamlss` (REML) | [distributional branch](topics/distributional-branch.md), [direct REML](topics/direct-reml-gam.md) |
| Explore a specified outcome | `mb.discover` | [discover](topics/discover.md), [limits](topics/discover-limits.md) |
| Observational treatment effect | The estimators and assumptions in the causal route | [causal](topics/causal.md) |

Respect a supplied formula. Flag conflicts with the column review before
changing it.

## The automatic model

`mb.autofit(data, "y")` uses cross-validation to build a model in stages.
Check the family and compare the terms in `model.active_stages` with the
column review. Pass `groups=` or `time=` when the task requires those
splits. Check whether those fields also enter the fitted predictors.

`mb.fit` and `mb.autospec` were removed in 0.3.0.

For joint quantiles see `mb.quantile_boost`. For overlap and heterogeneous
effects see `mb.causal.CausalSpec` and `mb.causal.effect_model`.

## Decisions that affect correctness

- Reserve evaluation rows before screening, imputation, tuning, or selecting
  terms. Split by the deployment unit: independent rows, new groups, or
  future times. Use the same kind of split inside tuning. See
  [before the first fit](topics/before-the-first-fit.md).
- State the response support and use a matching family. Binary responses
  are 0/1. Use `type="response"` for probabilities or means; the link-scale
  predictor is different for non-identity links.
- Terms are formula syntax, not imported Python constructors:
  `"y ~ bols(x) + bbs(z, df=4) + brandom(site, df=4)"`. A surface over two
  columns is `bbs(x, z)`, the same learner as `bspatial(x, z)`. Exclude IDs and
  post-outcome columns unless their role is deliberate. Set a missing-data
  policy and keep category dtypes consistent at prediction.
- For boosting, inspect `.mstop` and `.at_boundary` from `tune_mstop` and
  use `.model`, which reuses its fitted path. A boundary optimum needs more
  search or an explicitly reported budget limit. For REML, inspect
  `.convergence` and warnings; there is no boosting stop count to tune.
- Predictive term gains, selection frequency, coefficient intervals, and
  causal effects answer different questions. A CV standard error is not an
  effect interval. Read the uncertainty route before making inferential claims.

## Open only the references needed for this task

Each quoted name also works with `python -m mboostrs guide NAME`; the
references are bundled beside this file.

| Need | Topics |
|---|---|
| First working model and common call/return conventions | "golden-path", "quick-reference" |
| Data roles, missing values, categorical levels | "before-the-first-fit", "missing-data", "categoricals" |
| Draft or inspect a formula | "screen-and-draft", "interactions-and-terms" |
| Tune boosting and define evaluation folds | "fit-and-tune", "pitfalls" |
| REML models and uncertainty after term search | "direct-reml-gam", "uncertainty", "uncertainty-selection" |
| Residual patterns or a weak held-out score | "diagnostics", "modeling-tactics", "specification-search" |
| Audit an outside probability score | "score-audit" |
| Exposure measured with error | "measurement-error" |
| Distribution choice, spread, or scenario comparisons | "distributional-branch", "sensitivity-and-contrasts" |
| Interpret and communicate an existing fit | "reading-a-fit", "interpretation", "explain", "closing-the-analysis" |
| Automated exploration and compute budgets | "insights", "discover", "discover-limits", "costs", "unattended-pipelines" |
| Find Python/R/Rust functions or save a fitted model | "task-map", "task-map-interpret-export" |
| Causal question, adjustment set, average effect | "causal", "causal-roles", "causal-average", "causal-outcome-models" |
| Heterogeneous effects, checks, transport | "causal-heterogeneity", "causal-effect-model-checks", "causal-effect-modifiers", "causal-transport" |
| Overlap, sensitivity, IV, panels, time series | "causal-overlap-sensitivity", "causal-instruments", "causal-panel", "causal-interrupted" |

Worked analyses: "example:rent-analysis", "example:claims-distributional",
"example:readmissions-pitfalls", "example:pm25-reference-gap", and
"example:disc-screening". Their measured results illustrate those datasets;
do not copy their thresholds or conclusions onto a new analysis.

## Finish at the requested scope

A first fit does not require every screen, stability selection, or a reference
booster. Run a diagnostic when it answers a live question; budget expensive
searches with the "costs" topic. A `reference_gap` or two-SE comparison is a
predictive diagnostic, not proof of a missing mechanism or a formal effect test.
Keep final test rows out of revisions: once their score informs a new model,
they are validation data, and a new independent assessment is needed.

Report the formula, family, split, tuning or convergence status, measured
performance, warnings, and limitations relevant to the user's question.
Save a reusable model with `mb.save_model(model, path)`; verify a reload's
predictions and retain the version, preprocessing, and evaluation record.
Creating an analysis does not authorize posting it to an issue or other service.

Optional skill installation: `python -m mboostrs skill install` copies this
folder to `.claude/skills/`; pass `--dest .agents/skills` for a project agent
skills directory. Installation is unnecessary to read the bundled guide.
