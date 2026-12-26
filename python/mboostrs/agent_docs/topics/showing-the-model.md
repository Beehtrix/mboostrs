# Showing the model and the evidence behind it

A reader who doubts a result needs to see what was fitted, why, and that it
was fitted at all. This page lists what to show. It does not say which model
to use: choose that from the question and the data, and let the write-up
follow from the choice.

## Choose the method openly

Say why this method suits the question, in a sentence or two, and what was
considered instead. Useful reasons are about the problem: "we need the
difference between two groups with a range", "we expect a curve", "the spread
matters as much as the average", "only the prediction matters".

Several methods are usually defensible: a linear model, a smooth additive
model fitted by boosting or by REML, a mixed model, trees, matching, or a
table of averages. When the answer could depend on the choice, fit a second
one that works differently and report both answers. If a different method
predicts clearly better, say so, and say what yours is missing. If a simpler
one does as well, prefer it.

## What to show

Give each item in plain words and exactly, so that a reader who skips the
notation still follows the argument. Put them where the reader needs them:
some belong beside a finding, others in one section or an appendix.

1. **What is predicted.** The outcome as computed, including any adjustment,
   recoding or cap, with its unit.
2. **The model.** The equation, with every symbol defined, or the algorithm
   and its inputs when there is no equation.
3. **How it was fitted.** What is minimized, and how its flexibility was
   chosen.
4. **What the reported number is.** The comparison as a formula in terms of
   the model, and how its range was obtained. Name what the range allows for
   (sampling, clusters, the search for a model) and what it leaves out.
5. **The fit itself.** The software's own output and what to read in it,
   including the parts to ignore.
6. **One row worked through**, from its inputs to its prediction and error.
7. **How well it fits**, and where it does not.

The content of items 2 and 3 depends on the method:

| Method | Write out | Flexibility chosen by |
|---|---|---|
| Linear or logistic | the linear predictor and the link | the terms included, and how they were picked |
| Smooth model, REML | the terms, their basis and penalty, the criterion | the smoothing parameters it returned |
| Boosting | the loss, the candidate terms, the step length | the stopping iteration and the folds behind it |
| Tree ensemble | the loss, the inputs, how a comparison is computed from it | the tuning grid, folds and chosen values |
| Mixed or Bayesian | each level of the model, the priors | the variance estimates, the sampler checks |
| Distributional | one equation per parameter | as above, for each of them |
| Causal design | the effect defined without the model, its assumptions | the models for treatment and outcome |

Use only as much notation as the result needs. A difference between two
averages needs one line.

## Evidence that it was fitted

Printed output can be invented, so give the reader ways to check it:

- Insert output from the file the script saved. Never retype it, and say if
  you reformatted it. Fill tables and in-text numbers from saved results.
- Give the code that produced it, the software versions, the seeds, the date,
  and a hash of the input file.
- Draw the fitted relation over the data, with averages of the raw data or
  partial residuals.
- Where the result matters, repeat it with independent software or a different
  estimator, and print both sets of numbers. Explain any difference that
  remains; do not hide it. A difference is often a finding about one of the
  programs.

Use what applies. A quick answer may need the code and one check. A report
that supports a decision needs most of them.

## Evidence that it fits

- Compare measured and predicted averages across the ranges of the main
  factors, and separately for the groups the report compares. A good overall
  score can hide a group with a wrong curve.
- Draw each curve separately for the main groups before letting them share one.
  A shared curve is an average: it can be too high for the young in one group,
  too low for the old in another, and look right overall. If the shapes differ,
  fit and show them separately, and give the size for each group.
- Measure a personal trait on the person. The age of the oldest person in a
  crash, or the average income of a household, answers another question.
- Score the model on rows it did not see, against the plain average, a simpler
  model and a flexible one. Split so that the test rows are as new as the ones
  the reader cares about.
- Show the version that failed, if it teaches something: what was wrong, which
  check exposed it, and what changed.
- State the assumptions that are false here and whether they matter for the
  numbers reported.

"example:blood-pressure-report" shows one analysis written this way.
