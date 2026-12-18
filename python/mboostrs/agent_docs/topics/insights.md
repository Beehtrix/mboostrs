# Insights: the optional first pass

## Step 0 — optional first pass with a specified outcome

[Review the columns](before-the-first-fit.md) and supply only eligible
predictors and the outcome on development rows. If an agent cannot justify
the numeric order of a code, avoid interpreting a slope on that code.

`mboostrs.insights(df, response)` runs screen → fit → diagnose → propose in
one call and returns a ranked list of `Finding`s (`.finding`,
`.effect_size`, `.uncertainty`, `.basis`, `.next_action`). `basis="measured"`
means the effect was fitted and scored on held-out folds; `"detected"` means
structure was found in a residual without fitting that structure. Treat each
finding as a hypothesis to check. Interpret predictive gains in the loss
units, such as squared response units for a Gaussian fit. Pass `family=`
explicitly for a binary or count response.
