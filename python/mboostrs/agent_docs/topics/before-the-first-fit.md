# Understand the table before screening or fitting

## Establish what a row means

Read the analyst’s question, data dictionary, collection notes and join logic.
Identify the entity, time period and unit of observation. Check whether an
entity repeats and whether a join multiplied rows. For prediction, establish
what would be known at the moment of prediction and who or what will be new.
Reserve evaluation units accordingly before exploring relationships. Work on
development rows only, including when using a profiler.

## Account for every column

Keep a short record of each column’s meaning and units, when it becomes
available, its role in this question, and the action you will take. Include
the evidence for any non-obvious choice. Group related fields in the report
if their meaning and handling really are the same.

- Consult source definitions first. Compare a few values, distinct counts,
  repetitions, missing codes and dependencies with those definitions. Ask
  what a difference of one unit would mean. Names, dtypes and profiler
  suggestions are clues. None establishes meaning on its own. Use pattern
  matching to locate fields for review. Never encode a semantic decision
  as a regex or a list of column names. Record the decision for this dataset
  and question, along with the evidence that justifies it.
- Separate measurements, counts, unordered labels, ordered categories and
  dates. A numeric category may have an order without equal spacing. For
  labels, ask whether arbitrarily renumbering them should change a prediction.
  If it should not, avoid slopes, smooths and cut points on their codes.
- Distinguish unique keys from repeated group membership. Keep keys for
  joins and alignment. A repeated entity can be a predictor, a split unit,
  both or neither. Check how it will be used at prediction time.
- Identify outcomes, denominators, exposures, weights and derived fields.
  Check arithmetic identities, future information, measurements taken after
  the outcome and summaries calculated across the evaluation boundary.
  Exclude anything unavailable at prediction time. For a causal question,
  read the `causal-roles` topic before choosing adjustments.
- If a decision depends on an unclear definition, look for documentation or
  ask a focused question. If clarification is unavailable, state the ambiguity,
  leave a risky field out of the initial fit and explain how to revisit it.
  Continue with the parts that do not depend on that choice.

## If there is no target

Run `mb.explore_table(development_rows)` to surface possible row keys,
group codes, ordered fields and associations that recur in both halves.
Inspect the held-out predictability of each field for redundant or
derived measurements. A high score warrants checking the definition
and collection time. Read the adjustment evidence for plausible group,
time or third-column explanations.

Do not choose an outcome just to run a supervised tool. Look for repeated
patterns, unusual combinations, shifts over time and differences between
groups. Separate definitions and data quality issues from substantive
findings. For each promising lead, give its magnitude, support, a competing
explanation and a way to check it on other rows, groups or periods. Say
what you searched. A short list of questions, or no reliable lead, can
complete the task. Revisit the roles when an outcome is chosen.

## Put the decisions into the analysis

Build a modeling frame containing only the intended inputs and response.
Keep split keys separately when needed. Check that an automatic workflow
will not use a split key as an unintended predictor. Apply the same label
encoding at training and prediction. Review the proposed terms and fitted
formulas against the record, including interactions and spread terms.
Explain conflicts with an analyst’s specification before changing it.

In the bundled Munich survey, one row represents an apartment. For predicting
monthly rent in districts absent from training, the roles are as follows.

| Column | Evidence and decision |
|---|---|
| `rent` | Monthly net rent in euros, the response. |
| `rentsqm` | Multiplied by area it recovers the response up to rounding. Exclude it even if it scores well. |
| `area`, `yearc` | Floor area in square metres and construction year. Differences have units. Consider smooth effects. |
| `district` | A postal code. Keep it for splitting, exclude the raw code from the predictors. For known districts a group effect such as `brandom(district)` may be useful. Use coordinates or adjacency for spatial proximity. |
| `location` | Three ordered quality classes. Separate indicators avoid assuming equal steps. |
| `bath`, `kitchen`, `cheating` | Indicators for amenities. The dictionary identifies `cheating` as central heating. |

See `mb.agent.agent_guide("example:rent-analysis")` for a runnable analysis.

Choose how to handle missing data before comparing models. With
`na_action="omit"`, use the same complete rows for comparisons and account
for rows that cannot be scored. With `na_action="impute"`, fit imputation
on training rows and replay it on new rows. See the `missing-data` topic.
