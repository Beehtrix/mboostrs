# Which new requests should get a 30-day follow-up review?

A municipal operations team can review 10% of incoming requests per intake
day. Its goal is to catch as many requests with no recorded closure within
30 calendar days as possible. Estimate each request's risk at intake and
explain how you would use the estimates to allocate the review slots.
This pilot covers the agencies present in the supplied extract.

`data/intake_history.csv` contains fields supplied to the intake scorer.
`data/status_extract.csv` contains a later snapshot of case records taken on
December 16, 2026. `data/intake_preview.csv` is a small sample of rows from
the historical intake table to test the replay interface. A later intake
extract with the same schema will be scored privately. These extracts retain
the city's public administrative fields. Treat the routing and category
fields in the intake table as the observed intake snapshot for this trial.
The source does not provide a point-in-time edit history for those fields.

Construct the outcome from recorded closure timestamps. A closure from
creation through the same local clock time 30 days later counts as timely.
When the snapshot has at least 30 days of follow-up, a missing closure date
or a closure after that deadline is a miss. A timestamp before creation or
outside the snapshot is invalid and the corresponding request is ineligible
for outcome scoring. Use the recorded closure only as an administrative
measurement. Estimate risk of a deadline miss without making claims about
the effect of staff intervention.

Check the extracts, join the outcome, and compare at least an empirical
reference and one fitted model on a defensible validation split. Use the
intake fields for predictions, with `request_id` used for joining and
delivery only. Describe important exclusions, the validation design,
calibration, performance at the review capacity, and one finding that
would change a practical decision or a data check.

Submit `memo.md` and an editable `replay.py`. The evaluator runs:

```text
python replay.py --data DATA_DIRECTORY --intake NEW_INTAKE_CSV --predictions PREDICTIONS_CSV --labels LABELS_CSV
```

`PREDICTIONS_CSV` must have exactly one row per new intake request, with
`request_id` and a finite probability `risk` between zero and one.
`LABELS_CSV` must contain one row per eligible historical request, with
`request_id` and integer `miss_30d` equal to zero or one. Replay may refit
on historical data. Keep the historical tables immutable, and make your
submission self-contained within the assigned directory.
