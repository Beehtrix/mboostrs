# How much time should dispatch reserve?

Three service portfolios share a dispatch system. For each job forecast mean
duration for staffing and choose a reservation in minutes. One unused minute
costs one credit. One minute beyond the reservation costs nine credits.
Minimize average cost per job, weighting each portfolio equally. Dispatch
also wants to know where a common buffer fails, which fields explain the
differences, and which records need a data-quality check.

You have April dispatches in `data/dispatch.csv` and an operations export
in `data/completions.csv`. The unit is one dispatched job. The completion
feed is an append-only ledger. Use the latest revision per job, with
`elapsed_minutes` as the outcome. A job key is for linking and delivery.
Everything in the dispatch export is available when choosing a reservation.
Only that schema will be supplied for future jobs. The extracts are from
an offline exercise. Treat the columns as operational measures in this
exercise and use the supplied local clock times.

Zone and provider numbers are codes. Planned miles and the navigation
estimate describe the route. The remaining telemetry describes conditions
at booking. Feed versions and routes can change. Inspect missing values,
possible duplicates, and field relationships. Check which features help
for future dates. Describe your most consequential audit finding, what you
did about it, and how the decision performs in relevant subgroups.

For each portfolio compare a simple benchmark and a competitive fitted
alternative on later development dates. Choose by the decision objective.
Expose an explicit stock-library fitted challenger in both arms. A
single model may be shared across portfolios. Report the assumptions,
validation cost, coverage, and material limits in `memo.md`.

Write a standalone `replay.py` that refits from the two CSVs and scores
an unseen file with the dispatch schema. Test it on `data/preview.csv`,
which is a subset of the historical dispatches. The evaluation runs:

```text
python replay.py --data data --new future.csv --out predictions.csv
```

Write one CSV row per future job with columns `job_id,mean,reserve,stock_reserve`.
All predictions must be finite positive minutes. Submit the stock challenger's
reservation even if it also wins. Follow your assigned toolkit instructions
for any additional columns. Use deterministic seeds and a replay budget of
180 seconds on one CPU thread. Keep the input CSVs intact.
