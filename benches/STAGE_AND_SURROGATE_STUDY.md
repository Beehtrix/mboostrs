# Which autofit stages and surrogates add held-out accuracy?

The [per-split results](results_stage_and_surrogate_study.jsonl) contain 285
fits and predictions across three fixed outer splits of nine tables.
The training cap was 850 rows, the assessment cap was 1,000 rows, and
stopping was tuned in three training folds up to 160 steps. Every arm for a
given table and seed uses the same rows. Kumo's context consists entirely of
training rows.

The practical threshold was a 1% reduction in CRPS on at least two of the
three splits of a dataset. Each ablation repeats the whole search with one
stage disabled. This measures the contribution of a stage option through the
remaining search rather than the contribution of its fitted values in
isolation. Continuous and count CRPS uses 99 quantiles. The binary CRPS is
the Brier score. Coverage is the share of outer assessment rows in the
central 90% interval.

| Table | Main CRPS | Autofit CRPS | Kumo-guided autofit CRPS | Direct Kumo CRPS | Stages with repeatable material gain |
| --- | ---: | ---: | ---: | ---: | --- |
| Airfoil | 2.6752 | 0.9264 | 0.9326 | 0.5691 | Pairs, radial surface, tree |
| Kin8nm | 0.1131 | 0.0748 | 0.0597 | 0.0453 | Radial surface, tree |
| California housing | 38,203.24 | 31,144.25 | 30,435.53 | 21,515.60 | Tree |
| White wine | 0.4126 | 0.3998 | 0.4033 | 0.3257 | |
| Grid stability | 0.009895 | 0.004796 | 0.004626 | 0.002629 | Pairs, radial surface |
| Sarcos | 3.4626 | 2.3918 | 2.3394 | 1.7382 | Radial surface, tree |
| Munich rent | 75.30 | 75.31 | 75.52 | 72.03 | |
| Breast cancer, binary | 0.02678 | 0.02757 | 0.02889 | 0.02144 | |
| Polio cases, count | 0.75573 | 0.75654 | 0.76320 | 0.70807 | |

All three optional stages earned a material gain on some tables. The
default retains all three. The gate can still reject them within a fit.
Explicit Kumo guidance improved at least two splits on Airfoil, Kin8nm,
California housing, Grid stability and Sarcos. On Airfoil the third loss
offset the first two wins. Direct Kumo had lower mean CRPS than the
readable student on every table.

On grid stability the double model itself was poor at this stopping budget.
The selected boosting refit scored about 40% below the hand-written
distributional model in CRPS. On the other six continuous tables and the
count table, at least one distributional procedure scored within 1% of the
manual model or better, except for Munich under the lower cap. Munich's
[higher-budget sensitivity check](results_stage_and_surrogate_munich_budget.jsonl)
used a 400-step fitted-search cap. The returned distributional model scored
73.62 against 73.16 for the manual model, a 0.63% gap. The paired
comparisons therefore give no repeatable material deficit on both the
double model and its available refits that would motivate a staged
distributional chain on these tables.

The raw records include alternation rounds, accepted stages, selected
refits, coverage, RMSE and elapsed time. Print paired metric changes,
their standard deviations across splits, stage acceptance rates, and
failure counts from a group of result files with:

```bash
python -m benches.bench_stages_and_surrogates --summarize   benches/results_stage_and_surrogate_study.jsonl
```

The six OpenML tables use the prepared parquet inputs from
[`fit_heldout`](fit_heldout/README.md). To write a new table's results,
replace the dataset ID and use a new output path:

```bash
python -m benches.bench_stages_and_surrogates --dataset 44957 --output /tmp/airfoil-stages.jsonl
```
