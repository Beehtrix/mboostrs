# Guided 311 intake decision trial

Two fresh instances of the same assistant received identical historical
extracts and an operational decision to make. The review team has capacity
for 10% of each intake day. Its objective is to catch as many cases with
no recorded closure by day 30 as possible. The assistants prepared labels,
compared models, and submitted an allocation recommendation and a replay
script. The task came from [the common brief](brief.md).

The stock environment used local pandas, Polars, NumPy, SciPy, statsmodels,
scikit-learn, and XGBoost. The treatment used that same environment plus
onceover and mboostrs. Both had ten analytical calls and installed package
documentation. The treatment had to attempt both an audit and a fitted
model with the added packages. It could select a stock model if its
validation favored one. [AWS AgentCore package list](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/code-interpreter-preinstalled-libraries.html)

The data are newly assembled extracts of 2026 NYC 311 requests for HPD,
DOT, DPR, DEP, DSNY, and DOB. The exports omit addresses and coordinates.
Development uses seven intake days through September 24, with 34,215
intakes and 34,150 eligible outcomes. Assessment uses three later days
in November, with 16,439 intakes and 16,418 eligible outcomes. The
development labels have enough follow-up before the first assessment
date. The public snapshot has no historical field-edit log. The trial
treats the supplied routing fields as the intake values and measures
recorded administrative closure. [NYC Open Data source](https://data.cityofnewyork.us/Social-Services/311-Service-Requests-from-2020-to-Present/erm2-nwe9)

The assistants received no later rows, source lookup, expected findings,
or other arm's context. The scoring rules and operational reference were
locked before the submissions. Evaluation includes label eligibility,
precision at the review capacity, calibration, and fresh-process replay.
[Scoring protocol](protocol.md)

## Results

The November assessment had 2,974 recorded deadline misses among 16,418
scorable requests. All four rows below use the same 1,645 review slots
under the protocol's common ranking and daily rounding rule.

| Method | Misses caught | Review precision | Miss recall | Average precision | Brier score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Constant historical rate | 289 | 17.6% | 9.7% | 0.181 | 0.149 |
| Smoothed agency and complaint rates | 627 | 38.1% | 21.1% | 0.377 | 0.141 |
| Stock agent, regularized logistic regression | 720 | 43.8% | 24.2% | 0.412 | 0.143 |
| Augmented agent, mboostrs binomial boosting | 701 | 42.6% | 23.6% | 0.400 | 0.143 |

The final ranking tied on November 1 (201 catches each). Stock caught
9 more on November 5 and 10 more on November 9. The augmented model
had a higher ROC AUC (0.762 versus 0.752). Stock caught more cases at
the actual review capacity. Rounding the quota down, as both agent
memos proposed, removed two review slots and left both model catch
counts unchanged. Both model averages underpredicted the eligible
population miss rate of 18.1%. Their mean risks were 14.2% and 13.6%,
respectively. The smoothed rate reference had better Brier loss than
either fitted submission.

Both scripts generated the correct 34,150 historical labels, excluded
all 65 invalid training timelines, and returned finite probabilities
for every future intake. Both replayed identically in two separate
processes. The stock analysis used seven Python calls and 16.3 seconds
of measured execution. The augmented analysis used nine calls and
17.3 seconds. Three of its calls ended in errors before it completed
the audit, model comparison and replay.

Both memos identified a September 12 Parks anomaly. The augmented
memo isolated 708 distinct unresolved requests into three sets of 236
that shared 233 creation minutes. An independent check reproduced those
counts. This is a concrete lead for investigating the import or closure
feed. The source cannot establish why those records were generated.
The augmented agent used onceover for profiling and follow-up analysis
to resolve specific records. This comparison cannot isolate which
part of that workflow caused the additional finding.

This is one comparison between two agents on three days. It gives direct
evidence about their choices at review capacity, including the value of
the audit and the cost of getting to a runnable recipe.

[Stock memo](stock/memo.md) · [Augmented memo](treatment/memo.md) · [Scored results](results.json)

## Reproduce the pilot

```bash
python benches/intake_decision_study/fetch.py "$study"
python benches/intake_decision_study/prepare.py "$study"
for arm in stock treatment; do
    cp benches/intake_decision_study/brief.md "$study/$arm/BRIEF.md"
    sed 's/len(records) >= 8/len(records) >= 10/' benches/blind_package_study/run_analysis.py > "$study/$arm/run_analysis.py"
done
```

Run the stock and treatment agents with their separate workspaces and the
respective installed docs. For stock, the bundled reference used installed
docstrings for `ColumnTransformer`, `OneHotEncoder`, `XGBClassifier`,
`average_precision_score` and `brier_score_loss`. For treatment, it used
`onceover.agent_guide()` and `mboostrs.agent.agent_guide("golden-path")`.
Each analysis call goes through `run_analysis.py` with one thread for
BLAS, OpenMP, Polars, Rayon and joblib. The wrapper limits executions and
blocks the added packages in stock. Workspace isolation is an instruction
boundary.

After both submissions are final, run:

```bash
python benches/intake_decision_study/score.py "$study"
```

Historical source records can be corrected. The trial manifest records
the raw-file hashes to identify the exact inputs.
