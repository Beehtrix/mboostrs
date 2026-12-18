# Blind audit of three real operational tables

Two fresh instances of the same assistant received matched local CSVs,
meaningful column names, and a request to find the strongest findings
that would affect an operational decision or analysis. They chose their
own questions. Neither received a source reference, field dictionary,
designated outcome, example finding, or access instructions for the
assessment rows. They ran with the same eight-call limit. The stock arm
could use pandas, Polars, NumPy, SciPy, statsmodels, scikit-learn and
XGBoost. The treatment could also use mboostrs and onceover.
[AWS preinstalled package list](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/code-interpreter-preinstalled-libraries.html)

The exports were assembled for this run. They preserve column semantics
and real measurement problems. Source recognition remains possible.
Credit depends on evidence from these extracts and replication on later
rows. The later dates test temporal generalization within these sources.
The bank panel also includes repeat institutions across the split.

| Table | Development | Assessment |
| --- | --- | --- |
| Trip records | 9,000 sampled rows from the April 2026 green taxi file | 9,000 sampled rows from the May 2026 green taxi file |
| Service requests | 10,553 requests opened September 15, 2026 | 11,050 requests opened September 22, 2026 |
| Institution reports | 5,194 year-end rows from 2021–2024 | 1,209 year-end rows from 2025 |

The trip files are the [NYC TLC Green Taxi Trip Records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page).
The service request files use nine fields from [NYC Open Data 311 requests](https://data.cityofnewyork.us/Social-Services/311-Service-Requests-from-2020-to-Present/erm2-nwe9),
with no addresses, coordinates or request identifiers. The institution
reports come from the repository's frozen BankFind year-end extract.
[FDIC BankFind bulk data](https://banks.data.fdic.gov/bankfind-suite/bulkData/bulkDataDownload)

## Results

| Measure | Stock | Stock plus mboostrs and onceover |
| --- | ---: | ---: |
| Submitted claims | 15 | 15 |
| Supported after the supplemental checks | 15 | 15 |
| Contradicted claims | 0 | 0 |
| Original end-to-end replays on the later extracts | 2/2 | 0/2 |
| Analysis calls, including the development replay | 5 | 7 |
| Seconds inside the analysis runner | 1.65 | 6.56 |

Both agents independently found vendor-specific missingness and fare
reconciliation, closures driven by service-request case mix, and a
large increase in bank deposit expense. Each also found different
operational details. The stock report found a half-hour cluster of
public-health closures just before the 60-day mark. The augmented report
decomposed the bank expense increase into a rate component and a deposit
mix component, and showed how the trip distance–fare relationship
changed across vendors and trip types. Both hit the cap of five claims
per table, limiting what the count can distinguish.

The augmented agent profiled the tables with onceover, inspected the
mboostrs API, and wrote its substantive checks in pandas and NumPy.
The benchmark therefore measures the effect of making the packages
available to the agents. It provides no direct estimate of an mboostrs
fit's contribution. The timings measure code inside the runner. Both
agents resumed after a usage-limit interruption, so we exclude wall
time across the interruption.

The augmented recipe required 2021 and 2024 bank rows. The original
held-out file contained only 2025, so the recipe stopped before replaying
its service and taxi checks. The stock recipe emitted diagnostics for
all claims on both runs. On the single-year bank file it could compare
levels, and its trend calculations had identical start and end years.
After recording those original results, the evaluator ran each script's
table-specific functions on the later taxi and service rows and on a
supplemental, disjoint panel of 5,163 bank rows from the original
2021–2024 period. The reports' substantive findings held across those
checks. That bank panel tests replication across institutions. The
review order was shuffled, although a replay traceback exposed
one arm to the evaluator.

[Stock memo](stock/report.json) · [Augmented memo](treatment/report.json) · [Claim ratings and diagnostics](results.json)

## Reproduce the setup

Prepare an empty working directory with `stock/tables`,
`treatment/tables`, and `evaluator` subdirectories. Inside
`evaluator`, save the April and May 2026 Green Taxi Parquets as
`trips_a.parquet` and `trips_b.parquet`. For `requests_a.csv` and
`requests_b.csv`, request the two creation dates above from
`https://data.cityofnewyork.us/resource/erm2-nwe9.csv` with a limit of
18,000 and these fields.

```text
created_date,closed_date,agency,complaint_type,descriptor,borough,incident_zip,status,open_data_channel_type
```

NYC can update historical request state. The registered file hashes
identify the exact versions used in the run.

```bash
python benches/blind_package_study/prepare.py "$study" python/mboostrs/datasets/fdic_bank_yearend.parquet
cp benches/blind_package_study/run_analysis.py "$study/stock/"
cp benches/blind_package_study/run_analysis.py "$study/treatment/"
```

For analysis, run each arm's Python work through its workspace copy of
`run_analysis.py` with a one-thread limit for BLAS, OpenMP, Polars,
Rayon and joblib. The wrapper counts executions and rejects imports of
the two additional packages in stock. Audit agents were instructed to
use only their assigned workspaces, without lookup or communication.
This was a context-isolated local benchmark with an instruction boundary
for data access. [Agent prompt](agent_prompt.md)

Freeze both reports before running
`python benches/blind_package_study/replay_audits.py "$study"`. The
evaluator sees the reports under shuffled submission labels, applies the
[scoring protocol](protocol.md), and then decodes the arms.

```bash
python benches/blind_package_study/supplemental.py "$study" python/mboostrs/datasets/fdic_bank_yearend.parquet
```
