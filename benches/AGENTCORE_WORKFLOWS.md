# Matched AgentCore package workflow benchmark

The [blind real-data follow-up](blind_package_study/README.md) used two
fresh agents, matched extracts with meaningful headers, and reserved
data from later dates.

The [311 decision trial](intake_decision_study/README.md) asks two fresh
agents to build and replay an intake risk model for a fixed review budget.

The [dispatch trial](dispatch_study/README.md) scores two fresh agents on
the cost of reserving too much or too little time. It includes a comparison
between candidates developed by the same agent and a second run on
disjoint trips.

## Local comparison

The assistant analyzed three matched synthetic tables twice with local Python.
The stock arm used pandas, Polars, NumPy, SciPy, statsmodels, scikit-learn,
and XGBoost, all listed in the [AWS preinstalled libraries](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/code-interpreter-preinstalled-libraries.html).
The treatment could use those same libraries plus mboostrs 0.3.0 and
onceover 0.1.14. The local package versions were pandas 2.3.3, Polars
1.41.0, NumPy 2.4.6, SciPy 1.16.3, statsmodels 0.15.0, scikit-learn 1.9.1,
and XGBoost 3.4.1.

Each arm had three analytical calls per case. The first call received
predictors and a field dictionary. The two subsequent calls received the
same development outcomes and used the same five shuffled folds for
comparing predictions. After locking the findings and recipes, the
evaluator executed each recipe twice in fresh Python processes with the
original development data and the 120 assessment predictors per case.
The assessment outcomes were used only for scoring. The same assistant
knew the general designs and ran the stock arm first. All analysis ran
locally in the assistant's session.

| Design | Checklist in both arms | Held-out RMSE in both arms | Gaussian NLL, stock / treatment | Tool seconds, stock / treatment |
| --- | ---: | ---: | ---: | ---: |
| Group reversal and varying spread | 4/4 | 1.294 | 1.521 / 1.537 | 3.87 / 2.73 |
| Threshold and varying spread | 3/3 | 1.248 | 1.443 / 1.451 | 3.26 / 2.62 |
| Mediation and time trend | 3/3 | 0.565 | 0.991 / 0.991 | 3.19 / 2.37 |

Both arms found all 10 checklist items with zero contradicted claims.
All six final recipes replayed reproducibly. The first evaluation caught
a scale error in the treatment recipe. Its Gamma spread prediction needed
`type="response"` to return a variance. The fix used only the prediction
inputs and left the original recipe selections in place.

The treatment selected the same stock mean recipe in each case after
evaluating boosted alternatives. It used mboostrs to model the two
covariate-dependent spreads, with slightly worse log loss than the stock
Gamma GLM in those cases. `explore_table` returned the onceover data-quality
reports, and `discover` surfaced the separate reading as the threshold
case's spread driver. The onceover identity detector returned zero
matches. A direct numerical check confirmed the rate-times-exposure
identity in each table.

The stock and treatment arms each used nine analytical calls. Their
subprocess execution times totaled 10.32 and 7.72 seconds, respectively,
a 25% reduction in the measured run. These times include interpreter
startup and exclude assistant reasoning, fixture generation, and
scoring. [Per-case scores and call times](results_local_agentcore_packages.json)

Run the same recipes and regenerate the scores from the repository root.

```bash
study=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 POLARS_MAX_THREADS=1 RAYON_NUM_THREADS=1 LOKY_MAX_CPU_COUNT=1
python -m benches.bench_local_package_sets prepare "$study/tables"
for run in 'stock audit stock_audit' 'stock analysis stock_diagnose' 'stock analysis stock_recipe' \
           'with_packages audit package_audit' 'with_packages analysis package_diagnose' \
           'with_packages analysis package_recipe'; do
    read -r arm phase script <<< "$run"
    python -m benches.bench_local_package_sets analyze "$study/tables" "$study/logs" \
        "$arm" "$phase" "benches/local_package_study/$script.py"
done
python -m benches.bench_local_package_sets score "$study/tables" "$study/logs" \
    benches/local_package_study/submissions.json
```

## Managed interpreter setup

The managed runner uses AgentCore Code Interpreter
`aws.codeinterpreter.v1` as shipped, including pandas, Polars, NumPy,
SciPy, statsmodels, scikit-learn, and XGBoost. The treatment uses the same
managed interpreter with the mboostrs wheel from the checkout installed
offline. [AWS preinstalled libraries](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/code-interpreter-preinstalled-libraries.html)

The same analyst gets the same schema, data, phase prompts and analytical
call budget in both arms. Use a fresh analysis conversation for each arm
to keep the first arm's findings out of the second arm's context. The
runner provides tools for the analyst and records calls and scores.
In phase one the uploaded table has no outcome.
Phase two uploads the training response. The assessment outcomes stay on
the evaluator's machine. A submitted recipe runs twice in new sessions,
with the same training rows and assessment predictors. The evaluation
records checklist findings, contradicted claims, prediction replay,
assessment RMSE, analytical call count, tool execution time and elapsed
time. Setup and evaluator replay calls are excluded from the analysis
budget.

Prepare matched synthetic tables locally.

```bash
python -m benches.bench_agentcore_workflows prepare --directory /tmp/agentcore-study
```

For a live run, use authenticated AWS credentials with permission to
start, invoke and stop the managed interpreter in the selected region.
The local CLI requires boto3. The treatment wheel must target the Python
version and Linux architecture reported by the stock session. Pass
`--state`, `--region` and `--profile` consistently for each session.
The treatment adds `--wheel` to both the `start` and `score` commands.
For Python 3.12, `maturin build --release --zig --compatibility manylinux_2_28
--interpreter 3.12 --target x86_64-unknown-linux-gnu` builds the x86-64
wheel. The corresponding ARM64 target is `aarch64-unknown-linux-gnu`.

1. Run `start --case /tmp/agentcore-study/case-1 --arm stock`.
2. Run `call --code analysis.py` for each exploratory action.
3. Run `reveal` when ready to fit the response.
4. Record claims in a JSON object with a `supported` list and save the
   recipe as Python code. Run `stop`.
5. Run `score --claims claims.json --code recipe.py`. The recipe reads
   `train.csv` and `newdata.csv`, and prints one JSON list of predictions.
6. Repeat with a fresh state file for the mboostrs arm. Use the same
   assessment case and analyst.
