# Discovery roadmap evaluations

## Candidate graphs

[`bench_graph_specifications.py`](bench_graph_specifications.py) compares Kumo
adjacency, a graph-independent mboostrs screen, and the union of graph
proposals and replicated conditional CRPS gains. The graph and additive fits
are built inside each outer training fold. Kumo uses target-focused search,
one estimator, at most 360 training rows, and a maximum conditioning set
of one. Orientation quality is reported independently of predictive support.

| Planted graphs, 12 runs | Mean link precision | Mean link recall |
| --- | ---: | ---: |
| Independent spline screen | 0.928 | 0.900 |
| Kumo graph | 1.000 | 0.850 |
| Combined | 1.000 | 0.950 |

The benchmark used 5, 12, 20 and 30 observed columns. Mean time for
the full graph, conditional fits, and outer scores was 68.3, 39.9, 83.2
and 40.1 seconds respectively.
Target-focused pruning and concurrent tasks affect these wall times.
Use these as run-time measurements for this protocol, rather than as
estimates of scaling for a full graph over every column.

The graph-derived adjustments covered the planted linear effect in 35 of
70 fold-and-adjustment comparisons. The all-columns fit covered it in 0 of
36 folds. That fit conditions on the mediator and removes part of the
pathway it is trying to estimate. Without analyst or temporal constraints,
Kumo identified the expected parent in 3 of 36 folds and the expected
mediator and child in 0 of 36. The adjacency results give stronger
evidence than the role labels in this experiment.
In a separate five-column [order sensitivity run](results_graph_order_sensitivity.json),
supplying the data-generating temporal order recovered the mediator and child
in all three folds and the observed common cause in two.
[Per-run role, link and coverage results](results_graph_specifications.jsonl)

The [ordered study](results_graph_ordered_study.jsonl) repeated all 12
planted runs with the generating order supplied as analyst knowledge. The
observed common cause and the child were correctly labeled in 36/36 folds
each, and the mediator in 35/36. Adjustment intervals covered the planted
effect in 28/36 folds. Mean time for Kumo graph discovery alone was 10.4,
15.0, 15.4 and 17.2 seconds per fold at 5, 12, 20 and 30 columns.
These results quantify what the search can recover with a correct order.

On the Sachs reference graph, combined screening increased recall for
PIP2 from 0.33 to 0.67 at precision 1.00. For P38 it increased recall
from 0.50 to 1.00 and reduced precision from 1.00 to 0.33. PKC recall was
0.33 at precision 1.00 with either graph-based route. The case uses a
seeded 900-row subset of the [Sachs data and reference graph distributed
with Causal Discovery Toolbox](https://github.com/FenTechSolutions/CausalDiscoveryToolbox/tree/master/cdt/data/resources).

## Comparing a shape declaration with Kumo

The [Munich shape study](results_munich_declarations.json) uses the same five
folds and 260-step budget for each unrestricted and restricted mean fit.
The 1,000-row seed-8 sample estimates changes on the rent scale. Both the
increasing declaration and the increasing-concave declaration were
inexpensive under the configured 1% held-out NLL rule. Their mean paired
NLL costs were 0.0027 and 0.0072. The common unrestricted ALE from
100 to 110 m² increased by €57.15. Kumo, evaluated on the exact same
ALE boundary frames, estimated €74.75. The result records the sampled
support, local violation ranges, held-out RMSE, and interval coverage and
width.

## Target-free field review

The [Munich target-free run](results_munich_target_free.json) audited 850
rows. The local models predicted each numeric or categorical field out
of fold in 0.85 seconds. Five-fold Kumo predictions over all nine fields
took approximately 82 seconds including the audit. Kumo's held-out
predictability skill exceeded 0.999 for rent, area, and rent per square
metre, identifying their shared information before any field was named
as the response.

## Same-assistant evaluation

The assistant performed the analyses directly. It first recorded its
pandas/statsmodels findings, then used mboostrs on independent draws of the
same designs. Column names were relabeled. Each arm began with a field
dictionary and target-free training rows, then received the outcome.
Recipes were submitted before reading the evaluation key or the assessment
rows. All six recipes replayed in clean Python processes.

| Design | pandas/statsmodels checklist | mboostrs checklist | pandas/statsmodels RMSE | mboostrs RMSE |
| --- | ---: | ---: | ---: | ---: |
| Group reversal and varying spread | 4 | 4 | 1.240 | 1.308 |
| Mediation and time trend | 3 | 3 | 0.646 | 0.680 |
| Threshold and varying spread | 3 | 3 | 1.190 | 1.170 |

Neither arm made a contradicted claim in these three submissions. The
checklist tied on all three designs, so this evaluation did not demonstrate
a checklist advantage for the package. The RMSEs are from independently
sampled assessment rows, not paired predictions on the same rows. This is
a same-assistant workflow check with prior knowledge of the benchmark
design, rather than an independent blinded model evaluation.
[Submitted findings, replayed recipes and scores](results_target_free_agent_review.json)

The follow-up compared the documented AgentCore package set locally with
the same packages plus mboostrs and onceover on identical rows.
[Matched package-set evaluation](AGENTCORE_WORKFLOWS.md#local-comparison)
