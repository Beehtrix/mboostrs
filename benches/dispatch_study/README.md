# Reserving time for dispatch jobs

The decision is how much time to reserve before a job starts. A minute
of overrun costs nine credits and an unused minute costs one credit.
The optimal reservation is the conditional 90th percentile. Dispatch
also needs the conditional mean for staffing. The agents had to infer
the reservation rule from the loss in the [common brief](brief.md).

## What changed the decision

The independent stock agent had the lowest overall cost in both samples.
The augmented agent selected mboostrs in Central and West and its own
stock model in East. Both found that Central needed a different buffer
at the extremes of fleet utilization, and that in West the major delays
were concentrated where two capacity constraints coincided.

| Credits per job, lower is better | Navigation rule | Independent stock | Augmented selection | Augmented agent's stock candidate | Its mboostrs candidate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Central, varying spread | 16.62 | 13.71 | 13.74 | 13.86 | 13.74 |
| East, observed durations | 16.00 | 11.69 | 11.63 | 11.63 | 11.84 |
| West, occasional delays | 24.38 | 17.51 | 18.04 | 18.02 | 18.04 |
| **Primary, 24,000 jobs** | **19.00** | **14.30** | **14.47** | **14.51** | **14.54** |
| **Disjoint repeat, 15,000 jobs** | **18.67** | **14.31** | **14.42** | **14.47** | **14.43** |

**West accounted for the primary gap.** A fixed portfolio multiplier on
navigation time covered 90.1% of jobs overall and only 65.8% of the
1,292 jobs above both bottleneck thresholds. The independent stock model
raised that subgroup to 90.3% and the augmented selection reached 87.9%.
The independent agent wrote a custom two-component likelihood. Its fitted
transition centers were 0.595 for utilization and 0.454 for curb occupancy,
close to the hidden 0.58 and 0.44. On the second training sample it
estimated 0.574 and 0.439.

The augmented agent used fixed transition centers and fitted a delay
probability model around them. Its two candidates cost almost the same
in West. Their primary gap was 0.016 credit per job, much smaller than
the 0.522 difference between agents. The more accurate decision from the
independent stock recipe also held when integrating over the known delay
distribution. Its expected loss above the optimal reservation was 0.127
credit per job versus 0.686 for the augmented selection. The disjoint
repeat gave 0.108 versus 0.496. These comparisons cannot attribute the
gap to a package alone.

**Central showed a repeatable gain within the augmented agent's analysis.**
Its mboostrs Gamma location and shape fit reduced cost by 0.127 credit
per job versus its own stock Gamma regressions, and by 0.170 on the
repeat. The independent agent's custom lognormal regression had a
slight edge over both. The simulator itself was lognormal here.

**East gave a less decisive result.** Across the 31 May days the augmented
selection cost 0.058 less per job than the independent stock fit. The
paired 95% day-bootstrap interval for the difference ran from −0.238
to +0.098. On the repeat the difference was +0.085, with an interval
of −0.090 to +0.270. Both agents picked stock models for this portfolio.

## Audit and replay

Both agents correctly resolved 1,200 revised jobs, caught the duplicate
distance encoding and retained incomplete records. Complete-case deletion
would have removed every provider 6 job from the development sample.
The augmented agent used onceover to screen for keys and missingness.
The independent agent reached those findings with pandas. We did not
run a separate ablation for onceover.

Each agent used all 14 calls. Measured script execution totaled 46.8
seconds for stock and 46.3 for the augmented arm, including two failed
calls in the latter. Both submissions reproduced predictions exactly
in two fresh processes per sample. The repeat measures how the same
recipes transfer, with no second round of agent choices. The published
scripts include formatting changes and an explicit binding of the
stock mixture residual in its likelihood function. Replaying these
versions reproduced every score of the original submissions.

[Stock memo](stock/memo.md) · [Augmented memo](treatment/memo.md) · [Primary scores](primary.json) · [Repeat scores](replicate.json)

## Study design

Each assistant received 5,000 April development jobs per portfolio. The
completion ledger contains preliminary and revised measurements for 8%
of the jobs. The correct outcome comes from the last revision. Both
assistants received 14 single-threaded Python calls and access to the
same stock statistical libraries. The augmented assistant also received
onceover and mboostrs, with their installed guides. It had to profile
the inputs, fit an mboostrs candidate, and compare it with a stock
candidate under its own validation design. The other assistant provided
an independent stock analysis. Both could choose their final policy
by portfolio. [Scoring protocol](protocol.md)

The evaluation scores each submission on 8,000 new jobs per portfolio
from May. A supplemental run retrains on disjoint April data and evaluates
5,000 disjoint May jobs per portfolio. The model, audit and decision code
stay fixed across both runs. A paired comparison against the augmented
assistant's own challenger holds the analyst fixed. Feature choices and
model tuning can still differ between candidates.

## What is real and what is simulated

The source records are April and May 2026 Green Taxi trips.
Eligible rows have 0.2 to 25 recorded miles and 1 to 120 elapsed
minutes. Pickup time, provider, passenger count and zone codes come from
the source. The exercise treats origin and destination as known at
dispatch. Planned distance is a noisy version of completed distance.
That proxy and the outcome-based eligibility filter make the entire
exercise a retrospective benchmark. Operational deployment would require
a route estimate recorded before pickup and evaluation on the deployment
population. [NYC Taxi and Limousine Commission trip records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)

Navigation estimates, utilization, curb occupancy, traffic and device
signals, ledger revisions, and feed changes are simulated. The three
portfolios are disjoint random samples, with arbitrary portfolio names.

- **East** uses recorded dropoff minus pickup time as the outcome.
- **Central** uses a lognormal duration whose conditional mean depends
  on route length, traffic and weekday rush hours. Utilization changes
  the dispersion in a U shape while the conditional mean stays fixed.
- **West** has occasional large delays. Their probability increases
  sharply when high fleet utilization coincides with high curb occupancy.
  A single symmetric family can miss the resulting upper tail.

The assistants had separate contexts and work directories. They saw
the task, headers and development tables. The assignment withheld the
generating mechanisms, portfolio identities, later inputs and answer
key. Access to the assigned files was an instruction boundary.

## Reproduce

Place the two source Parquets in a directory as `trips_a.parquet`
and `trips_b.parquet` in calendar order. Use paths to empty working
directories and the versions in [the input manifest](manifest.json).

```bash
python benches/dispatch_study/prepare.py "$source" "$primary"
python benches/dispatch_study/prepare.py "$source" "$replicate" --replicate
for study in "$primary" "$replicate"; do
    for arm in stock treatment; do
        cp "benches/dispatch_study/$arm/replay.py" "benches/dispatch_study/$arm/calls.jsonl" "$study/$arm/"
        sed 's/len(records) >= 8/len(records) >= 14/' benches/blind_package_study/run_analysis.py > "$study/$arm/run_analysis.py"
    done
    python benches/dispatch_study/score.py "$study"
done
```

The scorer runs each submission twice with a 180-second limit per replay.
It checks IDs, finite outputs, and determinism. It scores the empirical
loss, subgroup coverage and mean forecast error. For Central and West
it also integrates loss against the known conditional distributions,
which removes chance variation from individual delay draws.
