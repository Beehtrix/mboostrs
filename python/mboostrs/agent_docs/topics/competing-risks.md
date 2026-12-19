# Competing risks

With more than one kind of event (discharge or death in hospital, relapse or
death before relapse), the probability that a cause has happened by a time
is its cumulative incidence. One minus a Kaplan-Meier curve that treats the
other causes as censoring estimates something else: the probability of the
cause if the others could not happen. It is larger, and with common
competing events much larger. On a simulated ward where half the patients
are discharged within 30 days, one minus Kaplan-Meier gave 43% for death by
day 30 in both arms; the cumulative incidence was 24% and 16%.

## cumulative_incidence

`mb.cumulative_incidence(data, time, event, by=None, times=None)` takes an
event column coded 0 for censored and one nonzero code per cause. It returns
the Aalen-Johansen cumulative incidence of each cause, by group, at `times`
(default: the quartiles of the event times and the last time), with
bootstrap percentile intervals (`n_boot`, resampling rows within groups).
Each row also carries `one_minus_km` and `at_risk`. With two groups,
`differences` gives the difference in incidence of each cause with its
interval. It assumes censoring independent of the event times within each
group.

## cause_specific_cox

`mb.cause_specific_cox(data, time, event, covariates, cause=1)` fits an
unpenalized Cox model to the hazard of one cause, the other causes censored
at their time, and reports hazard ratios with standard errors from the
partial likelihood (Breslow ties). It takes one fit, where the bootstrap
`confint` of a boosted `CoxPH` model takes `B * (B_mstop + 1)` fits. A
cause-specific hazard ratio is a rate among those still event-free; a
treatment can leave the hazard of death unchanged and still lower the
probability of dying in hospital, by discharging patients sooner. Report the
cumulative incidence for the probability.

```python
import numpy as np
import mboostrs as mb

rng = np.random.default_rng(7)
n = 3000
treated = rng.integers(0, 2, n)
death = rng.exponential(50, n)
discharge = rng.exponential(1 / np.where(treated == 1, 0.10, 0.05))
days = np.minimum(np.minimum(death, discharge), 30.0)
event = np.where(days == 30.0, 0, np.where(death < discharge, 1, 2))
data = {"treated": treated.astype(float), "days": days, "event": event}

cif = mb.cumulative_incidence(data, "days", "event", by="treated", times=(30,),
                              n_boot=100)
print(cif.describe())
hr = mb.cause_specific_cox(data, "days", "event", ["treated"], cause=1)
print(hr.to_frame())
```

## Treatment that starts after time zero

When treatment begins some days after time zero, only subjects still
followed on their start day can be treated, so an ever-treated indicator
credits the time before the start to treatment and makes it look protective
whatever its effect (immortal time bias). `causal_trap_report` reads a
positive column filled only for treated rows as the start time. When a
follow-up column shows that no treated row leaves before its start while
control rows do, the blocking finding is `immortal_time`, with the
pre-treatment person-time counted; without such a column it is the advisory
`treatment_starts_late`. Compare the arms at a landmark (treated by time L
against not yet treated, among rows still followed at L), or enter treatment
as a time-varying covariate with `Surv(start, stop, status)` rows, as below.

## Time-varying covariates and late entry

When a covariate changes during follow-up (a treatment that starts on day 5),
give each subject one row per interval and fit
`mb.glmboost("Surv(start, stop, status) ~ ...", data, family=mb.CoxPH())`, or
the same formula with `gamboost`. A row is at risk at an event time `t` when
`start < t <= stop`; every row but a subject's last has status 0. The same
form handles late entry. Coefficients, linear predictors, martingale
residuals and `cvrisk` work as for `Surv(time, status)`; `survfit` and
`survival_at` refuse, because a subject's covariates differ between its rows.
`Surv(stop, status)` on such rows treats each row as at risk from time zero,
which biases the time-varying effect, and the fit warns when a column looks
like the entry time.
