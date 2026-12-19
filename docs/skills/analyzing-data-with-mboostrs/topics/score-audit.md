# Auditing a probability score from another system

For a score that no mboostrs model produced (a vendor's fraud score, a risk
score from another team) and an observed 0/1 outcome. The questions are
whether the score is calibrated, overall and within groups, what a
recalibration changes, and where an alert threshold should sit when a missed
positive and a false alarm cost different amounts. No model needs fitting.

## score_audit

`mb.score_audit(data, outcome, score, by=None, fp_cost=None, fn_cost=None)`
returns a `ScoreAudit`:

- `to_frame("groups")`: per group, the prevalence, the mean score and their
  ratio (above 1 the score over-predicts), the calibration intercept and
  slope (a logistic regression of the outcome on the score's log-odds; 0 and
  1 for a calibrated score), and the Brier score before and after
  recalibration.
- `to_frame("calibration")`: equal-count score bins per group with the
  observed rate and its Wilson interval.
- `recalibrated`: each row's probability after a logistic recalibration on
  the log-odds, fitted within its group and predicted out of fold.
- With `fp_cost` and `fn_cost`: `cutoff = fp / (fp + fn)`, the calibrated
  probability above which an alert costs less than no alert, and per group
  `raw_threshold`, the raw score at which the recalibrated probability
  reaches it. `to_frame("costs")` compares alerting on no row, on every row,
  at a raw score of 0.5, at the cheapest raw threshold per group, and at the
  cutoff on the recalibrated probability. Every policy that uses a fitted
  recalibration or a chosen threshold is scored on rows the choice did not
  see. `audit.best_policy()` names the cheapest.

`describe()` states the findings in sentences. A group whose score runs high
gets a higher raw threshold: the same raw score means a lower probability
there.

`mb.calibration_frame(observed=y, predicted=p)` gives the binned observed and
predicted means for any prediction, without the groups and costs.

```python
import numpy as np
import mboostrs as mb

rng = np.random.default_rng(7)
n = 20000
b = rng.random(n) < 0.35
risk = rng.normal(0, 1, n) + np.where(b, 0.25, 0)
fraud = (rng.random(n) < 1 / (1 + np.exp(4.6 - 1.5 * risk))).astype(int)
score = 1 / (1 + np.exp(4.6 - 1.5 * risk - np.where(b, 1.1, 0)))
data = {"channel": np.where(b, "B", "A"), "score": score, "fraud": fraud}

audit = mb.score_audit(data, "fraud", "score", by="channel",
                       fp_cost=10, fn_cost=400)
print(audit.describe())
print(audit.to_frame("costs"))
```
