# `ScoreAudit`

Defined in `mboostrs.score_audit`; exported as `mboostrs.results.ScoreAudit`.


*Class*

```python
ScoreAudit(
    outcome: str,
    score: str,
    by: str | None,
    n: int,
    prevalence: float,
    cutoff: float | None,
    fp_cost: float | None,
    fn_cost: float | None,
    groups: tuple[dict, ...],
    calibration: tuple[dict, ...],
    costs: tuple[dict, ...],
    recalibrated: numpy.ndarray,
    folds: int = 5,
    notes: tuple[str, ...] = ()
) -> None
```

Calibration, recalibration and cost-based thresholds of a given score.

`groups` has one row per group (one row in all when `by` is None):
prevalence, mean score and their ratio, the calibration intercept and
slope (a logistic regression of the outcome on the score's log-odds; 0
and 1 for a calibrated score), the Brier score before and after the
out-of-fold recalibration, and the raw score at which the recalibrated
probability crosses `cutoff`. `calibration` bins each group's rows
by score into equal-count bins with the observed rate and its Wilson
interval. `costs` compares alert policies on expected cost, every one
of them scored out of fold. `recalibrated` holds the out-of-fold
recalibrated probability of each row.

Source: [`python/mboostrs/score_audit.py` lines 43-132](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/score_audit.py#L43-L132)

## Members

| Member | Kind | Summary |
|---|---|---|
| `to_frame` | Method | ``"groups"``, ``"calibration"`` or ``"costs"`` as a frame. |
| `to_dict` | Method | A JSON-safe record; the per-row recalibrated scores on request. |
| `best_policy` | Method | The cost row with the lowest expected cost, or None without costs. |
| `describe` | Method | What the audit found, in plain text. |

(scoreaudit-to_frame)=
## `ScoreAudit.to_frame`

*Method* of `ScoreAudit`

```python
ScoreAudit.to_frame(what='groups', output='auto')
```

`"groups"`, `"calibration"` or `"costs"` as a frame.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/score_audit.py` lines 74-82](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/score_audit.py#L74-L82)

(scoreaudit-to_dict)=
## `ScoreAudit.to_dict`

*Method* of `ScoreAudit`

```python
ScoreAudit.to_dict(*, include_arrays=False)
```

A JSON-safe record; the per-row recalibrated scores on request.

Source: [`python/mboostrs/score_audit.py` lines 84-87](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/score_audit.py#L84-L87)

(scoreaudit-best_policy)=
## `ScoreAudit.best_policy`

*Method* of `ScoreAudit`

```python
ScoreAudit.best_policy()
```

The cost row with the lowest expected cost, or None without costs.

Source: [`python/mboostrs/score_audit.py` lines 89-93](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/score_audit.py#L89-L93)

(scoreaudit-describe)=
## `ScoreAudit.describe`

*Method* of `ScoreAudit`

```python
ScoreAudit.describe() -> str
```

What the audit found, in plain text.

Source: [`python/mboostrs/score_audit.py` lines 101-132](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/score_audit.py#L101-L132)
