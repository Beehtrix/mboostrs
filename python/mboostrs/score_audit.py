"""Auditing a probability score that some other system produced.

:func:`score_audit` takes an outcome column and a score column (a vendor's
fraud score, a risk score from another team) and answers the questions an
auditor asks of it: is it calibrated, overall and within each group; what
does a recalibration change; and, given the cost of a missed positive and of
a false alarm, where should the alert threshold sit and what does each policy
cost. No mboostrs model is fitted: the score is taken as given.

Recalibration is logistic on the score's log-odds, fitted within each group
(Platt scaling with an intercept and a slope). Every number that depends on
a recalibration or a chosen threshold is computed out of fold, so the
expected costs are not flattered by fitting and scoring on the same rows.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from mboostrs._frame import read_column
from mboostrs._output import export_result, output_frame
from mboostrs._validate import check_int_at_least

__all__ = ["ScoreAudit", "score_audit"]


#: Scores are held this far inside (0, 1) before taking log-odds.
_EPS = 1e-6

GROUP_COLUMNS = ("group", "n", "positives", "prevalence", "mean_score",
                 "score_to_prevalence", "calibration_intercept",
                 "calibration_slope", "brier", "brier_recalibrated",
                 "raw_threshold")
CALIBRATION_COLUMNS = ("group", "bin", "n", "score_min", "score_max",
                       "mean_score", "observed", "lower", "upper")
COST_COLUMNS = ("policy", "cost_per_row", "cost_per_1000", "alert_rate",
                "false_negatives", "false_positives")


@dataclass(frozen=True)
class ScoreAudit:
    """Calibration, recalibration and cost-based thresholds of a given score.

    ``groups`` has one row per group (one row in all when ``by`` is None):
    prevalence, mean score and their ratio, the calibration intercept and
    slope (a logistic regression of the outcome on the score's log-odds; 0
    and 1 for a calibrated score), the Brier score before and after the
    out-of-fold recalibration, and the raw score at which the recalibrated
    probability crosses ``cutoff``. ``calibration`` bins each group's rows
    by score into equal-count bins with the observed rate and its Wilson
    interval. ``costs`` compares alert policies on expected cost, every one
    of them scored out of fold. ``recalibrated`` holds the out-of-fold
    recalibrated probability of each row.
    """

    outcome: str
    score: str
    by: str | None
    n: int
    prevalence: float
    cutoff: float | None
    fp_cost: float | None
    fn_cost: float | None
    groups: tuple[dict, ...]
    calibration: tuple[dict, ...]
    costs: tuple[dict, ...]
    recalibrated: np.ndarray = field(repr=False)
    folds: int = 5
    notes: tuple[str, ...] = ()

    def to_frame(self, what="groups", output="auto"):
        """``"groups"``, ``"calibration"`` or ``"costs"`` as a frame."""
        tables = {"groups": (self.groups, GROUP_COLUMNS),
                  "calibration": (self.calibration, CALIBRATION_COLUMNS),
                  "costs": (self.costs, COST_COLUMNS)}
        if what not in tables:
            raise ValueError(f"what must be one of {sorted(tables)}, got {what!r}")
        rows, columns = tables[what]
        return output_frame([dict(r) for r in rows], output, columns=columns)

    def to_dict(self, *, include_arrays=False):
        """A JSON-safe record; the per-row recalibrated scores on request."""
        return export_result(self, include_arrays=include_arrays,
                             arrays=("recalibrated",))

    def best_policy(self):
        """The cost row with the lowest expected cost, or None without costs."""
        if not self.costs:
            return None
        return min(self.costs, key=lambda row: row["cost_per_row"])

    def __repr__(self) -> str:
        best = self.best_policy()
        tail = "" if best is None else f", best={best['policy']!r}"
        return (f"ScoreAudit(score={self.score!r}, n={self.n}, "
                f"groups={len(self.groups)}{tail})")

    def describe(self) -> str:
        """What the audit found, in plain text."""
        lines = [f"Audit of {self.score!r} against {self.outcome!r}: {self.n} rows, "
                 f"prevalence {self.prevalence:.3g}."]
        for g in self.groups:
            label = "all rows" if self.by is None else f"{self.by} = {g['group']}"
            verdict = ("over-predicts" if g["score_to_prevalence"] > 1.2 else
                       "under-predicts" if g["score_to_prevalence"] < 1 / 1.2 else
                       "is close to the observed rate on average")
            lines.append(
                f"{label}: mean score {g['mean_score']:.3g} against prevalence "
                f"{g['prevalence']:.3g} (ratio {g['score_to_prevalence']:.2f}), so the "
                f"score {verdict}; calibration intercept "
                f"{g['calibration_intercept']:.2f}, slope {g['calibration_slope']:.2f}; "
                f"Brier {g['brier']:.4g}, {g['brier_recalibrated']:.4g} after "
                "recalibration.")
        if self.cutoff is not None:
            lines.append(
                f"With a missed positive costing {self.fn_cost:g} and a false alarm "
                f"{self.fp_cost:g}, alert when the calibrated probability is at least "
                f"{self.cutoff:.4g} (= fp / (fp + fn)).")
            for g in self.groups:
                if g["raw_threshold"] is not None:
                    label = "" if self.by is None else f" in {self.by} = {g['group']}"
                    lines.append(f"That is a raw score of {g['raw_threshold']:.4g}{label}.")
            best = self.best_policy()
            costs = "; ".join(f"{row['policy']} {row['cost_per_1000']:.4g}"
                              for row in self.costs)
            lines.append(f"Expected cost per 1,000 rows, out of fold: {costs}. Lowest: "
                         f"{best['policy']}.")
        lines.extend(self.notes)
        return "\n".join(lines)


def _logit(p):
    p = np.clip(p, _EPS, 1 - _EPS)
    return np.log(p / (1 - p))


def _expit(z):
    return 1.0 / (1.0 + np.exp(-z))


def _logistic(x, y, iterations=50):
    """Intercept and slope of a logistic regression of 0/1 ``y`` on ``x``.

    Newton's method with a tiny ridge on the slope, so separable data give a
    large slope instead of an error.
    """
    X = np.column_stack([np.ones_like(x), x])
    beta = np.zeros(2)
    ridge = np.diag([0.0, 1e-6])
    for _ in range(iterations):
        p = _expit(X @ beta)
        w = np.maximum(p * (1 - p), 1e-12)
        grad = X.T @ (y - p) - ridge @ beta
        hess = (X * w[:, None]).T @ X + ridge
        step = np.linalg.solve(hess, grad)
        beta = beta + step
        if np.max(np.abs(step)) < 1e-10:
            break
    return float(beta[0]), float(beta[1])


def _wilson(k, n, z=1.959963984540054):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def _stratified_folds(y, groups, k, seed):
    """A fold label per row, balancing groups and outcomes across folds."""
    rng = np.random.default_rng(seed)
    fold = np.empty(y.size, dtype=np.int64)
    for g in np.unique(groups):
        for v in (0.0, 1.0):
            rows = np.flatnonzero((groups == g) & (y == v))
            rng.shuffle(rows)
            fold[rows] = (np.arange(rows.size) + rng.integers(k)) % k
    return fold


def _cost(y, alert, fp_cost, fn_cost):
    fn = int(np.sum((y == 1) & ~alert))
    fp = int(np.sum((y == 0) & alert))
    per_row = (fn_cost * fn + fp_cost * fp) / y.size
    return {"cost_per_row": per_row, "cost_per_1000": 1000.0 * per_row,
            "alert_rate": float(alert.mean()), "false_negatives": fn,
            "false_positives": fp}


def _best_raw_threshold(y, s, fp_cost, fn_cost):
    """The raw score threshold with the lowest empirical cost on these rows."""
    order = np.argsort(-s, kind="stable")
    ys = y[order]
    # Alerting the top k rows: k = 0 .. n.
    tp = np.r_[0, np.cumsum(ys)]
    fp = np.r_[0, np.cumsum(1 - ys)]
    fn = ys.sum() - tp
    cost = fn_cost * fn + fp_cost * fp
    k = int(np.argmin(cost))
    if k == 0:
        return np.inf
    if k == ys.size:
        return -np.inf
    return float((s[order][k - 1] + s[order][k]) / 2.0)


def score_audit(data, outcome, score, *, by=None, fp_cost=None, fn_cost=None,  # noqa: C901
                bins=10, folds=5, seed=0):
    """Audit an external probability score: calibration, recalibration, costs.

    Parameters
    ----------
    data : frame with the outcome and the score.
    outcome : name of a 0/1 outcome column.
    score : name of the score column, a probability in [0, 1].
    by : optional name of a grouping column (a channel, a region). Calibration
        is reported and the recalibration fitted within each group.
    fp_cost, fn_cost : cost of a false alarm and of a missed positive. With
        both, the result compares alert policies on expected cost.
    bins : equal-count score bins per group in the calibration table.
    folds : folds for the out-of-fold recalibration and threshold choice.
    seed : seed of the fold assignment.

    Returns
    -------
    ScoreAudit
        ``groups`` (prevalence, mean score, calibration intercept and slope,
        Brier before and after recalibration, the raw threshold),
        ``calibration`` (binned observed rates with Wilson intervals),
        ``costs`` (policies scored out of fold) and the per-row
        ``recalibrated`` probabilities.

    Notes
    -----
    With a calibrated probability ``p``, alerting costs ``fp_cost * (1 - p)``
    in expectation and not alerting costs ``fn_cost * p``, so the cost-optimal
    rule alerts when ``p >= fp_cost / (fp_cost + fn_cost)``. The audit applies
    that cutoff to the recalibrated probabilities. The policies compared are:
    alert on no row, alert on every row, alert when the raw score is at least
    0.5, alert at the raw-score threshold with the lowest cost on the training
    folds (one threshold per group), and alert at the cutoff on the
    recalibrated probability. Each is scored on rows its choices did not see.
    """
    y_col = read_column(data, outcome)
    s_col = read_column(data, score)
    y = y_col.values.astype(float)
    s = s_col.values.astype(float)
    if np.isnan(y).any() or np.isnan(s).any():
        raise ValueError("score_audit needs the outcome and the score on every row; "
                         "drop the rows with a missing value first")
    if not set(np.unique(y).tolist()) <= {0.0, 1.0}:
        raise ValueError(f"outcome {outcome!r} must be 0/1")
    if np.any((s < 0) | (s > 1)):
        raise ValueError(f"score {score!r} must be a probability in [0, 1]")
    if (fp_cost is None) != (fn_cost is None):
        raise ValueError("pass both fp_cost and fn_cost, or neither")
    if fp_cost is not None and (fp_cost <= 0 or fn_cost <= 0):
        raise ValueError("fp_cost and fn_cost must be positive")
    bins = check_int_at_least("bins", bins, 1)
    folds = check_int_at_least("folds", folds, 2)
    n = y.size
    if by is None:
        groups = np.zeros(n)
        labels = ["all"]
    else:
        g_col = read_column(data, by)
        groups = g_col.values
        if np.isnan(groups).any():
            raise ValueError(f"group column {by!r} has missing values")
        codes = np.unique(groups)
        labels = [g_col.label(c) for c in codes]
    codes = np.unique(groups)
    z = _logit(s)
    notes = []
    fold = _stratified_folds(y, groups, folds, seed)
    recal = np.empty(n)
    for k in range(folds):
        test = fold == k
        for g in codes:
            train = (fold != k) & (groups == g)
            rows = test & (groups == g)
            if not rows.any():
                continue
            yt = y[train]
            if yt.size == 0 or yt.min() == yt.max():
                recal[rows] = yt.mean() if yt.size else s[rows]
                continue
            a, b = _logistic(z[train], yt)
            recal[rows] = _expit(a + b * z[rows])
    cutoff = None if fp_cost is None else fp_cost / (fp_cost + fn_cost)

    group_rows, calibration = [], []
    for g, label in zip(codes, labels, strict=True):
        rows = groups == g
        yg, sg = y[rows], s[rows]
        positives = int(yg.sum())
        prevalence = float(yg.mean())
        if 0 < positives < yg.size:
            a, b = _logistic(z[rows], yg)
        else:
            a, b = float("nan"), float("nan")
            notes.append(f"group {label!r} has a single outcome value; its calibration "
                         "intercept and slope are undefined")
        raw_threshold = None
        if cutoff is not None and np.isfinite(b) and b > 0:
            raw_threshold = float(_expit((float(_logit(cutoff)) - a) / b))
        group_rows.append({
            "group": label, "n": int(rows.sum()), "positives": positives,
            "prevalence": prevalence, "mean_score": float(sg.mean()),
            "score_to_prevalence": (float(sg.mean()) / prevalence if prevalence > 0
                                    else float("inf")),
            "calibration_intercept": a, "calibration_slope": b,
            "brier": float(np.mean((sg - yg) ** 2)),
            "brier_recalibrated": float(np.mean((recal[rows] - yg) ** 2)),
            "raw_threshold": raw_threshold})
        order = np.argsort(sg, kind="stable")
        for b_index, index in enumerate(np.array_split(order, min(bins, order.size)), start=1):
            if index.size == 0:
                continue
            k = int(yg[index].sum())
            lo, hi = _wilson(k, index.size)
            calibration.append({
                "group": label, "bin": b_index, "n": int(index.size),
                "score_min": float(sg[index].min()), "score_max": float(sg[index].max()),
                "mean_score": float(sg[index].mean()), "observed": k / index.size,
                "lower": lo, "upper": hi})

    costs = []
    if cutoff is not None:
        raw_best = np.zeros(n, dtype=bool)
        for k in range(folds):
            test = fold == k
            for g in codes:
                train = (fold != k) & (groups == g)
                rows = test & (groups == g)
                if not rows.any():
                    continue
                threshold = _best_raw_threshold(y[train], s[train], fp_cost, fn_cost)
                raw_best[rows] = s[rows] >= threshold
        policies = (("alert none", np.zeros(n, dtype=bool)),
                    ("alert all", np.ones(n, dtype=bool)),
                    ("raw score >= 0.5", s >= 0.5),
                    ("raw score, cost-optimal threshold per group" if by is not None
                     else "raw score, cost-optimal threshold", raw_best),
                    (f"recalibrated >= {cutoff:.4g}", recal >= cutoff))
        costs = [{"policy": name, **_cost(y, alert, fp_cost, fn_cost)}
                 for name, alert in policies]
    recal.setflags(write=False)
    return ScoreAudit(
        outcome=outcome, score=score, by=by, n=n, prevalence=float(y.mean()),
        cutoff=cutoff, fp_cost=None if fp_cost is None else float(fp_cost),
        fn_cost=None if fn_cost is None else float(fn_cost),
        groups=tuple(group_rows), calibration=tuple(calibration),
        costs=tuple(costs), recalibrated=recal, folds=folds, notes=tuple(notes))
