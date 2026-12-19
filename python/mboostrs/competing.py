"""Competing risks: cumulative incidence and cause-specific hazard ratios.

With more than one kind of event (discharge or death, relapse or death
without relapse) the probability of a cause by a time is its cumulative
incidence, estimated by Aalen-Johansen. One minus a Kaplan-Meier curve that
treats the other causes as censoring estimates a different quantity, the
probability of the cause in a world where the others cannot happen, and it
is larger, often much larger.

:func:`cumulative_incidence` estimates the cumulative incidence of each cause
by group, with bootstrap intervals, and reports the one-minus-Kaplan-Meier
value next to it so the difference is visible.
:func:`cause_specific_cox` fits a Cox model to the hazard of one cause, with
the other causes as censoring, by maximum partial likelihood, and reports
hazard ratios with standard errors from the observed information. It is the
unpenalized fit: no boosting, so no bootstrap is needed for its uncertainty.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from statistics import NormalDist

import numpy as np

from mboostrs._frame import read_column
from mboostrs._output import export_result, output_frame
from mboostrs._validate import check_int_at_least, check_unit_interval

__all__ = ["CauseSpecificCox", "CumulativeIncidence", "cause_specific_cox",
           "cumulative_incidence"]

CIF_COLUMNS = ("group", "cause", "time", "incidence", "lower", "upper",
               "one_minus_km", "at_risk")
COX_COLUMNS = ("term", "coef", "standard_error", "hazard_ratio", "lower", "upper",
               "z", "p_value")


@dataclass(frozen=True)
class CumulativeIncidence:
    """Cumulative incidence of each cause, by group, at stated times.

    ``table`` has one row per group, cause and time: the Aalen-Johansen
    cumulative incidence with a bootstrap percentile interval, and
    ``one_minus_km``, one minus the Kaplan-Meier curve that treats the other
    causes as censoring, which overstates the incidence when the other causes
    are common. ``differences`` gives, for two groups, the difference in
    incidence of each cause at each time with its interval.
    """

    time: str
    event: str
    by: str | None
    causes: tuple
    times: tuple[float, ...]
    table: tuple[dict, ...]
    differences: tuple[dict, ...]
    level: float
    n: int
    n_boot: int
    notes: tuple[str, ...] = field(default_factory=tuple)

    def to_frame(self, output="auto"):
        """The incidence table as a frame."""
        return output_frame([dict(r) for r in self.table], output, columns=CIF_COLUMNS)

    def to_dict(self, *, include_arrays=False):
        """A JSON-safe record of the tables."""
        return export_result(self, include_arrays=include_arrays)

    def __repr__(self) -> str:
        return (f"CumulativeIncidence(causes={list(self.causes)}, "
                f"times={list(self.times)}, n={self.n})")

    def describe(self) -> str:
        """The incidence at the last time, per group and cause."""
        last = self.times[-1]
        lines = [f"Cumulative incidence by {self.time} = {last:g} (Aalen-Johansen, "
                 f"{self.level:.0%} bootstrap intervals over {self.n_boot} draws):"]
        for row in self.table:
            if row["time"] != last:
                continue
            where = "" if self.by is None else f"{self.by} = {row['group']}, "
            lines.append(
                f"{where}cause {row['cause']}: {row['incidence']:.3g} "
                f"({row['lower']:.3g} to {row['upper']:.3g}); one minus Kaplan-Meier "
                f"with the other causes censored gives {row['one_minus_km']:.3g}.")
        for row in self.differences:
            if row["time"] != last:
                continue
            lines.append(
                f"Difference in cause {row['cause']}, {row['group']} minus "
                f"{row['reference']}: {row['difference']:.3g} ({row['lower']:.3g} to "
                f"{row['upper']:.3g}).")
        lines.extend(self.notes)
        lines.append("Assumes censoring independent of the event times within each "
                     "group; the other causes are events, not censoring.")
        return "\n".join(lines)


def _aalen_johansen(t, ev, causes, grid):
    """Cumulative incidence of each cause at the times in ``grid``, and the
    one-minus-Kaplan-Meier curve of each cause with the others censored."""
    order = np.argsort(t, kind="stable")
    t, ev = t[order], ev[order]
    times, start = np.unique(t, return_index=True)
    n = t.size
    at_risk = n - start
    any_event = np.add.reduceat((ev != 0).astype(float), start)
    surv = np.cumprod(1.0 - any_event / at_risk)
    surv_before = np.r_[1.0, surv[:-1]]
    cif, km = {}, {}
    idx = np.searchsorted(times, grid, side="right") - 1
    for c in causes:
        d = np.add.reduceat((ev == c).astype(float), start)
        inc = np.cumsum(surv_before * d / at_risk)
        own = np.cumprod(1.0 - d / at_risk)
        cif[c] = np.where(idx >= 0, inc[np.maximum(idx, 0)], 0.0)
        km[c] = np.where(idx >= 0, 1.0 - own[np.maximum(idx, 0)], 0.0)
    risk = np.array([np.sum(t > g) for g in grid])
    return cif, km, risk


def cumulative_incidence(data, time, event, *, by=None, times=None, level=0.95,  # noqa: C901
                         n_boot=200, seed=0):
    """Cumulative incidence of each cause, by group (Aalen-Johansen).

    Parameters
    ----------
    data : frame with one row per subject.
    time : name of the follow-up time column.
    event : name of the event-type column: 0 for censored, and a different
        nonzero value for each cause.
    by : optional name of a grouping column (a treatment arm).
    times : times at which to report; by default the quartiles of the event
        times and the last observed time.
    level : coverage of the bootstrap percentile intervals.
    n_boot : bootstrap draws; each resamples rows within each group.
    seed : random seed of the bootstrap.

    Returns
    -------
    CumulativeIncidence
    """
    level = check_unit_interval("level", level)
    n_boot = check_int_at_least("n_boot", n_boot, 20)
    t = np.asarray(read_column(data, time).values, dtype=float)
    ev = np.asarray(read_column(data, event).values, dtype=float)
    if np.isnan(t).any() or np.isnan(ev).any():
        raise ValueError("time and event must have no missing value")
    if np.any(t < 0):
        raise ValueError("follow-up times must be non-negative")
    causes = tuple(float(c) for c in np.unique(ev) if c != 0)
    if not causes:
        raise ValueError(f"{event!r} has no event: every row is censored (0)")
    if np.any(ev != np.round(ev)):
        raise ValueError(f"{event!r} must hold whole-number codes: 0 censored, one code per cause")
    if by is None:
        groups = np.zeros(t.size)
        labels = [None]
    else:
        g_col = read_column(data, by)
        groups = g_col.values
        if np.isnan(groups).any():
            raise ValueError(f"group column {by!r} has missing values")
        labels = [g_col.label(c) for c in np.unique(groups)]
    codes = np.unique(groups)
    if times is None:
        event_times = t[ev != 0]
        grid = np.unique(np.r_[np.quantile(event_times, [0.25, 0.5, 0.75]), t.max()])
    else:
        grid = np.asarray(sorted(float(x) for x in times))
    rng = np.random.default_rng(seed)
    alpha = (1 - level) / 2
    estimates, draws = {}, {}
    table, notes = [], []
    for g, label in zip(codes, labels, strict=True):
        rows = groups == g
        tg, eg = t[rows], ev[rows]
        cif, km, risk = _aalen_johansen(tg, eg, causes, grid)
        boot = {c: np.empty((n_boot, grid.size)) for c in causes}
        for b in range(n_boot):
            pick = rng.integers(0, tg.size, tg.size)
            bc, _, _ = _aalen_johansen(tg[pick], eg[pick], causes, grid)
            for c in causes:
                boot[c][b] = bc[c]
        estimates[g], draws[g] = cif, boot
        for c in causes:
            lo, hi = np.quantile(boot[c], [alpha, 1 - alpha], axis=0)
            for j, when in enumerate(grid):
                table.append({"group": label, "cause": _code(c), "time": float(when),
                              "incidence": float(cif[c][j]), "lower": float(lo[j]),
                              "upper": float(hi[j]), "one_minus_km": float(km[c][j]),
                              "at_risk": int(risk[j])})
        if risk[-1] == 0 and grid[-1] < t.max():
            notes.append(f"no subject of group {label!r} is still at risk at the last "
                         "reported time")
    differences = []
    if len(codes) == 2:
        ref, other = codes
        for c in causes:
            diff = estimates[other][c] - estimates[ref][c]
            boot = draws[other][c] - draws[ref][c]
            lo, hi = np.quantile(boot, [alpha, 1 - alpha], axis=0)
            for j, when in enumerate(grid):
                differences.append({"cause": _code(c), "time": float(when),
                                    "group": labels[1], "reference": labels[0],
                                    "difference": float(diff[j]),
                                    "lower": float(lo[j]), "upper": float(hi[j])})
    return CumulativeIncidence(
        time=time, event=event, by=by, causes=tuple(_code(c) for c in causes),
        times=tuple(float(x) for x in grid), table=tuple(table),
        differences=tuple(differences), level=level, n=int(t.size), n_boot=n_boot,
        notes=tuple(notes))


def _code(c):
    return int(c) if float(c).is_integer() else c


@dataclass(frozen=True)
class CauseSpecificCox:
    """A Cox model of one cause's hazard, the other causes censored.

    ``table`` has one row per covariate: the log hazard ratio, its standard
    error from the observed information of the partial likelihood (Breslow
    ties), the hazard ratio with its Wald interval, and the Wald test.
    """

    time: str
    event: str
    cause: object
    covariates: tuple[str, ...]
    table: tuple[dict, ...]
    loglik: float
    n: int
    n_events: int
    level: float
    iterations: int
    notes: tuple[str, ...] = field(default_factory=tuple)

    def to_frame(self, output="auto"):
        """The coefficient table as a frame."""
        return output_frame([dict(r) for r in self.table], output, columns=COX_COLUMNS)

    def to_dict(self, *, include_arrays=False):
        """A JSON-safe record."""
        return export_result(self, include_arrays=include_arrays)

    def __repr__(self) -> str:
        return (f"CauseSpecificCox(cause={self.cause!r}, n={self.n}, "
                f"events={self.n_events}, terms={list(self.covariates)})")

    def describe(self) -> str:
        """The hazard ratios in plain text."""
        lines = [f"Cause-specific Cox model for cause {self.cause} of {self.event!r} "
                 f"({self.n_events} events in {self.n} rows; other causes censored). "
                 "Hazard ratios with partial-likelihood standard errors:"]
        for row in self.table:
            lines.append(f"{row['term']}: {row['hazard_ratio']:.4g} ({self.level:.0%} "
                         f"interval {row['lower']:.4g} to {row['upper']:.4g}), "
                         f"p = {row['p_value']:.3g}.")
        lines.append("A cause-specific hazard ratio describes the rate of this cause "
                     "among those still event-free. It does not translate into the "
                     "probability of the cause, which also depends on the other "
                     "causes: use cumulative_incidence for that.")
        lines.extend(self.notes)
        return "\n".join(lines)


def cause_specific_cox(data, time, event, covariates, *, cause=1, level=0.95,  # noqa: C901
                       max_iter=50):
    """Cox model of one cause's hazard with partial-likelihood standard errors.

    Parameters
    ----------
    data : frame with one row per subject.
    time : name of the follow-up time column.
    event : name of the event column: 0 for censored, one nonzero code per
        cause. A 0/1 column is a single cause.
    covariates : names of the numeric covariates, entered linearly.
    cause : the event code whose hazard is modelled; rows with another
        nonzero code are censored at their time.
    level : Wald interval coverage.
    max_iter : Newton iterations.

    Returns
    -------
    CauseSpecificCox
    """
    from mboostrs.gamlss import _special

    level = check_unit_interval("level", level)
    covariates = (covariates,) if isinstance(covariates, str) else tuple(covariates)
    if not covariates:
        raise ValueError("pass at least one covariate")
    t = np.asarray(read_column(data, time).values, dtype=float)
    ev = np.asarray(read_column(data, event).values, dtype=float)
    X = np.column_stack([np.asarray(read_column(data, c).values, dtype=float)
                         for c in covariates])
    if np.isnan(t).any() or np.isnan(ev).any() or np.isnan(X).any():
        raise ValueError("time, event and covariates must have no missing value")
    d = (ev == float(cause)).astype(float)
    if d.sum() == 0:
        raise ValueError(f"no row of {event!r} has the cause {cause!r}")
    order = np.argsort(-t, kind="stable")
    t, d, X = t[order], d[order], X[order]
    mean = X.mean(axis=0)
    Xc = X - mean
    # Rows sorted by decreasing time: the risk set of a row is every row up to
    # and including the last row with the same time.
    last_of_time = np.searchsorted(-t, -t, side="right") - 1
    p = Xc.shape[1]
    beta = np.zeros(p)
    loglik_old = -np.inf
    notes = []
    iterations = 0
    for _ in range(max_iter):
        iterations += 1
        eta = Xc @ beta
        shift = eta.max()
        w = np.exp(eta - shift)
        s0 = np.cumsum(w)[last_of_time]
        s1 = np.cumsum(w[:, None] * Xc, axis=0)[last_of_time]
        s2 = np.cumsum(w[:, None, None] * (Xc[:, :, None] * Xc[:, None, :]),
                       axis=0)[last_of_time]
        events = d == 1
        loglik = float(np.sum(eta[events] - shift - np.log(s0[events])))
        mean_x = s1[events] / s0[events, None]
        grad = np.sum(Xc[events] - mean_x, axis=0)
        info = np.sum(s2[events] / s0[events, None, None]
                      - mean_x[:, :, None] * mean_x[:, None, :], axis=0)
        try:
            step = np.linalg.solve(info, grad)
        except np.linalg.LinAlgError as exc:
            raise ValueError("the information matrix is singular: a covariate is "
                             "constant or collinear among the events") from exc
        beta = beta + step
        if abs(loglik - loglik_old) < 1e-10 and np.max(np.abs(step)) < 1e-8:
            break
        loglik_old = loglik
    else:
        notes.append(f"Newton did not converge in {max_iter} iterations")
    cov = np.linalg.inv(info)
    z_crit = NormalDist().inv_cdf(0.5 + level / 2.0)
    table = []
    for i, name in enumerate(covariates):
        se = float(math.sqrt(cov[i, i]))
        zval = float(beta[i] / se)
        pval = float(_special("gamma_q", 0.5, zval * zval / 2.0))
        table.append({"term": name, "coef": float(beta[i]), "standard_error": se,
                      "hazard_ratio": float(np.exp(beta[i])),
                      "lower": float(np.exp(beta[i] - z_crit * se)),
                      "upper": float(np.exp(beta[i] + z_crit * se)),
                      "z": zval, "p_value": pval})
    return CauseSpecificCox(
        time=time, event=event, cause=_code(float(cause)), covariates=covariates,
        table=tuple(table), loglik=loglik, n=int(t.size), n_events=int(d.sum()),
        level=level, iterations=iterations, notes=tuple(notes))
