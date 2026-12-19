"""Interrupted time series: segmented regression and the smooth-over-time trap.

Two things live here. :func:`its` fits the standard segmented regression for
one series interrupted at a known time: a straight pre-intervention trend, a
change in level and a change in slope at the interruption, optional Fourier
seasonality and linear covariates. It reports the level change, the slope
change and the effect at stated horizons with standard errors that allow
autocorrelated errors, and it reports the residual autocorrelation that
remains.

:func:`warn_smooth_absorbs_intervention` is the formula-level check that
``gam`` and ``gamboost`` run. A smooth over the time axis next to a step or a
ramp on the same axis lets the smooth bend through the interruption and take
the effect the step and ramp were written to measure. The check reads the
data, not the column names: a term is a step in ``x`` when its column takes
two values that change once as ``x`` increases, and a ramp when it is zero up
to a point and linear in ``x`` after it.
"""

from __future__ import annotations

import math
import re
import warnings
from dataclasses import dataclass, field

import numpy as np

from mboostrs._frame import read_column
from mboostrs._output import export_result, output_frame
from mboostrs._validate import check_int_at_least, check_unit_interval

__all__ = ["ITSResult", "InterventionAbsorptionWarning", "its",
           "warn_smooth_absorbs_intervention"]


class InterventionAbsorptionWarning(UserWarning):
    """A smooth over a time axis shares the model with a step or ramp on it."""


# ---------------------------------------------------------------------------
# The formula-level check
# ---------------------------------------------------------------------------

#: Learners whose single argument is fitted as a flexible curve.
_SMOOTH = re.compile(r"^\s*(bbs|bmono)\(")

#: Relative tolerance of the ramp's straight-line fit after its kink.
_RAMP_TOL = 1e-6


def _numeric(data, name):
    """The column as floats, or None when it is absent or not numeric."""
    try:
        column = read_column(data, name)
    except (KeyError, TypeError, ValueError):
        return None
    if column.kind not in ("numeric", "boolean", "datetime") or column.n_missing:
        return None
    return column.values


def _step_at(x, c):
    """The change point when ``c`` is a step in ``x``, else None.

    A step takes exactly two values, and sorted by ``x`` it changes value
    once, with at least two rows on each side.
    """
    if np.unique(c).size != 2:
        return None
    order = np.argsort(x, kind="stable")
    cs, xs = c[order], x[order]
    changes = np.flatnonzero(cs[1:] != cs[:-1])
    if changes.size != 1:
        return None
    k = int(changes[0])
    if k + 1 < 2 or cs.size - k - 1 < 2 or xs[k] == xs[k + 1]:
        return None
    return float(xs[k + 1])


def _ramp_at(x, c):
    """The kink when ``c`` is zero up to a point and linear in ``x`` after it.

    A column that is linear in ``x`` everywhere is not a ramp, and neither is
    one that has fewer than two rows on either side of the kink.
    """
    order = np.argsort(x, kind="stable")
    xs, cs = x[order], c[order]
    base = cs[0]
    off = np.flatnonzero(cs != base)
    if off.size < 2 or off[0] < 2:
        return None
    first = int(off[0])
    if np.any(cs[first:] == base):
        return None
    xr, cr = xs[first:], cs[first:] - base
    if np.ptp(xr) == 0:
        return None
    slope, intercept = np.polyfit(xr, cr, 1)
    fitted = slope * xr + intercept
    scale = max(float(np.max(np.abs(cr))), 1e-12)
    if np.max(np.abs(fitted - cr)) > _RAMP_TOL * scale * 1e3 or slope == 0:
        return None
    return float(xs[first])


def _single_column(term):
    """The column a one-argument learner term reads, or None."""
    from mboostrs.formula import term_variables

    if "%" in term or "by=" in term.replace(" ", ""):
        return None
    try:
        variables = term_variables(term)
    except (ValueError, TypeError):
        return None
    if variables is None or len(variables) != 1:
        return None
    return variables[0]


def _rhs_terms(formula):
    """The right-hand-side terms of a formula, or the terms as given."""
    from mboostrs._names import partition_tilde, split_top_level

    if not isinstance(formula, str):
        return [str(t).strip() for t in formula]
    lhs, tilde, rhs = partition_tilde(formula)
    rhs = rhs if tilde else lhs
    return [piece.strip() for _, piece in split_top_level(rhs, "+") if piece.strip()]


def intervention_terms(terms, data):
    """Each smooth over an axis with the step and ramp terms on that axis.

    Returns a list of ``(smooth_term, axis, [(term, kind, at), ...])``, one
    entry per smooth that has at least one step or ramp beside it. `terms`
    are the formula's right-hand-side terms as written.
    """
    terms = list(terms)
    columns = {}
    for term in terms:
        name = _single_column(term)
        if name is not None:
            columns[term] = name
    found = []
    for term in terms:
        if not _SMOOTH.match(term) or term not in columns:
            continue
        axis = columns[term]
        x = _numeric(data, axis)
        if x is None or np.unique(x).size < 6:
            continue
        derived = []
        for other in terms:
            if other == term or other not in columns or columns[other] == axis:
                continue
            c = _numeric(data, columns[other])
            if c is None:
                continue
            at = _step_at(x, c)
            if at is not None:
                derived.append((other, "step", at))
                continue
            at = _ramp_at(x, c)
            if at is not None:
                derived.append((other, "ramp", at))
        if derived:
            found.append((term, axis, derived))
    return found


def warn_smooth_absorbs_intervention(terms, data):
    """Warn when a smooth over a column sits beside a step or ramp in it.

    The smooth can bend through the change point and take the jump or the
    change in slope, so the step's and ramp's coefficients can be near zero
    whatever the intervention did. Returns the smooth terms warned about.
    """
    from mboostrs.interactions import _caller_stacklevel

    warned = []
    for smooth, axis, derived in intervention_terms(_rhs_terms(terms), data):
        listed = ", ".join(f"{t} (a {kind} at {axis} = {at:g})" for t, kind, at in derived)
        warnings.warn(
            f"{smooth} is a smooth over {axis}, and {listed} change with {axis} "
            "too. The smooth can bend through the change point and absorb the "
            "intervention's jump or change in slope, so their coefficients do "
            f"not measure it. For an interrupted series use "
            f"mb.causal.its(data, outcome, {axis!r}, start=...), which fits a "
            "straight pre-intervention trend with seasonal terms and "
            "autocorrelation-robust errors; or replace the smooth with a "
            f"linear trend in {axis}.",
            InterventionAbsorptionWarning, stacklevel=_caller_stacklevel())
        warned.append(smooth)
    return warned


# ---------------------------------------------------------------------------
# The segmented regression
# ---------------------------------------------------------------------------

_ITS_ASSUMPTIONS = (
    "the pre-intervention trend, with its seasonal terms, would have "
    "continued without the intervention",
    "the intervention starts at the stated time, with no anticipation before it",
    "nothing else that changes the outcome starts at the same time",
    "the effect is a change in level and a change in slope; any other shape "
    "is averaged into those two numbers",
)

HORIZON_COLUMNS = ("horizon", "time", "estimate", "standard_error", "lower", "upper",
                   "observed_after")


@dataclass(frozen=True)
class ITSResult:
    """Segmented regression of an interrupted series.

    ``level_change`` is the jump at the interruption: the post-intervention
    line minus the pre-intervention line, at the last pre-intervention time.
    ``slope_change`` is the change in slope per unit of ``time``. ``effects``
    gives the effect at each horizon, ``level_change + slope_change * h``,
    where ``h`` is the time since the last pre-intervention time. Standard
    errors come from ``errors``: ``"ar1"`` (generalized least squares with
    AR(1) errors, the autocorrelation chosen by REML) or ``"hac"``
    (Newey-West).
    """

    level_change: dict
    slope_change: dict
    effects: tuple[dict, ...]
    coefficients: dict
    level: float
    outcome: str
    time: str
    start: float
    errors: str
    diagnostics: dict
    assumptions: tuple[str, ...] = _ITS_ASSUMPTIONS
    notes: tuple[str, ...] = field(default_factory=tuple)

    def to_frame(self, output="auto"):
        """The effect at each horizon, one row per horizon."""
        return output_frame([dict(r) for r in self.effects], output,
                            columns=HORIZON_COLUMNS)

    def to_dict(self, *, include_arrays=False):
        """A JSON-safe record of the estimates and diagnostics."""
        return export_result(self, include_arrays=include_arrays)

    def __repr__(self) -> str:
        lc, sc = self.level_change, self.slope_change
        return (f"ITSResult(level_change={lc['estimate']:.4g} (se {lc['standard_error']:.3g}), "
                f"slope_change={sc['estimate']:.4g} (se {sc['standard_error']:.3g}), "
                f"errors={self.errors!r})")

    def describe(self) -> str:
        """The estimates, their uncertainty and what they rest on."""
        d = self.diagnostics
        lc, sc = self.level_change, self.slope_change
        lines = [
            f"Interrupted series of {self.outcome!r} over {self.time!r}, "
            f"intervention from {self.time} = {self.start:g}: "
            f"{d['n_pre']} periods before, {d['n_post']} after.",
            f"Level change {lc['estimate']:.4g} ({self.level:.0%} interval "
            f"{lc['lower']:.4g} to {lc['upper']:.4g}); slope change "
            f"{sc['estimate']:.4g} per unit of {self.time} ({sc['lower']:.4g} to "
            f"{sc['upper']:.4g}).",
        ]
        for row in self.effects:
            beyond = "" if row["observed_after"] else " (beyond the observed data)"
            lines.append(
                f"Effect {row['horizon']:g} after the last pre-intervention time: "
                f"{row['estimate']:.4g} ({row['lower']:.4g} to {row['upper']:.4g})"
                f"{beyond}.")
        errors = (f"AR(1) generalized least squares, rho {d['rho']:.2f} by REML"
                  if self.errors == "ar1" else f"Newey-West with {d['lags']} lags")
        lines.append(
            f"Standard errors: {errors}. Residual lag-1 autocorrelation "
            f"{d['residual_acf1']:.2f}; Ljung-Box p = {d['ljung_box_p']:.3g} over "
            f"{d['ljung_box_lags']} lags" + (
                ", so autocorrelation remains that the errors model may not capture."
                if d["ljung_box_p"] < 0.05 else "."))
        lines.extend(self.notes)
        lines.append("Assumes: " + "; ".join(self.assumptions) + ".")
        return "\n".join(lines)


def _hac_cov(X, u, lags):
    """Newey-West covariance of OLS coefficients with Bartlett weights."""
    n, k = X.shape
    bread = np.linalg.pinv(X.T @ X)
    score = X * u[:, None]
    meat = score.T @ score
    for lag in range(1, lags + 1):
        w = 1.0 - lag / (lags + 1.0)
        gamma = score[lag:].T @ score[:-lag]
        meat += w * (gamma + gamma.T)
    return bread @ meat @ bread * n / max(n - k, 1)


def _ar1_transform(X, y, rho):
    """The Prais-Winsten transform: whitened rows under AR(1) errors."""
    scale = math.sqrt(1.0 - rho * rho)
    Xs = np.vstack([X[:1] * scale, X[1:] - rho * X[:-1]])
    ys = np.r_[y[:1] * scale, y[1:] - rho * y[:-1]]
    return Xs, ys


def _ar1_reml(X, y):
    """AR(1) generalized least squares with rho chosen by REML.

    The residual lag-1 correlation of an ordinary least squares fit is biased
    toward zero by the regressors: on 72 monthly values with a trend, a
    level and slope change and two seasonal harmonics it averaged 0.50 for a
    true 0.6, and 95% intervals covered 89% of the time. The restricted
    likelihood accounts for the fitted coefficients. With innovation
    variance ``sigma2`` the errors' covariance is ``sigma2 * R``,
    ``log|R| = -log(1 - rho^2)``, and the restricted log likelihood profiled
    over ``sigma2`` is, up to a constant,
    ``-(log|R| + log|X' R^-1 X| + (n - k) log RSS) / 2``.

    Returns the coefficients, their covariance, rho and the innovations.
    """
    n, k = X.shape

    def criterion(rho):
        Xs, ys = _ar1_transform(X, y, rho)
        gram = Xs.T @ Xs
        sign, logdet = np.linalg.slogdet(gram)
        if sign <= 0:
            return -np.inf
        beta = np.linalg.solve(gram, Xs.T @ ys)
        rss = float(np.sum((ys - Xs @ beta) ** 2))
        return -0.5 * (-math.log(1.0 - rho * rho) + logdet + (n - k) * math.log(rss))

    grid = np.linspace(-0.95, 0.95, 39)
    values = [criterion(r) for r in grid]
    best = int(np.argmax(values))
    lo, hi = grid[max(best - 1, 0)], grid[min(best + 1, grid.size - 1)]
    golden = (math.sqrt(5.0) - 1.0) / 2.0
    for _ in range(60):
        a = hi - golden * (hi - lo)
        b = lo + golden * (hi - lo)
        if criterion(a) > criterion(b):
            hi = b
        else:
            lo = a
    rho = float(np.clip((lo + hi) / 2.0, -0.99, 0.99))
    Xs, ys = _ar1_transform(X, y, rho)
    gram_inv = np.linalg.pinv(Xs.T @ Xs)
    beta = gram_inv @ Xs.T @ ys
    e = ys - Xs @ beta
    sigma2 = float(e @ e) / max(n - k, 1)
    return beta, sigma2 * gram_inv, rho, e


def _ljung_box(e, lags):
    """Ljung-Box statistic and p-value of a residual series."""
    from mboostrs.gamlss import _special

    e = e - e.mean()
    n = e.size
    denom = float(e @ e)
    q = 0.0
    for lag in range(1, lags + 1):
        r = float(e[lag:] @ e[:-lag]) / denom
        q += r * r / (n - lag)
    q *= n * (n + 2)
    return q, float(_special("gamma_q", lags / 2.0, q / 2.0))


def its(data, outcome, time, start, *, period=None, harmonics=2,  # noqa: C901
        covariates=(), horizons=None, errors="ar1", lags=None, level=0.95):
    """Level and slope change of an interrupted time series.

    Fits one series, one row per period, by segmented regression::

        outcome ~ 1 + time + post + ramp + seasonal terms + covariates

    where ``post`` is 1 from ``start`` on and ``ramp`` is the time since the
    last period before ``start`` (zero before it). The pre-intervention trend
    is a straight line, on purpose: a smooth over time can bend through the
    interruption and absorb the effect (``gam`` and ``gamboost`` warn when a
    formula does that).

    Parameters
    ----------
    data : frame with one row per period.
    outcome : name of the outcome column.
    time : name of the time column (numbers or dates), one row per value.
    start : the first time value under the intervention.
    period : seasonal period in units of ``time`` (12 for months in a year),
        or None for no seasonal terms. Seasonality enters as ``harmonics``
        sine and cosine pairs.
    harmonics : sine and cosine pairs of the seasonal period.
    covariates : names of further columns entered linearly.
    horizons : times since the last pre-intervention time at which to report
        the effect; by default the end of the observed series.
    errors : ``"ar1"`` (default) fits AR(1) errors, with the autocorrelation
        chosen by restricted maximum likelihood, and takes the generalized
        least squares covariance; ``"hac"`` keeps ordinary
        least squares and uses the Newey-West covariance with ``lags`` lags
        (default ``floor(4 * (n / 100) ** (2 / 9))``).
    level : interval coverage; intervals use a t distribution on the
        residual degrees of freedom.

    Returns
    -------
    ITSResult
    """
    if errors not in ("ar1", "hac"):
        raise ValueError(f"errors must be 'ar1' or 'hac', got {errors!r}")
    level = check_unit_interval("level", level)
    harmonics = check_int_at_least("harmonics", harmonics, 1)
    t_col = read_column(data, time)
    if t_col.kind not in ("numeric", "datetime") or t_col.n_missing:
        raise ValueError(f"time column {time!r} must be numbers or dates with no "
                         "missing value")
    t = t_col.values.astype(float)
    if np.unique(t).size != t.size:
        raise ValueError(
            f"{time!r} repeats values: its() fits one series with one row per "
            "period. For several units observed over time, use mb.causal.did")
    y_col = read_column(data, outcome)
    if y_col.kind not in ("numeric", "boolean") or y_col.n_missing:
        raise ValueError(f"outcome {outcome!r} must be numeric with no missing value")
    if t_col.kind == "datetime":
        start = float(np.datetime64(start, "D").astype("float64")
                      if t_col.unit == "days"
                      else np.datetime64(start, "s").astype("float64"))
    start = float(start)
    order = np.argsort(t)
    t, y = t[order], y_col.values.astype(float)[order]
    pre = t < start
    n_pre, n_post = int(pre.sum()), int((~pre).sum())
    if n_pre < 3 or n_post < 2:
        raise ValueError(
            f"its() needs at least 3 periods before start and 2 from it on; got "
            f"{n_pre} and {n_post}")
    t_last = float(t[pre].max())
    post = (~pre).astype(float)
    ramp = np.where(pre, 0.0, t - t_last)
    names = ["intercept", "trend", "level_change", "slope_change"]
    # Center the trend at the interruption so the intercept is the
    # pre-intervention level there.
    cols = [np.ones_like(t), t - t_last, post, ramp]
    if period is not None:
        period = float(period)
        if period <= 0:
            raise ValueError("period must be positive")
        for k in range(1, harmonics + 1):
            cols += [np.sin(2 * np.pi * k * t / period), np.cos(2 * np.pi * k * t / period)]
            names += [f"sin{k}", f"cos{k}"]
    for name in covariates:
        c = read_column(data, name)
        if c.kind not in ("numeric", "boolean") or c.n_missing:
            raise ValueError(f"covariate {name!r} must be numeric with no missing value")
        cols.append(c.values.astype(float)[order])
        names.append(name)
    X = np.column_stack(cols)
    n, k = X.shape
    if n - k < 3:
        raise ValueError(f"{n} periods are too few for {k} coefficients")
    if np.linalg.matrix_rank(X) < k:
        raise ValueError("the design is rank deficient: a covariate or seasonal "
                         "term repeats the trend, level or slope terms")
    notes = []
    if errors == "ar1":
        beta, cov, rho, innovations = _ar1_reml(X, y)
        dof = n - k - 1
        lags_used = 0
    else:
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        u = y - X @ beta
        lags_used = (int(math.floor(4 * (n / 100.0) ** (2.0 / 9.0)))
                     if lags is None else check_int_at_least("lags", lags, 0))
        cov = _hac_cov(X, u, lags_used)
        rho = float(u[1:] @ u[:-1] / max(u[:-1] @ u[:-1], 1e-300))
        innovations = u
        dof = n - k
    from mboostrs.cvrisk import _t_quantile

    q = _t_quantile(0.5 + level / 2.0, dof)

    def summary(vector, value=None):
        est = float(vector @ beta) if value is None else value
        se = float(math.sqrt(max(vector @ cov @ vector, 0.0)))
        return {"estimate": est, "standard_error": se,
                "lower": est - q * se, "upper": est + q * se}

    unit = np.zeros(k)
    unit[2] = 1.0
    level_change = summary(unit)
    unit = np.zeros(k)
    unit[3] = 1.0
    slope_change = summary(unit)
    observed = float(t.max() - t_last)
    if horizons is None:
        horizons = (observed,)
    effects = []
    for h in horizons:
        h = float(h)
        if h < 0:
            raise ValueError("horizons are times after the last pre-intervention period")
        vector = np.zeros(k)
        vector[2], vector[3] = 1.0, h
        effects.append({"horizon": h, "time": t_last + h, **summary(vector),
                        "observed_after": bool(h <= observed)})
    lb_lags = int(max(1, min(10, n // 5)))
    q_stat, lb_p = _ljung_box(innovations, lb_lags)
    resid = y - X @ beta
    acf1 = float(np.corrcoef(resid[1:], resid[:-1])[0, 1])
    if n_pre < 8:
        notes.append(f"only {n_pre} periods before the intervention: the "
                     "pre-intervention trend, and so every estimate, is uncertain "
                     "beyond what the interval shows")
    if errors == "hac" and n < 200:
        notes.append("Newey-West intervals are too narrow in short series: on 72 "
                     "monthly values with AR(1) errors (rho 0.6) its 95% intervals "
                     "covered about 75% of the time, against 94% for errors='ar1'")
    if errors == "ar1" and lb_p < 0.05:
        notes.append("autocorrelation remains after the AR(1) model; errors='hac' "
                      "with more lags is the more robust choice")
    diagnostics = {"n": n, "n_pre": n_pre, "n_post": n_post,
                   "last_pre_time": t_last, "rho": rho, "lags": lags_used,
                   "residual_acf1": acf1, "ljung_box": q_stat,
                   "ljung_box_p": lb_p, "ljung_box_lags": lb_lags,
                   "df": dof, "period": period,
                   "harmonics": harmonics if period is not None else 0}
    coefficients = {name: {"estimate": float(beta[i]),
                           "standard_error": float(math.sqrt(max(cov[i, i], 0.0)))}
                    for i, name in enumerate(names)}
    return ITSResult(
        level_change=level_change, slope_change=slope_change,
        effects=tuple(effects), coefficients=coefficients, level=level,
        outcome=outcome, time=time, start=start, errors=errors,
        diagnostics=diagnostics, notes=tuple(notes))
