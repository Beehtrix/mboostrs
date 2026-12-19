"""Correcting a slope for an exposure measured with error.

When a continuous exposure ``X`` is observed only as ``W = X + U`` with
independent error ``U``, the slope of the outcome on ``W`` is the slope on
``X`` times the reliability ``Var(X) / Var(W)`` (after the covariates), so a
regression on ``W`` understates the effect, with an interval that is no
wider for it. :func:`regression_calibration` replaces ``W`` by an estimate of
``E[X | W, Z]`` and refits, from one of two designs:

* replicates: two or more measurements of the same exposure on every row,
  with independent errors of equal variance. Their disagreement measures the
  error variance.
* a validation subset: the true exposure (a gold-standard measurement) on
  some rows. A regression of it on the measurement and the covariates on
  those rows gives ``E[X | W, Z]`` for every row.

Uncertainty comes from a bootstrap of rows that repeats both stages.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from mboostrs._frame import read_column
from mboostrs._output import export_result
from mboostrs._validate import check_int_at_least, check_unit_interval

__all__ = ["MeasurementErrorResult", "regression_calibration"]


_COMMON = (
    "classical, non-differential error: the measurement equals the true "
    "exposure plus an error independent of it, of the covariates and of the "
    "outcome",
    "the outcome is linear in the true exposure, given the covariates",
)
_REPLICATES = ("the replicate errors are independent of each other and have "
               "the same variance",)
_VALIDATION = ("the rows with the true exposure are a random subset, so the "
               "calibration fitted on them holds for the other rows",)


@dataclass(frozen=True)
class MeasurementErrorResult:
    """A slope corrected for measurement error in the exposure.

    ``estimate`` is the corrected slope of the outcome on the true exposure,
    ``naive_estimate`` the slope on the measurement as observed (the mean of
    the replicates for that design). ``reliability`` is the share of the
    measurement's variance, after the covariates, that is true exposure: the
    factor by which the naive slope is attenuated.
    """

    estimate: float
    standard_error: float
    interval: tuple[float, float]
    level: float
    naive_estimate: float
    reliability: float
    design: str
    outcome: str
    measured: tuple[str, ...]
    gold: str | None
    covariates: tuple[str, ...]
    n: int
    n_validation: int | None
    n_boot: int
    assumptions: tuple[str, ...]
    notes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self, *, include_arrays=False):
        """A JSON-safe record of the estimates and the design."""
        return export_result(self, include_arrays=include_arrays)

    def __repr__(self) -> str:
        lo, hi = self.interval
        return (f"MeasurementErrorResult(estimate={self.estimate:.4g}, "
                f"interval=({lo:.4g}, {hi:.4g}), naive={self.naive_estimate:.4g}, "
                f"reliability={self.reliability:.3g}, design={self.design!r})")

    def describe(self) -> str:
        """The corrected slope, the naive one, and what the correction rests on."""
        lo, hi = self.interval
        source = (f"{len(self.measured)} replicate measurements "
                  f"({', '.join(self.measured)})" if self.design == "replicates"
                  else f"the true exposure {self.gold!r} on {self.n_validation} of "
                       f"{self.n} rows")
        lines = [
            f"Slope of {self.outcome!r} on the true exposure, corrected for "
            f"measurement error from {source}: {self.estimate:.4g} "
            f"({self.level:.0%} bootstrap interval {lo:.4g} to {hi:.4g}).",
            f"The slope on the measurement as observed is {self.naive_estimate:.4g}; "
            f"its reliability after the covariates is {self.reliability:.3g}, so the "
            "naive slope is attenuated by about that factor.",
        ]
        lines.extend(self.notes)
        lines.append("Assumes: " + "; ".join(self.assumptions) + ".")
        return "\n".join(lines)


def _numeric(data, name, *, allow_missing=False):
    column = read_column(data, name)
    if column.kind not in ("numeric", "boolean"):
        raise ValueError(f"{name!r} must be numeric")
    values = np.asarray(column.values, dtype=float)
    if not allow_missing and np.isnan(values).any():
        raise ValueError(f"{name!r} has missing values; drop those rows first")
    return values


def _ols(X, y):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta


def _estimate(y, W, Z, gold, design):
    """Corrected slope, naive slope and reliability on one set of rows."""
    n = y.size
    ones = np.ones((n, 1))
    w_bar = W.mean(axis=1)
    base = np.hstack([ones, Z])
    naive = float(_ols(np.column_stack([base, w_bar]), y)[-1])
    if design == "replicates":
        k = W.shape[1]
        error_var = float(np.mean(np.var(W, axis=1, ddof=1)))
        fitted = base @ _ols(base, w_bar)
        resid = w_bar - fitted
        total = float(resid @ resid) / max(n - base.shape[1], 1)
        reliability = (total - error_var / k) / total if total > 0 else float("nan")
        x_hat = fitted + reliability * resid
    else:
        valid = ~np.isnan(gold)
        design_matrix = np.column_stack([base, w_bar])
        coef = _ols(design_matrix[valid], gold[valid])
        x_hat = design_matrix @ coef
        resid_w = w_bar - base @ _ols(base, w_bar)
        resid_x = x_hat - base @ _ols(base, x_hat)
        var_w = float(resid_w @ resid_w)
        reliability = float(resid_x @ resid_w) / var_w if var_w > 0 else float("nan")
    corrected = float(_ols(np.column_stack([base, x_hat]), y)[-1])
    return corrected, naive, float(reliability)


def regression_calibration(data, outcome, measured, *, gold=None, covariates=(),  # noqa: C901
                           level=0.95, n_boot=500, seed=0):
    """Slope of an outcome on an exposure that is measured with error.

    Parameters
    ----------
    data : frame with the outcome, the measurement(s), the covariates and,
        for the validation design, the gold-standard column.
    outcome : name of the numeric outcome column.
    measured : name of the error-prone measurement, or a tuple of two or more
        names of replicate measurements of the same exposure.
    gold : name of the true exposure, observed on a subset of rows (missing
        elsewhere). With ``gold`` the validation design is used; without it,
        ``measured`` must hold at least two replicates.
    covariates : names of columns adjusted for in both stages, linearly.
    level : coverage of the bootstrap percentile interval.
    n_boot : bootstrap draws; each resamples rows and repeats both stages.
    seed : random seed of the bootstrap.

    Returns
    -------
    MeasurementErrorResult
        The corrected slope with its interval, the naive slope, the
        reliability and the assumptions.

    Notes
    -----
    Both designs assume classical, non-differential error and an outcome
    linear in the true exposure. For an exposure with a replicate that may
    also act as an instrument, :func:`mboostrs.causal.iv_effect` with
    ``continuous_treatment=True`` gives the same slope with flexible
    covariate adjustment.
    """
    level = check_unit_interval("level", level)
    n_boot = check_int_at_least("n_boot", n_boot, 50)
    measured = (measured,) if isinstance(measured, str) else tuple(measured)
    covariates = tuple(covariates)
    if not measured:
        raise ValueError("measured must name at least one column")
    if gold is None and len(measured) < 2:
        raise ValueError(
            "pass gold= (the true exposure on a subset of rows), or two or more "
            "replicate measurements in measured=; one measurement alone cannot "
            "separate the exposure from its error")
    design = "validation" if gold is not None else "replicates"
    y = _numeric(data, outcome)
    W = np.column_stack([_numeric(data, m) for m in measured])
    Z = (np.column_stack([_numeric(data, c) for c in covariates])
         if covariates else np.empty((y.size, 0)))
    g = None
    n_validation = None
    notes = []
    if gold is not None:
        g = _numeric(data, gold, allow_missing=True)
        n_validation = int((~np.isnan(g)).sum())
        if n_validation < max(10, W.shape[1] + Z.shape[1] + 3):
            raise ValueError(f"only {n_validation} rows have {gold!r}; the "
                             "calibration needs more")
    corrected, naive, reliability = _estimate(y, W, Z, g, design)
    if not np.isfinite(reliability) or reliability <= 0.05:
        notes.append(f"the reliability is {reliability:.3g}: the measurement carries "
                     "little of the exposure beyond its error, and the corrected slope "
                     "is unstable")
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        rows = rng.integers(0, y.size, y.size)
        gb = None if g is None else g[rows]
        if gb is not None and (~np.isnan(gb)).sum() < W.shape[1] + Z.shape[1] + 2:
            continue
        estimate, _, rel = _estimate(y[rows], W[rows], Z[rows], gb, design)
        if np.isfinite(estimate) and rel > 0:
            draws.append(estimate)
    draws = np.asarray(draws)
    if draws.size < n_boot // 2:
        raise ValueError("most bootstrap draws gave no usable estimate; the design "
                         "has too little information to correct the slope")
    alpha = (1 - level) / 2
    lo, hi = np.quantile(draws, [alpha, 1 - alpha])
    assumptions = _COMMON + (_REPLICATES if design == "replicates" else _VALIDATION)
    return MeasurementErrorResult(
        estimate=corrected, standard_error=float(np.std(draws, ddof=1)),
        interval=(float(lo), float(hi)), level=level, naive_estimate=naive,
        reliability=reliability, design=design, outcome=outcome, measured=measured,
        gold=gold, covariates=covariates, n=int(y.size), n_validation=n_validation,
        n_boot=n_boot, assumptions=assumptions, notes=tuple(notes))
