"""Outcomes observed only for a selected subsample (Heckman's model).

:func:`sample_selection` is for an outcome that is recorded only when a
selection indicator is 1: wages only for people in work, test scores only
for admitted applicants, revenue only for firms that survived. When the
chance of being selected is related to the outcome's error, a regression on
the selected rows is biased for the population, and so is their mean.

The model has two equations. Selection: ``s = 1`` when
``z'gamma + u > 0``. Outcome: ``y = x'beta + e``, seen only when ``s = 1``.
The errors ``(u, e)`` are bivariate normal with correlation ``rho`` and
``sd(e) = sigma``. ``beta`` describes the outcome for the whole population,
and ``rho`` says how selection and outcome are linked: ``rho = 0`` means the
selected rows are a fair sample of the outcome given ``x``.

Identification rests on two assumptions that the data cannot check. One is
the exclusion restriction: at least one column moves selection but has no
direct effect on the outcome (child-care costs for employment, distance to
a test centre for taking a test). Without one, the model is identified only
by the normal shape of the errors, and its estimates are fragile. The other
is that bivariate normality, which the fit relies on throughout.

The fit is full maximum likelihood, started from Heckman's two-step
estimate, with standard errors from the observed information.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field

import numpy as np

from mboostrs._frame import read_column
from mboostrs._output import export_result, output_frame
from mboostrs._validate import check_unit_interval

__all__ = ["SampleSelectionResult", "sample_selection"]

COEFFICIENT_COLUMNS = ("equation", "term", "estimate", "standard_error",
                       "lower", "upper", "naive")


@dataclass(frozen=True)
class SampleSelectionResult:
    """Outcome and selection equations fitted jointly.

    ``coefficients`` has one row per term of each equation, with the
    estimate, its standard error and interval, and for the outcome equation
    the ``naive`` coefficient of a least-squares fit on the selected rows.
    ``rho`` and ``sigma`` are the error correlation and the outcome error's
    standard deviation, each with an interval. ``population_mean`` is the
    mean of ``x'beta`` over every row, selected or not: the expected outcome
    in the population the rows represent. ``selected_mean`` is the mean
    outcome of the selected rows, for comparison. ``independence_test`` is
    the likelihood-ratio test of ``rho = 0``. ``exclusion`` names the
    selection columns that the outcome equation leaves out.
    """

    outcome: str
    selected: str
    outcome_terms: tuple[str, ...]
    selection_terms: tuple[str, ...]
    exclusion: tuple[str, ...]
    coefficients: tuple[dict, ...]
    rho: dict
    sigma: dict
    population_mean: dict
    selected_mean: float
    independence_test: dict
    n: int
    n_selected: int
    level: float
    loglik: float
    notes: tuple[str, ...] = field(default_factory=tuple)

    def to_frame(self, output="auto"):
        """The coefficients of both equations as a frame."""
        return output_frame([dict(r) for r in self.coefficients], output,
                            columns=COEFFICIENT_COLUMNS)

    def to_dict(self, *, include_arrays=False):
        """A JSON-safe record of the fit."""
        return export_result(self, include_arrays=include_arrays)

    def coefficient(self, term: str, equation: str = "outcome") -> dict:
        """The row of one term in one equation (``"outcome"`` or ``"selection"``)."""
        for row in self.coefficients:
            if row["equation"] == equation and row["term"] == term:
                return dict(row)
        raise KeyError(f"no term {term!r} in the {equation} equation")

    def __repr__(self) -> str:
        return (f"SampleSelectionResult(outcome={self.outcome!r}, n={self.n}, "
                f"selected={self.n_selected}, rho={self.rho['estimate']:.3g})")

    def describe(self) -> str:
        """The findings in plain text."""
        pct = f"{self.level:.0%}"
        pm, rho, test = self.population_mean, self.rho, self.independence_test
        lines = [
            f"{self.outcome!r} is observed for {self.n_selected} of {self.n} rows "
            f"({self.n_selected / self.n:.1%}), those with {self.selected!r} = 1.",
            f"Population mean of {self.outcome!r}: {pm['estimate']:.4g} ({pct} interval "
            f"{pm['lower']:.4g} to {pm['upper']:.4g}); the selected rows average "
            f"{self.selected_mean:.4g}.",
            f"Error correlation between selection and outcome: rho = {rho['estimate']:.3g} "
            f"({rho['lower']:.3g} to {rho['upper']:.3g}); likelihood-ratio test of rho = 0: "
            f"p = {test['p_value']:.3g}.",
        ]
        for row in self.coefficients:
            if row["equation"] == "outcome" and row["term"] != "(Intercept)":
                lines.append(
                    f"Outcome coefficient of {row['term']!r}: {row['estimate']:.4g} "
                    f"({row['lower']:.4g} to {row['upper']:.4g}); a regression on the "
                    f"selected rows gives {row['naive']:.4g}.")
        if self.exclusion:
            lines.append(
                "Identification assumes that " + ", ".join(repr(c) for c in self.exclusion)
                + (" affects" if len(self.exclusion) == 1 else " affect")
                + " selection but not the outcome directly, and that the two "
                "errors are jointly normal. Neither can be checked from these data.")
        lines.extend(self.notes)
        return "\n".join(lines)


_SQRT2 = math.sqrt(2.0)
_erfc = np.frompyfunc(math.erfc, 1, 1)


def _log_cdf(x):
    """log of the standard normal cdf, accurate in the far lower tail."""
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    low = x < -30.0
    out[~low] = np.log(np.maximum(0.5 * _erfc(-x[~low] / _SQRT2).astype(float), 1e-300))
    xl = x[low]
    out[low] = -0.5 * xl * xl - np.log(-xl) - 0.5 * math.log(2 * math.pi) + np.log1p(-1 / xl ** 2)
    return out


def _mills(x):
    """phi(x) / Phi(x)."""
    x = np.asarray(x, dtype=float)
    log_pdf = -0.5 * x * x - 0.5 * math.log(2 * math.pi)
    return np.exp(log_pdf - _log_cdf(x))


def _probit(Z, s, iterations=100):
    gamma = np.zeros(Z.shape[1])
    for _ in range(iterations):
        eta = Z @ gamma
        lam1, lam0 = _mills(eta), _mills(-eta)
        grad = Z.T @ np.where(s == 1, lam1, -lam0)
        weight = np.where(s == 1, lam1 * (lam1 + eta), lam0 * (lam0 - eta))
        step = np.linalg.solve((Z * weight[:, None]).T @ Z, grad)
        gamma = gamma + step
        if np.max(np.abs(step)) < 1e-10:
            break
    return gamma


def _unpack(theta, kx):
    beta, gamma = theta[:kx], theta[kx:-2]
    return beta, gamma, math.exp(theta[-2]), math.tanh(theta[-1])


def _loglik_and_grad(theta, X, Z, y, s, kx):
    beta, gamma, sigma, rho = _unpack(theta, kx)
    r = math.sqrt(max(1 - rho * rho, 1e-300))
    zg = Z @ gamma
    sel = s == 1
    ll0 = _log_cdf(-zg[~sel])
    e = (y[sel] - X[sel] @ beta) / sigma
    a1 = (zg[sel] + rho * e) / r
    ll1 = _log_cdf(a1) - math.log(sigma) - 0.5 * e * e - 0.5 * math.log(2 * math.pi)
    loglik = float(ll0.sum() + ll1.sum())
    lam0 = _mills(-zg[~sel])
    lam1 = _mills(a1)
    g_beta = X[sel].T @ (e / sigma - lam1 * rho / (sigma * r))
    g_gamma = -(Z[~sel].T @ lam0) + Z[sel].T @ (lam1 / r)
    g_logsigma = float(np.sum(-1 + e * e - lam1 * rho * e / r))
    g_atanh = float(np.sum(lam1 * (e + rho * zg[sel]) / r))
    grad = np.r_[g_beta, g_gamma, g_logsigma, g_atanh]
    return loglik, grad


def _maximise(theta, X, Z, y, s, kx, iterations=500):
    """BFGS on the negative log likelihood with a backtracking line search."""
    loglik, grad = _loglik_and_grad(theta, X, Z, y, s, kx)
    # The first step moves each parameter by at most about 0.1.
    H = np.eye(theta.size) * 0.1 / max(float(np.max(np.abs(grad))), 1e-12)
    for _ in range(iterations):
        direction = H @ grad
        step = 1.0
        while step > 1e-12:
            trial = theta + step * direction
            try:
                with np.errstate(all="ignore"):
                    new_ll, new_grad = _loglik_and_grad(trial, X, Z, y, s, kx)
            except (OverflowError, ValueError):
                new_ll = -np.inf
            if np.isfinite(new_ll) and new_ll >= loglik + 1e-4 * step * float(grad @ direction):
                break
            step /= 2.0
        else:
            break
        delta, change = trial - theta, new_grad - grad
        theta, loglik, grad = trial, new_ll, new_grad
        curvature = -float(delta @ change)
        if curvature > 1e-12:
            rho_k = 1.0 / curvature
            V = np.eye(theta.size) + rho_k * np.outer(delta, change)
            H = V @ H @ V.T + rho_k * np.outer(delta, delta)
        if np.max(np.abs(grad)) < 1e-6 * max(1.0, abs(loglik) / y.size):
            break
    return theta, loglik, grad


def _numeric_matrix(data, names, rows=None):
    columns = []
    for name in names:
        column = read_column(data, name)
        if column.kind == "categorical":
            raise ValueError(f"column {name!r} is categorical; sample_selection takes numeric "
                             "columns, so code its levels as 0/1 indicators first")
        columns.append(np.asarray(column.values, dtype=float))
    matrix = np.column_stack([np.ones(len(columns[0]) if columns else rows), *columns])
    return matrix


def sample_selection(data, outcome, selected, outcome_covariates, selection_covariates, *,
                     level=0.95):
    """Fit an outcome observed only for selected rows, with Heckman's model.

    Parameters
    ----------
    data : frame with one row per unit, selected or not.
    outcome : name of the outcome column; its value is ignored, and may be
        missing, where ``selected`` is 0.
    selected : name of the 0/1 column that marks the rows whose outcome is
        observed.
    outcome_covariates : names of the numeric columns of the outcome equation.
    selection_covariates : names of the numeric columns of the selection
        equation. It should contain every outcome covariate and at least one
        more (the exclusion restriction); without one a warning is raised.
    level : coverage of the intervals.

    Returns
    -------
    SampleSelectionResult
    """
    from statistics import NormalDist

    from mboostrs.gamlss import _special

    level = check_unit_interval("level", level)
    outcome_covariates = tuple(outcome_covariates)
    selection_covariates = tuple(selection_covariates)
    s = np.asarray(read_column(data, selected).values, dtype=float)
    if np.isnan(s).any() or not set(np.unique(s).tolist()) <= {0.0, 1.0}:
        raise ValueError(f"{selected!r} must be 0/1 with no missing value")
    y = np.asarray(read_column(data, outcome).values, dtype=float)
    X = _numeric_matrix(data, outcome_covariates, rows=s.size)
    Z = _numeric_matrix(data, selection_covariates, rows=s.size)
    sel = s == 1
    if np.isnan(X).any() or np.isnan(Z).any():
        raise ValueError("covariates must have no missing value")
    if np.isnan(y[sel]).any():
        raise ValueError(f"{outcome!r} is missing on selected rows")
    if sel.sum() <= X.shape[1] + 2 or (~sel).sum() < 2:
        raise ValueError("sample_selection needs selected and unselected rows, and more "
                         "selected rows than outcome terms")
    y = np.where(sel, y, 0.0)
    notes = []
    exclusion = tuple(c for c in selection_covariates if c not in outcome_covariates)
    missing = [c for c in outcome_covariates if c not in selection_covariates]
    if missing:
        notes.append("The outcome covariates " + ", ".join(repr(c) for c in missing)
                     + " are not in the selection equation; usually every outcome "
                     "covariate belongs in both.")
    if not exclusion:
        message = ("no selection covariate is left out of the outcome equation, so the "
                   "model is identified only by the normal shape of the errors; its "
                   "estimates are fragile")
        notes.append(message[0].upper() + message[1:] + ".")
        warnings.warn(message, UserWarning, stacklevel=2)
    kx = X.shape[1]
    # Heckman's two-step estimate starts the likelihood.
    gamma0 = _probit(Z, s)
    zg = Z[sel] @ gamma0
    lam = _mills(zg)
    W = np.column_stack([X[sel], lam])
    coef = np.linalg.lstsq(W, y[sel], rcond=None)[0]
    resid = y[sel] - W @ coef
    sigma2 = float(np.mean(resid ** 2) + coef[-1] ** 2 * np.mean(lam * (lam + zg)))
    sigma0 = math.sqrt(max(sigma2, 1e-12))
    rho0 = float(np.clip(coef[-1] / sigma0, -0.9, 0.9))
    theta0 = np.r_[coef[:-1], gamma0, math.log(sigma0), math.atanh(rho0)]
    theta, loglik, grad = _maximise(theta0, X, Z, y, s, kx)
    if np.max(np.abs(grad)) > 1e-3 * max(1.0, abs(loglik) / y.size):
        notes.append("The likelihood maximisation stopped before the gradient vanished; "
                     "treat the standard errors with care.")
    # Observed information by central differences of the analytic gradient.
    p = theta.size
    hess = np.empty((p, p))
    for j in range(p):
        h = 1e-5 * max(1.0, abs(theta[j]))
        up, down = theta.copy(), theta.copy()
        up[j] += h
        down[j] -= h
        hess[:, j] = (_loglik_and_grad(up, X, Z, y, s, kx)[1]
                      - _loglik_and_grad(down, X, Z, y, s, kx)[1]) / (2 * h)
    cov = np.linalg.pinv(-(hess + hess.T) / 2.0)
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    z = NormalDist().inv_cdf(0.5 + level / 2.0)
    naive = np.linalg.lstsq(X[sel], y[sel], rcond=None)[0]
    rows = []
    names_x = ("(Intercept)", *outcome_covariates)
    names_z = ("(Intercept)", *selection_covariates)
    for i, name in enumerate(names_x):
        rows.append({"equation": "outcome", "term": name, "estimate": float(theta[i]),
                     "standard_error": float(se[i]), "lower": float(theta[i] - z * se[i]),
                     "upper": float(theta[i] + z * se[i]), "naive": float(naive[i])})
    for i, name in enumerate(names_z):
        j = kx + i
        rows.append({"equation": "selection", "term": name, "estimate": float(theta[j]),
                     "standard_error": float(se[j]), "lower": float(theta[j] - z * se[j]),
                     "upper": float(theta[j] + z * se[j]), "naive": float("nan")})
    a, b = theta[-1], se[-1]
    rho = {"estimate": math.tanh(a), "lower": math.tanh(a - z * b),
           "upper": math.tanh(a + z * b)}
    c, d = theta[-2], se[-2]
    sigma = {"estimate": math.exp(c), "lower": math.exp(c - z * d),
             "upper": math.exp(c + z * d)}
    xbar = X.mean(axis=0)
    pm = float(xbar @ theta[:kx])
    pm_se = float(math.sqrt(max(xbar @ cov[:kx, :kx] @ xbar, 0.0)))
    population_mean = {"estimate": pm, "standard_error": pm_se,
                       "lower": pm - z * pm_se, "upper": pm + z * pm_se}
    # Likelihood-ratio test of rho = 0: probit plus least squares.
    gamma_ind = _probit(Z, s)
    eta = Z @ gamma_ind
    ll_probit = float(_log_cdf(eta[sel]).sum() + _log_cdf(-eta[~sel]).sum())
    resid0 = y[sel] - X[sel] @ naive
    s2 = float(np.mean(resid0 ** 2))
    ll_ols = float(-0.5 * sel.sum() * (math.log(2 * math.pi * s2) + 1))
    lr = max(2 * (loglik - ll_probit - ll_ols), 0.0)
    test = {"statistic": lr, "df": 1, "p_value": float(_special("gamma_q", 0.5, lr / 2.0))}
    return SampleSelectionResult(
        outcome=outcome, selected=selected, outcome_terms=outcome_covariates,
        selection_terms=selection_covariates, exclusion=exclusion,
        coefficients=tuple(rows), rho=rho, sigma=sigma, population_mean=population_mean,
        selected_mean=float(y[sel].mean()), independence_test=test, n=int(s.size),
        n_selected=int(sel.sum()), level=level, loglik=float(loglik), notes=tuple(notes))
