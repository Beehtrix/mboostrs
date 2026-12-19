"""Regression discontinuity: the effect at a cutoff in a running variable.

When treatment, or eligibility for it, switches on at a cutoff of a running
variable (an exam score, an age, an income limit), units just below and
just above the cutoff are comparable, and the jump in the outcome at the
cutoff identifies an effect there. :func:`rd_effect` estimates it by local
linear regression on each side with a triangular kernel:

* sharp design: everyone above the cutoff is treated; the effect is the
  jump in the outcome;
* fuzzy design (``treatment=`` given): the cutoff changes the chance of
  treatment; the effect is the outcome jump divided by the treatment jump,
  for units whose treatment the cutoff changes (compliers).

The estimate is local: it describes units at the cutoff, not the whole
range of the running variable. The bandwidth is the Imbens-Kalyanaraman
choice unless given. The conventional interval of a local linear fit at
that bandwidth is centred on a biased estimate, so the result also gives
a robust interval from a local quadratic fit at the same bandwidth, which
accounts for the bias (Calonico, Cattaneo and Titiunik's robust interval
with equal bandwidths). Checks come with it: a density test for sorting
around the cutoff (McCrary), jumps in covariates that should not jump, and
the estimate at half and twice the bandwidth.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from mboostrs._frame import read_column
from mboostrs._output import export_result, output_frame
from mboostrs._validate import check_unit_interval

__all__ = ["RDResult", "rd_effect"]

CHECK_COLUMNS = ("check", "name", "estimate", "standard_error", "z", "p_value")
SENSITIVITY_COLUMNS = ("bandwidth", "estimate", "standard_error", "lower", "upper",
                       "n_below", "n_above")


@dataclass(frozen=True)
class RDResult:
    """The jump at the cutoff, its intervals, and the design checks.

    ``estimate`` is the local linear jump (sharp) or ratio of jumps (fuzzy)
    with its conventional ``standard_error`` and interval; ``robust`` is the
    bias-aware estimate and interval from a local quadratic fit at the same
    bandwidth. ``reduced_form`` is the outcome jump and ``first_stage`` the
    treatment jump (fuzzy only). ``density`` is the McCrary test of a jump
    in the density of the running variable at the cutoff. ``balance`` holds
    the jump of each covariate. ``sensitivity`` repeats the estimate at
    half, one and two times the bandwidth.
    """

    outcome: str
    running: str
    cutoff: float
    treatment: str | None
    design: str
    estimate: float
    standard_error: float
    lower: float
    upper: float
    robust: dict
    bandwidth: float
    n_below: int
    n_above: int
    reduced_form: dict
    first_stage: dict | None
    density: dict
    balance: tuple[dict, ...]
    sensitivity: tuple[dict, ...]
    level: float
    n: int
    notes: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self):
        if len(self.sensitivity) != 3:
            raise ValueError("RDResult holds the estimate at half, one and two times "
                             "the bandwidth")

    def to_frame(self, what: str = "sensitivity", output="auto"):
        """``"sensitivity"`` (estimates by bandwidth) or ``"checks"`` (density
        and covariate balance)."""
        if what == "sensitivity":
            return output_frame([dict(r) for r in self.sensitivity], output,
                                columns=SENSITIVITY_COLUMNS)
        if what == "checks":
            rows = [{"check": "density", "name": self.running, **_check(self.density)}]
            rows += [{"check": "balance", "name": r["name"], **_check(r)} for r in self.balance]
            return output_frame(rows, output, columns=CHECK_COLUMNS)
        raise ValueError(f"what must be 'sensitivity' or 'checks', got {what!r}")

    def to_dict(self, *, include_arrays=False):
        """A JSON-safe record of the estimate and the checks."""
        return export_result(self, include_arrays=include_arrays)

    def __repr__(self) -> str:
        return (f"RDResult(design={self.design!r}, estimate={self.estimate:.6g}, "
                f"se={self.standard_error:.6g}, bandwidth={self.bandwidth:.4g})")

    def describe(self) -> str:
        """The findings in plain text."""
        pct = f"{self.level:.0%}"
        who = ("units at the cutoff" if self.design == "sharp" else
               "units at the cutoff whose treatment the cutoff changes (compliers)")
        lines = [
            f"{self.design.capitalize()} regression discontinuity of {self.outcome!r} at "
            f"{self.running!r} = {self.cutoff:g}, local linear with a triangular kernel and "
            f"bandwidth {self.bandwidth:.4g} ({self.n_below} rows below, {self.n_above} above).",
            f"Effect for {who}: {self.estimate:.4g} (se {self.standard_error:.3g}; {pct} "
            f"interval {self.lower:.4g} to {self.upper:.4g}). Robust {pct} interval, which "
            f"allows for the curvature bias: {self.robust['lower']:.4g} to "
            f"{self.robust['upper']:.4g}.",
        ]
        if self.first_stage is not None:
            fs, rf = self.first_stage, self.reduced_form
            lines.append(
                f"The chance of {self.treatment!r} jumps by {fs['estimate']:.3g} (se "
                f"{fs['standard_error']:.3g}) and the outcome by {rf['estimate']:.4g} (se "
                f"{rf['standard_error']:.3g}); the effect is their ratio.")
        d = self.density
        lines.append(
            f"Density test at the cutoff (McCrary): log difference {d['estimate']:.3g}, "
            f"p = {d['p_value']:.3g}"
            + ("; a jump suggests units sorted themselves across the cutoff." if
               d["p_value"] < 1 - self.level else "; no sign of sorting."))
        jumps = [r for r in self.balance if r["p_value"] < 1 - self.level]
        if self.balance:
            lines.append(
                "Covariates that jump at the cutoff: "
                + (", ".join(f"{r['name']!r} (p = {r['p_value']:.2g})" for r in jumps)
                   if jumps else "none of " + ", ".join(repr(r["name"]) for r in self.balance))
                + ".")
        sens = [r for r in self.sensitivity if not math.isnan(r["estimate"])]
        if sens:
            lines.append("By bandwidth: " + "; ".join(
                f"{r['bandwidth']:.3g}: {r['estimate']:.4g}" for r in sens) + ".")
        lines.append("The estimate describes the cutoff only; away from it the effect may "
                     "differ.")
        lines.extend(self.notes)
        return "\n".join(lines)


def _check(row):
    return {k: row[k] for k in ("estimate", "standard_error", "z", "p_value")}


def _two_sided_p(z):
    return math.erfc(abs(z) / math.sqrt(2.0))


def _local_fit(x, ys, h, degree):
    """Weighted least squares of each column of ``ys`` on a polynomial in
    ``x`` on each side, within ``h``; returns the jumps and their
    heteroskedasticity-robust covariance (one row and column per outcome)."""
    w = np.maximum(0.0, 1.0 - np.abs(x) / h)
    keep = w > 0
    x, w, ys = x[keep], w[keep], ys[keep]
    d = (x >= 0).astype(float)
    cols = [np.ones_like(x), d]
    for p in range(1, degree + 1):
        cols += [x ** p, d * x ** p]
    X = np.column_stack(cols)
    k = X.shape[1]
    if (d == 0).sum() <= degree + 1 or (d == 1).sum() <= degree + 1:
        return None
    XtW = X.T * w
    bread = np.linalg.pinv(XtW @ X)
    beta = bread @ XtW @ ys
    resid = ys - X @ beta
    n = x.size
    scale = n / max(n - k, 1)
    m = ys.shape[1]
    cov = np.empty((m, m))
    for i in range(m):
        for j in range(i, m):
            meat = (X * (w * w * resid[:, i] * resid[:, j])[:, None]).T @ X
            v = scale * (bread @ meat @ bread)[1, 1]
            cov[i, j] = cov[j, i] = v
    return beta[1], cov, int((d == 0).sum()), int((d == 1).sum())


def _ik_bandwidth(x, y):
    """Imbens and Kalyanaraman's (2012) bandwidth for a sharp design."""
    n = x.size
    h1 = 1.84 * float(np.std(x)) * n ** (-0.2)
    left, right = (x < 0) & (x >= -h1), (x >= 0) & (x <= h1)
    if left.sum() < 3 or right.sum() < 3:
        return float(np.std(x))
    f = (left.sum() + right.sum()) / (2.0 * n * h1)
    var_l, var_r = float(np.var(y[left], ddof=1)), float(np.var(y[right], ddof=1))
    med_l, med_r = np.median(x[x < 0]), np.median(x[x >= 0])
    mid = (x >= med_l) & (x <= med_r)
    X = np.column_stack([np.ones(mid.sum()), (x[mid] >= 0), x[mid], x[mid] ** 2, x[mid] ** 3])
    third = 6.0 * float(np.linalg.lstsq(X, y[mid], rcond=None)[0][4])
    third = third if abs(third) > 1e-12 else 1e-12
    n_l, n_r = int((x < 0).sum()), int((x >= 0).sum())
    h2_l = 3.56 * (var_l / (f * third ** 2)) ** (1 / 7) * n_l ** (-1 / 7)
    h2_r = 3.56 * (var_r / (f * third ** 2)) ** (1 / 7) * n_r ** (-1 / 7)

    def curvature(side, h2):
        rows = side & (np.abs(x) <= h2)
        if rows.sum() < 4:
            return 0.0, rows.sum()
        Xs = np.column_stack([np.ones(rows.sum()), x[rows], x[rows] ** 2])
        return 2.0 * float(np.linalg.lstsq(Xs, y[rows], rcond=None)[0][2]), rows.sum()

    m2_l, nl2 = curvature(x < 0, h2_l)
    m2_r, nr2 = curvature(x >= 0, h2_r)
    reg = (2160.0 * var_r / (max(nr2, 1) * h2_r ** 4)
           + 2160.0 * var_l / (max(nl2, 1) * h2_l ** 4))
    return float(3.4375 * ((var_l + var_r) / (f * ((m2_r - m2_l) ** 2 + reg))) ** 0.2
                 * n ** (-0.2))


def _density_test(x, h):
    """McCrary's test of a jump in the density of ``x`` at zero."""
    n = x.size
    b = 2.0 * float(np.std(x)) * n ** (-0.5)
    hd = max(h, 10 * b)
    lo, hi = math.floor(x.min() / b), math.ceil(x.max() / b)
    edges = np.arange(lo, hi + 1) * b
    counts, _ = np.histogram(x, bins=edges)
    mids = edges[:-1] + b / 2
    heights = counts / (n * b)

    def side_value(mask):
        w = np.maximum(0.0, 1.0 - np.abs(mids[mask]) / hd)
        keep = w > 0
        if keep.sum() < 3:
            return math.nan
        X = np.column_stack([np.ones(keep.sum()), mids[mask][keep]])
        W = w[keep]
        beta = np.linalg.lstsq(X * np.sqrt(W)[:, None], heights[mask][keep] * np.sqrt(W),
                               rcond=None)[0]
        return float(beta[0])

    f_l, f_r = side_value(mids < 0), side_value(mids >= 0)
    if not (f_l > 0 and f_r > 0):
        return {"estimate": math.nan, "standard_error": math.nan, "z": math.nan,
                "p_value": math.nan, "bin_width": b, "bandwidth": hd}
    theta = math.log(f_r) - math.log(f_l)
    se = math.sqrt((1.0 / (n * hd)) * (24.0 / 5.0) * (1.0 / f_r + 1.0 / f_l))
    z = theta / se
    return {"estimate": theta, "standard_error": se, "z": z, "p_value": _two_sided_p(z),
            "bin_width": b, "bandwidth": hd}


def rd_effect(data, outcome, running, cutoff, *, treatment=None, bandwidth=None,  # noqa: C901
              covariates=(), level=0.95):
    """Effect at a cutoff of a running variable (sharp or fuzzy RD).

    Parameters
    ----------
    data : frame with one row per unit.
    outcome : name of the numeric outcome column.
    running : name of the running variable; units at or above ``cutoff``
        are on the treated side.
    cutoff : the threshold.
    treatment : name of the 0/1 treatment column for a fuzzy design, where
        the cutoff changes the chance of treatment; ``None`` for a sharp
        design, where it decides treatment.
    bandwidth : half-width of the window around the cutoff; ``None`` uses
        the Imbens-Kalyanaraman choice for the outcome.
    covariates : names of covariates fixed before the running variable was
        measured; each is checked for a jump at the cutoff.
    level : coverage of the intervals.

    Returns
    -------
    RDResult
    """
    from statistics import NormalDist

    level = check_unit_interval("level", level)
    cutoff = float(cutoff)
    y = np.asarray(read_column(data, outcome).values, dtype=float)
    r = np.asarray(read_column(data, running).values, dtype=float)
    if np.isnan(y).any() or np.isnan(r).any():
        raise ValueError("outcome and running variable must have no missing value")
    x = r - cutoff
    if (x < 0).sum() < 10 or (x >= 0).sum() < 10:
        raise ValueError("rd_effect needs at least ten rows on each side of the cutoff")
    t = None
    if treatment is not None:
        t = np.asarray(read_column(data, treatment).values, dtype=float)
        if np.isnan(t).any():
            raise ValueError(f"treatment {treatment!r} has missing values")
    notes = []
    h = float(bandwidth) if bandwidth is not None else _ik_bandwidth(x, y)
    if not h > 0:
        raise ValueError("bandwidth must be positive")
    z = NormalDist().inv_cdf(0.5 + level / 2.0)
    ys = np.column_stack([y, t]) if t is not None else y[:, None]

    def estimate(h_used, degree):
        fit = _local_fit(x, ys, h_used, degree)
        if fit is None:
            return None
        jumps, cov, n_l, n_r = fit
        if t is None:
            return float(jumps[0]), float(math.sqrt(cov[0, 0])), n_l, n_r, None
        tau = float(jumps[0] / jumps[1])
        var = (cov[0, 0] - 2 * tau * cov[0, 1] + tau ** 2 * cov[1, 1]) / jumps[1] ** 2
        return tau, float(math.sqrt(max(var, 0.0))), n_l, n_r, (jumps, cov)

    main = estimate(h, 1)
    if main is None:
        raise ValueError(f"bandwidth {h:.4g} leaves too few rows on a side of the cutoff")
    est, se, n_l, n_r, parts = main
    quad = estimate(h, 2)
    if quad is None:
        robust = {"estimate": math.nan, "standard_error": math.nan,
                  "lower": math.nan, "upper": math.nan}
    else:
        robust = {"estimate": quad[0], "standard_error": quad[1],
                  "lower": quad[0] - z * quad[1], "upper": quad[0] + z * quad[1]}
    if parts is None:
        reduced = {"estimate": est, "standard_error": se}
        first = None
    else:
        jumps, cov = parts
        reduced = {"estimate": float(jumps[0]), "standard_error": float(math.sqrt(cov[0, 0]))}
        f_se = float(math.sqrt(cov[1, 1]))
        first = {"estimate": float(jumps[1]), "standard_error": f_se,
                 "f_statistic": float((jumps[1] / f_se) ** 2) if f_se > 0 else math.inf}
        if first["f_statistic"] < 10:
            notes.append(f"The treatment jump is weak (F = {first['f_statistic']:.3g} below "
                         "10), so the ratio is unstable and its interval unreliable.")
    sensitivity = []
    for factor in (0.5, 1.0, 2.0):
        res = estimate(h * factor, 1)
        if res is None:
            sensitivity.append({"bandwidth": h * factor, "estimate": math.nan,
                                "standard_error": math.nan, "lower": math.nan,
                                "upper": math.nan, "n_below": 0, "n_above": 0})
            continue
        sensitivity.append({"bandwidth": h * factor, "estimate": res[0],
                            "standard_error": res[1], "lower": res[0] - z * res[1],
                            "upper": res[0] + z * res[1], "n_below": res[2],
                            "n_above": res[3]})
    balance = []
    for name in covariates:
        c = np.asarray(read_column(data, name).values, dtype=float)
        if np.isnan(c).any():
            raise ValueError(f"covariate {name!r} has missing values")
        fit = _local_fit(x, c[:, None], h, 1)
        if fit is None:
            continue
        jump, cov, _, _ = fit
        c_se = float(math.sqrt(cov[0, 0]))
        cz = float(jump[0]) / c_se if c_se > 0 else math.nan
        balance.append({"name": name, "estimate": float(jump[0]), "standard_error": c_se,
                        "z": cz, "p_value": _two_sided_p(cz) if c_se > 0 else math.nan})
    density = _density_test(x, h)
    if np.unique(r).size < 30:
        notes.append("The running variable takes few distinct values, so the local fits "
                     "and the density test rest on few points near the cutoff.")
    return RDResult(
        outcome=outcome, running=running, cutoff=cutoff, treatment=treatment,
        design="sharp" if t is None else "fuzzy", estimate=est, standard_error=se,
        lower=est - z * se, upper=est + z * se, robust=robust, bandwidth=h,
        n_below=n_l, n_above=n_r, reduced_form=reduced, first_stage=first,
        density=density, balance=tuple(balance), sensitivity=tuple(sensitivity),
        level=level, n=int(y.size), notes=tuple(notes))
