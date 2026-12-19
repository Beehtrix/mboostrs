"""Shrinking many effect estimates that come with standard errors.

:func:`shrink_effects` takes summary statistics, not rows: one estimate and
its standard error per unit (a channel test, a site, a subgroup, a study).
This is the input that A/B test dashboards, meta-analyses and earlier
mboostrs results report, and every per-unit table this package produces
uses the same two column names, ``estimate`` and ``standard_error``, so it
can be passed on directly (``subgroup_effects(...).to_frame()``).

The fit is the two-groups empirical-Bayes model: each true effect is
either exactly the null value (no effect) or drawn from a normal
distribution whose mean and spread are estimated, and the share of real
effects is estimated with them, by maximum likelihood on the estimates.
From the fit come each unit's posterior probability of a real effect, its
posterior mean (the shrunk estimate) and interval, and the expected effect
of any selection of units. The posterior mean of a selected unit is
already corrected for the selection, so the expected total of the top
``k`` by estimate is smaller than the sum of their raw estimates: the
winner's curse.

The number of real effects is weakly identified. Many small effects and a
few large ones can fit a set of noisy estimates about equally well, so the
count is reported with a profile-likelihood interval, which is wide, and
the point value should not be quoted alone.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from mboostrs._frame import read_column
from mboostrs._output import export_result, output_frame
from mboostrs._validate import check_unit_interval

__all__ = ["ShrunkEffects", "shrink_effects"]

UNIT_COLUMNS = ("label", "estimate", "standard_error", "p_value", "q_value",
                "p_real", "shrunk", "lower", "upper")


@dataclass(frozen=True)
class ShrunkEffects:
    """Shrunk effects, the probability of each being real, and the count.

    ``table`` has one row per unit: the estimate and standard error as
    given, the two-sided p-value against ``null`` and the Benjamini-Hochberg
    q-value over all units, the posterior probability ``p_real`` that the
    true effect differs from ``null``, and the posterior mean ``shrunk``
    with an equal-tailed posterior interval. ``prior`` holds the fitted
    two-groups model. ``count`` is the number of real effects: the
    estimate, the posterior expected count, and a profile-likelihood
    interval. :meth:`expected_gain` gives the expected total effect of the
    top units.
    """

    null: float
    table: tuple[dict, ...]
    prior: dict
    count: dict
    level: float
    notes: tuple[str, ...] = field(default_factory=tuple)

    def to_frame(self, output="auto"):
        """The per-unit table as a frame."""
        return output_frame([dict(r) for r in self.table], output, columns=UNIT_COLUMNS)

    def to_dict(self, *, include_arrays=False):
        """A JSON-safe record of the table, the prior and the count."""
        return export_result(self, include_arrays=include_arrays)

    def __repr__(self) -> str:
        return (f"ShrunkEffects(units={len(self.table)}, "
                f"real={self.count['estimate']:.0f} [{math.floor(self.count['lower'])}, "
                f"{math.ceil(self.count['upper'])}])")

    def expected_gain(self, k: int, *, rank_by: str = "estimate") -> dict:
        """The expected total effect of the ``k`` units ranked highest.

        ``rank_by="estimate"`` selects by the raw estimate, as a naive
        reading would; ``"shrunk"`` selects by the posterior mean, which
        is the better selection under the fitted prior. Returns the selected
        labels, the sum of their raw estimates, the expected total (the sum
        of their posterior means) with its posterior standard deviation, and
        the expected number of real effects among them.
        """
        if rank_by not in ("estimate", "shrunk"):
            raise ValueError(f"rank_by must be 'estimate' or 'shrunk', got {rank_by!r}")
        if not 1 <= int(k) <= len(self.table):
            raise ValueError(f"k must be between 1 and {len(self.table)}, got {k!r}")
        rows = sorted(self.table, key=lambda r: -r[rank_by])[: int(k)]
        slab_sd = self.prior["slab_sd"]
        variance = 0.0
        for r in rows:
            # Posterior variance of a point mass mixed with a normal.
            shrink = slab_sd ** 2 / (slab_sd ** 2 + r["standard_error"] ** 2)
            slab_mean = (self.prior["slab_mean"]
                         + shrink * (r["estimate"] - self.prior["slab_mean"]))
            second = (r["p_real"] * (slab_mean ** 2 + shrink * r["standard_error"] ** 2)
                      + (1 - r["p_real"]) * self.null ** 2)
            variance += second - r["shrunk"] ** 2
        return {"k": int(k), "rank_by": rank_by,
                "labels": [r["label"] for r in rows],
                "naive_total": float(sum(r["estimate"] for r in rows)),
                "expected_total": float(sum(r["shrunk"] for r in rows)),
                "standard_deviation": float(math.sqrt(max(variance, 0.0))),
                "expected_real": float(sum(r["p_real"] for r in rows))}

    def describe(self) -> str:
        """The findings in plain text."""
        m = len(self.table)
        fit, count = self.prior, self.count
        q_hits = sum(r["q_value"] < 1 - self.level for r in self.table)
        top = self.expected_gain(min(10, m))
        lines = [
            f"{m} estimates shrunk toward {self.null:g} under a two-groups prior: a "
            f"share {fit['share_real']:.2g} of true effects is real, drawn from a normal "
            f"with mean {fit['slab_mean']:.3g} and standard deviation {fit['slab_sd']:.3g}.",
            f"Real effects: about {count['estimate']:.0f}, with a {self.level:.0%} "
            f"profile-likelihood interval of {math.floor(count['lower']):.0f} to "
            f"{math.ceil(count['upper']):.0f}. "
            "The count is weakly identified: many small effects and a few large ones "
            "fit noisy estimates about equally well.",
            f"{q_hits} units have a Benjamini-Hochberg q-value below {1 - self.level:.2g}.",
            f"The top {top['k']} by estimate sum to {top['naive_total']:.3g}; their expected "
            f"total is {top['expected_total']:.3g} (posterior sd {top['standard_deviation']:.3g}), "
            f"with about {top['expected_real']:.2g} real effects among them. The raw sum "
            "overstates the gain because ranking selects noise along with signal.",
        ]
        lines.extend(self.notes)
        return "\n".join(lines)


def _normal_density(x, variance):
    return np.exp(-0.5 * x * x / variance) / np.sqrt(2.0 * np.pi * variance)


def _two_groups(est, se, null, share=None, start=None, iterations=5000):
    """EM for a point mass at ``null`` mixed with a normal slab.

    With ``share`` given, the share of real effects is held at it (for the
    profile likelihood). Returns the share, slab mean, slab variance, the
    log likelihood and each unit's posterior probability of a real effect.
    """
    s2 = se ** 2
    if start is None:
        z = np.abs(est - null) / se
        far = z > 2
        mean = float(np.mean(est[far])) if far.any() else float(np.mean(est))
        tau2 = max(float(np.var(est)), float(np.mean(s2)) * 1e-2)
        pi = 0.1
    else:
        pi, mean, tau2 = start
    if share is not None:
        pi = share
    previous = -np.inf
    for _ in range(iterations):
        f0 = _normal_density(est - null, s2)
        f1 = _normal_density(est - mean, s2 + tau2)
        mix = (1 - pi) * f0 + pi * f1
        loglik = float(np.sum(np.log(np.maximum(mix, 1e-300))))
        r = pi * f1 / np.maximum(mix, 1e-300)
        if share is None:
            pi = float(np.clip(r.mean(), 1e-8, 1 - 1e-8))
        if r.sum() > 1e-12:
            for _ in range(20):
                v = s2 + tau2
                mean = float(np.sum(r * est / v) / np.sum(r / v))
                grad = float(np.sum(r * ((est - mean) ** 2 / v ** 2 - 1 / v)))
                curv = float(np.sum(r / v ** 2))
                tau2 = max(tau2 + grad / curv, 1e-12)
        if abs(loglik - previous) < 1e-10 * max(1.0, abs(loglik)):
            break
        previous = loglik
    f0 = _normal_density(est - null, s2)
    f1 = _normal_density(est - mean, s2 + tau2)
    mix = (1 - pi) * f0 + pi * f1
    loglik = float(np.sum(np.log(np.maximum(mix, 1e-300))))
    return pi, mean, tau2, loglik, pi * f1 / np.maximum(mix, 1e-300)


def _profile_interval(est, se, null, fit, critical):
    """Interval for the share of real effects where the profile log
    likelihood is within ``critical / 2`` of its maximum."""
    m = est.size
    best = fit[3]
    shares = np.r_[0.0, np.geomspace(0.25 / m, 1 - 1e-6, 90)]
    profile = np.empty(shares.size)
    for i, share in enumerate(shares):
        if share == 0.0:
            profile[i] = float(np.sum(np.log(np.maximum(_normal_density(est - null, se ** 2),
                                                           1e-300))))
        else:
            profile[i] = _two_groups(est, se, null, share=share, start=fit[:3])[3]
    inside = profile >= best - critical / 2.0
    return float(shares[inside].min()), float(shares[inside].max())


def shrink_effects(data, estimate="estimate", standard_error="standard_error", *,
                   label=None, null=0.0, level=0.95):
    """Shrink many effect estimates and count the real ones.

    Parameters
    ----------
    data : frame with one row per unit (a channel, a site, a subgroup).
    estimate, standard_error : names of the estimate and standard-error
        columns. The defaults match the per-unit tables of mboostrs results,
        such as ``subgroup_effects(...).to_frame()``.
    label : name of the column that identifies a unit; ``None`` numbers the
        rows.
    null : the value an effect takes when there is none.
    level : coverage of the posterior intervals and of the count's interval;
        one minus it is the q-value cutoff that :meth:`describe` reports.

    Returns
    -------
    ShrunkEffects

    The estimates are taken to be independent and normal around their true
    effects, with the standard errors known. Estimates from overlapping
    samples, or standard errors from very small samples, break that.
    """
    from statistics import NormalDist

    from mboostrs._subgroups import _bh, _mixture_interval

    level = check_unit_interval("level", level)
    est = np.asarray(read_column(data, estimate).values, dtype=float)
    se = np.asarray(read_column(data, standard_error).values, dtype=float)
    if est.size < 10:
        raise ValueError("shrink_effects needs at least ten estimates to fit the prior")
    if np.isnan(est).any() or np.isnan(se).any():
        raise ValueError("estimates and standard errors must have no missing value")
    if (se <= 0).any() or not np.isfinite(se).all():
        raise ValueError("standard errors must be positive and finite")
    if label is None:
        labels = list(range(est.size))
    else:
        column = read_column(data, label)
        labels = [column.label(code) for code in column.values]
        labels = [int(x) if isinstance(x, float) and x.is_integer() else x for x in labels]
    null = float(null)
    fit = _two_groups(est, se, null)
    pi, mean, tau2, _, p_real = fit
    shrink = tau2 / (tau2 + se ** 2)
    slab_mean = mean + shrink * (est - mean)
    post = null + p_real * (slab_mean - null)
    lower, upper = _mixture_interval(null, p_real, slab_mean, np.sqrt(shrink) * se, level)
    norm = NormalDist()
    pvals = np.array([2.0 * norm.cdf(-abs(e - null) / s) for e, s in zip(est, se, strict=True)])
    qvals = _bh(pvals)
    critical = norm.inv_cdf(0.5 + level / 2.0) ** 2
    lo, hi = _profile_interval(est, se, null, fit, critical)
    m = est.size
    count = {"estimate": pi * m, "expected": float(p_real.sum()),
             "lower": lo * m, "upper": hi * m}
    table = tuple({"label": labels[i], "estimate": float(est[i]),
                   "standard_error": float(se[i]), "p_value": float(pvals[i]),
                   "q_value": float(qvals[i]), "p_real": float(p_real[i]),
                   "shrunk": float(post[i]), "lower": float(lower[i]),
                   "upper": float(upper[i])} for i in range(m))
    notes = []
    if math.sqrt(tau2) < 0.5 * float(np.median(se)):
        notes.append(
            "The fitted spread of real effects is small next to the standard errors, "
            "so real and null effects are hard to tell apart here; read p_real as weak.")
    prior = {"share_real": pi, "slab_mean": mean, "slab_sd": math.sqrt(tau2),
             "loglik": fit[3]}
    return ShrunkEffects(null=null, table=table, prior=prior, count=count,
                         level=level, notes=tuple(notes))
