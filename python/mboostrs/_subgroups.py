"""Treatment effects by subgroup, with multiplicity and shrinkage.

:func:`subgroup_effects` answers "in which subgroups does the treatment
work, and what should we expect where we roll it out". It estimates the
effect in each subgroup, tests whether the effects differ, adjusts the
per-subgroup tests for the number of subgroups scanned, and shrinks the
estimates under a stated prior. Two priors are offered. ``"normal"`` assumes
the subgroup effects spread around a common effect like a normal
distribution (random-effects meta-analysis); it pulls every estimate toward
the mean by the same factor, so a single large effect is pulled down with
the noise. ``"sparse"`` assumes most subgroups share the common effect and
a few depart from it (a spike at the common effect and a normal slab); it
reports each subgroup's probability of departing, and leaves a clearly
separated effect almost unshrunk while pulling noise to the common value.
Both priors are fitted to the subgroup estimates by marginal maximum
likelihood. The selection statement follows from the prior: the expected
effect of the subgroup with the largest estimate is its posterior mean,
which is smaller than its raw estimate (the winner's curse).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from mboostrs._frame import read_column
from mboostrs._output import export_result, output_frame
from mboostrs._validate import check_unit_interval

__all__ = ["SubgroupEffects", "subgroup_effects"]

SUBGROUP_COLUMNS = ("group", "n", "n_treated", "estimate", "standard_error",
                    "p_value", "p_holm", "q_value", "shrunk", "lower", "upper",
                    "departs", "shrunk_normal")


@dataclass(frozen=True)
class SubgroupEffects:
    """Per-subgroup effects, a heterogeneity test, and shrunk estimates.

    ``table`` has one row per subgroup: the raw effect (regression of the
    outcome on the treatment, and the covariates, within the subgroup) with
    its HC2 standard error and p-value, the Holm-adjusted p-value and the
    Benjamini-Hochberg q-value over the subgroups, the shrunk estimate under
    ``prior`` with its posterior interval, and for the sparse prior the
    posterior probability ``departs`` that the subgroup's effect differs from
    the common one. ``shrunk_normal`` is the normal-prior estimate, for
    comparison. ``heterogeneity`` is Cochran's Q test of equal effects.
    ``selected`` is the subgroup with the largest raw estimate, and its
    ``expected_effect`` the posterior mean, which corrects the selection.
    """

    outcome: str
    treatment: str
    by: str
    prior: str
    table: tuple[dict, ...]
    heterogeneity: dict
    prior_fit: dict
    selected: dict
    level: float
    n: int
    notes: tuple[str, ...] = field(default_factory=tuple)

    def to_frame(self, output="auto"):
        """The per-subgroup table as a frame."""
        return output_frame([dict(r) for r in self.table], output, columns=SUBGROUP_COLUMNS)

    def to_dict(self, *, include_arrays=False):
        """A JSON-safe record of the tables and the prior."""
        return export_result(self, include_arrays=include_arrays)

    def __repr__(self) -> str:
        return (f"SubgroupEffects(by={self.by!r}, groups={len(self.table)}, "
                f"prior={self.prior!r}, heterogeneity_p={self.heterogeneity['p_value']:.3g})")

    def describe(self) -> str:
        """The findings in plain text."""
        h, s, fit = self.heterogeneity, self.selected, self.prior_fit
        lines = [
            f"Effect of {self.treatment!r} on {self.outcome!r} in {len(self.table)} "
            f"subgroups of {self.by!r}. Test of equal effects: Q = {h['q']:.3g} on "
            f"{h['df']} degrees of freedom, p = {h['p_value']:.3g}.",
        ]
        holm = [r for r in self.table if r["p_holm"] < 1 - self.level]
        if holm:
            names = ", ".join(f"{self.by} = {r['group']} ({r['estimate']:.3g})" for r in holm)
            lines.append(f"Nonzero after Holm adjustment over {len(self.table)} subgroups: "
                         f"{names}.")
        else:
            lines.append(f"No subgroup effect is nonzero after Holm adjustment over "
                         f"{len(self.table)} subgroups.")
        if self.prior == "sparse":
            lines.append(
                f"Sparse prior (fitted): a share {fit['share_departing']:.2g} of subgroups "
                f"depart from a common effect of {fit['common']:.3g}, with departures of "
                f"standard deviation {fit['tau']:.3g}.")
        else:
            lines.append(
                f"Normal prior (fitted): effects spread around {fit['common']:.3g} with "
                f"standard deviation {fit['tau']:.3g}.")
        other = ("" if self.prior == "normal" else
                 f"; under the normal prior it would be {s['expected_effect_normal']:.3g}")
        lines.append(
            f"The largest raw estimate is in {self.by} = {s['group']}: {s['estimate']:.3g}. "
            f"Under the {self.prior} prior its expected effect is {s['expected_effect']:.3g} "
            f"({s['lower']:.3g} to {s['upper']:.3g}){other}. Picking the largest "
            "estimate selects noise along with signal, so expect less than the raw "
            "estimate where the treatment is rolled out.")
        lines.extend(self.notes)
        return "\n".join(lines)


def _ols_effect(y, a, Z):
    """Coefficient of ``a`` with its HC2 standard error, within one subgroup."""
    X = np.column_stack([np.ones_like(a), a, Z]) if Z.size else np.column_stack([np.ones_like(a), a])
    xtx_inv = np.linalg.pinv(X.T @ X)
    beta = xtx_inv @ X.T @ y
    resid = y - X @ beta
    leverage = np.einsum("ij,jk,ik->i", X, xtx_inv, X)
    weight = resid ** 2 / np.maximum(1 - leverage, 1e-12)
    meat = (X * weight[:, None]).T @ X
    cov = xtx_inv @ meat @ xtx_inv
    return float(beta[1]), float(math.sqrt(max(cov[1, 1], 0.0)))


def _normal_prior(est, se):
    """Random-effects fit by maximum likelihood: common mean and tau."""
    def loglik(tau2):
        v = se ** 2 + tau2
        mu = np.sum(est / v) / np.sum(1 / v)
        return -0.5 * np.sum(np.log(v) + (est - mu) ** 2 / v), mu
    grid = np.r_[0.0, np.geomspace(1e-6, 1e2, 400) * np.var(est) + 0.0]
    values = [loglik(t2)[0] for t2 in grid]
    tau2 = float(grid[int(np.argmax(values))])
    _, mu = loglik(tau2)
    return float(mu), tau2


def _sparse_prior(est, se, iterations=500):
    """Spike at a common effect plus a normal slab, by EM on the estimates.

    Returns (common, share_departing, tau2).
    """
    mu = float(np.median(est))
    pi = 0.1
    tau2 = max(float(np.var(est) - np.mean(se ** 2)), float(np.mean(se ** 2)))
    for _ in range(iterations):
        spike = np.exp(-0.5 * (est - mu) ** 2 / se ** 2) / se
        slab_var = se ** 2 + tau2
        slab = np.exp(-0.5 * (est - mu) ** 2 / slab_var) / np.sqrt(slab_var)
        r = pi * slab / (pi * slab + (1 - pi) * spike)
        new_pi = float(np.clip(r.mean(), 1e-4, 1 - 1e-4))
        w = (1 - r) / se ** 2 + r / slab_var
        new_mu = float(np.sum(w * est) / np.sum(w))
        # tau2: one-dimensional maximisation of the slab part's expected
        # log likelihood, over a grid refined around the current value.
        cand = tau2 * np.geomspace(0.5, 2.0, 41)
        cand = np.r_[cand, 1e-8]
        q = [np.sum(r * (-0.5 * np.log(se ** 2 + c) - 0.5 * (est - new_mu) ** 2 / (se ** 2 + c)))
             for c in cand]
        new_tau2 = float(cand[int(np.argmax(q))])
        done = (abs(new_pi - pi) < 1e-8 and abs(new_mu - mu) < 1e-10
                and abs(new_tau2 - tau2) < 1e-10 * max(tau2, 1.0))
        pi, mu, tau2 = new_pi, new_mu, new_tau2
        if done:
            break
    return mu, pi, tau2


def _holm(p):
    order = np.argsort(p)
    m = p.size
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adjusted[i] = running
    return adjusted


def _bh(p):
    order = np.argsort(p)[::-1]
    m = p.size
    q = np.empty(m)
    running = 1.0
    for rank, i in enumerate(order):
        running = min(running, p[i] * m / (m - rank))
        q[i] = running
    return q


def subgroup_effects(data, outcome, treatment, by, *, covariates=(), prior="sparse",  # noqa: C901
                     level=0.95, min_per_arm=5):
    """Treatment effect in each subgroup, with multiplicity and shrinkage.

    Parameters
    ----------
    data : frame with the outcome, a 0/1 treatment and the subgroup column.
    outcome : name of the numeric outcome column.
    treatment : name of the 0/1 treatment column.
    by : name of the subgroup column (a region, a site, a segment).
    covariates : names of numeric covariates adjusted for linearly within each
        subgroup. With randomized treatment none are needed.
    prior : ``"sparse"`` (default): most subgroups share one effect and a few
        depart from it; ``"normal"``: the effects spread normally around a
        common one. Both are fitted to the estimates by maximum likelihood.
    level : coverage of the posterior intervals, and one minus the
        significance level of the adjusted tests.
    min_per_arm : rows each arm needs within a subgroup; a subgroup with fewer
        is left out and named in the notes.

    Returns
    -------
    SubgroupEffects
    """
    from mboostrs.gamlss import _special

    if prior not in ("sparse", "normal"):
        raise ValueError(f"prior must be 'sparse' or 'normal', got {prior!r}")
    level = check_unit_interval("level", level)
    y = np.asarray(read_column(data, outcome).values, dtype=float)
    a = np.asarray(read_column(data, treatment).values, dtype=float)
    g_col = read_column(data, by)
    groups = g_col.values
    Z = (np.column_stack([np.asarray(read_column(data, c).values, dtype=float)
                          for c in covariates]) if covariates else np.empty((y.size, 0)))
    if np.isnan(y).any() or np.isnan(a).any() or np.isnan(groups).any() or np.isnan(Z).any():
        raise ValueError("outcome, treatment, subgroup and covariates must have no missing value")
    if not set(np.unique(a).tolist()) <= {0.0, 1.0}:
        raise ValueError(f"treatment {treatment!r} must be 0/1")
    labels, est, se, sizes, treated = [], [], [], [], []
    notes = []
    for code in np.unique(groups):
        rows = groups == code
        label = g_col.label(code)
        if isinstance(label, float) and label.is_integer():
            label = int(label)
        n1 = int(a[rows].sum())
        n0 = int(rows.sum()) - n1
        if min(n0, n1) < min_per_arm:
            notes.append(f"subgroup {label!r} has {n1} treated and {n0} untreated rows, "
                         f"fewer than {min_per_arm} in an arm; it is left out")
            continue
        e, s = _ols_effect(y[rows], a[rows], Z[rows] - Z[rows].mean(axis=0) if Z.size else Z[rows])
        labels.append(label)
        est.append(e)
        se.append(s)
        sizes.append(int(rows.sum()))
        treated.append(n1)
    if len(est) < 3:
        raise ValueError("subgroup_effects needs at least three subgroups with both arms")
    est, se = np.asarray(est), np.asarray(se)
    m = est.size
    # Per-subgroup tests and multiplicity.
    pvals = np.array([float(_special("gamma_q", 0.5, (e / s) ** 2 / 2.0)) for e, s in zip(est, se, strict=True)])
    holm, qvals = _holm(pvals), _bh(pvals)
    # Heterogeneity.
    w = 1 / se ** 2
    pooled = float(np.sum(w * est) / np.sum(w))
    q = float(np.sum(w * (est - pooled) ** 2))
    het = {"q": q, "df": m - 1, "p_value": float(_special("gamma_q", (m - 1) / 2.0, q / 2.0)),
           "pooled": pooled}
    # Priors.
    z = float(np.sqrt(2.0) * _erfinv(level))
    mu_n, tau2_n = _normal_prior(est, se)
    shrink_n = tau2_n / (tau2_n + se ** 2)
    post_n = mu_n + shrink_n * (est - mu_n)
    sd_n = np.sqrt(shrink_n * se ** 2)
    if prior == "sparse":
        mu, pi, tau2 = _sparse_prior(est, se)
        spike = np.exp(-0.5 * (est - mu) ** 2 / se ** 2) / se
        slab_var = se ** 2 + tau2
        slab = np.exp(-0.5 * (est - mu) ** 2 / slab_var) / np.sqrt(slab_var)
        departs = pi * slab / (pi * slab + (1 - pi) * spike)
        k = tau2 / (tau2 + se ** 2)
        slab_mean = mu + k * (est - mu)
        slab_sd2 = k * se ** 2
        post = mu + departs * (slab_mean - mu)
        lower, upper = _mixture_interval(mu, departs, slab_mean, np.sqrt(slab_sd2), level)
        fit = {"common": mu, "share_departing": pi, "tau": math.sqrt(tau2)}
    else:
        post, departs = post_n, np.full(m, np.nan)
        lower, upper = post_n - z * sd_n, post_n + z * sd_n
        fit = {"common": mu_n, "tau": math.sqrt(tau2_n)}
    table = []
    for i in range(m):
        table.append({"group": labels[i], "n": sizes[i], "n_treated": treated[i],
                      "estimate": float(est[i]), "standard_error": float(se[i]),
                      "p_value": float(pvals[i]), "p_holm": float(holm[i]),
                      "q_value": float(qvals[i]), "shrunk": float(post[i]),
                      "lower": float(lower[i]), "upper": float(upper[i]),
                      "departs": float(departs[i]), "shrunk_normal": float(post_n[i])})
    top = int(np.argmax(est))
    selected = {"group": labels[top], "estimate": float(est[top]),
                "expected_effect": float(post[top]),
                "lower": float(lower[top]), "upper": float(upper[top]),
                "expected_effect_normal": float(post_n[top]),
                "departs": float(departs[top])}
    return SubgroupEffects(
        outcome=outcome, treatment=treatment, by=by, prior=prior, table=tuple(table),
        heterogeneity=het, prior_fit=fit, selected=selected, level=level,
        n=int(y.size), notes=tuple(notes))


def _mixture_interval(spike, weight, mean, sd, level):
    """Equal-tailed posterior interval of a point mass at ``spike`` (weight
    ``1 - weight``) mixed with a normal (``mean``, ``sd``), per subgroup."""
    from statistics import NormalDist

    norm = NormalDist()
    lo_p, hi_p = (1 - level) / 2.0, (1 + level) / 2.0
    lower, upper = np.empty(weight.size), np.empty(weight.size)
    for i in range(weight.size):
        def cdf(x, i=i):
            return ((1 - weight[i]) * (x >= spike)
                    + weight[i] * norm.cdf((x - mean[i]) / max(sd[i], 1e-300)))

        def quantile(p, i=i, cdf=cdf):
            span = 10 * (sd[i] + abs(mean[i] - spike) + 1e-12)
            lo, hi = min(spike, mean[i]) - span, max(spike, mean[i]) + span
            for _ in range(200):
                mid = (lo + hi) / 2.0
                if cdf(mid) < p:
                    lo = mid
                else:
                    hi = mid
            # A quantile that falls on the point mass is the spike itself.
            return spike if abs(hi - spike) <= 1e-9 * (1.0 + abs(spike)) else hi
        lower[i], upper[i] = quantile(lo_p), quantile(hi_p)
    return lower, upper


def _erfinv(level):
    from statistics import NormalDist

    return NormalDist().inv_cdf(0.5 + level / 2.0) / math.sqrt(2.0)
