"""Direct and spillover effects in a randomized-saturation design.

In a saturation design, groups (villages, schools, markets) are randomized to
a treated share, and units within each group are then randomized to
treatment at that share. Untreated units in a group with many treated units
can benefit, or lose, through their neighbours. The difference between
treated and untreated units then mixes two effects and is neither of them:

* the direct effect at share ``s``: treated minus untreated units in groups
  at share ``s``;
* the spillover on the untreated at share ``s``: untreated units in groups at
  share ``s`` minus units in pure-control groups (share 0);
* the effect of a rollout at share ``s`` on the treated, and the total
  effect of treating a group at share ``s`` (the share-weighted average of
  treated and untreated units, minus pure control).

:func:`saturation_effects` estimates each from the cell means of
(share, treated), with standard errors clustered by group, and fits a line
in the share to give the spillover at full saturation and the effect of
treating everyone. A share above the largest one in the design is an
extrapolation, and the result says so.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field

import numpy as np

from mboostrs._frame import read_column
from mboostrs._output import export_result, output_frame
from mboostrs._validate import check_unit_interval

__all__ = ["SaturationEffects", "saturation_effects"]

SHARE_COLUMNS = ("share", "groups", "n_treated", "n_untreated", "mean_treated",
                 "mean_untreated", "direct", "direct_se", "spillover", "spillover_se",
                 "total", "total_se")
EFFECT_COLUMNS = ("effect", "share", "estimate", "standard_error", "lower", "upper",
                  "extrapolated")


@dataclass(frozen=True)
class SaturationEffects:
    """Direct, spillover and total effects by treated share.

    ``by_share`` has one row per share in the design: the number of groups and
    of treated and untreated units, their mean outcomes, the direct effect
    (treated minus untreated at that share), the spillover on the untreated
    (untreated at that share minus pure control) and the total effect of
    treating a group at that share, each with a standard error clustered by
    group. ``effects`` holds the summaries from a line in the share: the
    direct effect at the mean share, the spillover on the untreated at full
    saturation, and the rollout effect of treating everyone against no one,
    each flagged when it lies beyond the largest share in the design.
    ``naive`` is the treated-minus-untreated difference over all groups.
    """

    outcome: str
    treated: str
    group: str
    share: str
    by_share: tuple[dict, ...]
    effects: tuple[dict, ...]
    naive: dict
    n: int
    n_groups: int
    level: float
    notes: tuple[str, ...] = field(default_factory=tuple)

    def to_frame(self, what: str = "effects", output="auto"):
        """``"effects"`` (the line-based summaries) or ``"by_share"``."""
        if what == "effects":
            return output_frame([dict(r) for r in self.effects], output, columns=EFFECT_COLUMNS)
        if what == "by_share":
            return output_frame([dict(r) for r in self.by_share], output, columns=SHARE_COLUMNS)
        raise ValueError(f"what must be 'effects' or 'by_share', got {what!r}")

    def to_dict(self, *, include_arrays=False):
        """A JSON-safe record of the tables."""
        return export_result(self, include_arrays=include_arrays)

    def effect(self, name: str) -> dict:
        """One row of ``effects``: ``"direct"``, ``"spillover"`` or ``"rollout"``."""
        for row in self.effects:
            if row["effect"] == name:
                return dict(row)
        raise KeyError(f"no effect {name!r}; the effects are "
                       f"{', '.join(r['effect'] for r in self.effects)}")

    def __repr__(self) -> str:
        return (f"SaturationEffects(outcome={self.outcome!r}, groups={self.n_groups}, "
                f"shares={len(self.by_share)})")

    def describe(self) -> str:
        """The findings in plain text."""
        pct = f"{self.level:.0%}"
        shares = ", ".join(f"{row['share']:g}" for row in self.by_share)
        lines = [
            f"Effect of {self.treated!r} on {self.outcome!r} in {self.n_groups} groups "
            f"randomized to treated shares {shares}.",
            f"Treated minus untreated over all groups: {self.naive['estimate']:.4g}. It mixes "
            "the direct effect with the spillover on the untreated and estimates neither.",
        ]
        words = {"direct": "Direct effect (treated minus untreated in the same group)",
                 "spillover": "Spillover on the untreated at full saturation",
                 "rollout": "Treating everyone against treating no one"}
        for row in self.effects:
            line = (f"{words[row['effect']]}: {row['estimate']:.4g} ({pct} interval "
                    f"{row['lower']:.4g} to {row['upper']:.4g})")
            if row["extrapolated"]:
                line += (f"; share {row['share']:g} is beyond the largest share in the "
                         "design, so this extends the line past the data")
            lines.append(line + ".")
        lines.append("Standard errors are clustered by group, with a t reference on "
                     f"{self.n_groups - 1} degrees of freedom. The estimates assume that "
                     "units affect only units in their own group.")
        lines.extend(self.notes)
        return "\n".join(lines)


def _cluster_ols(y, X, groups):
    """OLS with a CR1 covariance clustered by ``groups``."""
    xtx_inv = np.linalg.pinv(X.T @ X)
    beta = xtx_inv @ X.T @ y
    resid = y - X @ beta
    n, k = X.shape
    labels, index = np.unique(groups, return_inverse=True)
    g = labels.size
    scores = np.zeros((g, k))
    np.add.at(scores, index, X * resid[:, None])
    meat = scores.T @ scores
    scale = g / (g - 1) * (n - 1) / max(n - k, 1)
    return beta, scale * xtx_inv @ meat @ xtx_inv


def saturation_effects(data, outcome, treated, group, share=None, *, covariates=(),  # noqa: C901
                       level=0.95):
    """Direct and spillover effects in a design that randomizes treated shares.

    Parameters
    ----------
    data : frame with one row per unit.
    outcome : name of the numeric outcome column.
    treated : name of the unit's 0/1 treatment column.
    group : name of the column naming each unit's group (village, school).
    share : name of the column holding the group's assigned treated share,
        constant within a group. ``None`` uses the share of treated units
        observed in each group, which is only as good as its randomization.
    covariates : names of numeric baseline covariates, adjusted for linearly.
    level : coverage of the intervals.

    Returns
    -------
    SaturationEffects
    """
    from mboostrs._extrapolation import ExtrapolationWarning
    from mboostrs.cvrisk import _t_quantile

    level = check_unit_interval("level", level)
    y = np.asarray(read_column(data, outcome).values, dtype=float)
    t = np.asarray(read_column(data, treated).values, dtype=float)
    g = np.asarray(read_column(data, group).values, dtype=float)
    if np.isnan(y).any() or np.isnan(t).any() or np.isnan(g).any():
        raise ValueError("outcome, treatment and group must have no missing value")
    if not set(np.unique(t).tolist()) <= {0.0, 1.0}:
        raise ValueError(f"treatment {treated!r} must be 0/1")
    labels, gi = np.unique(g, return_inverse=True)
    n_groups = labels.size
    notes = []
    if share is None:
        counts = np.bincount(gi)
        s = (np.bincount(gi, weights=t) / counts)[gi]
        share_name = "(observed share)"
        notes.append("No assigned share was given, so each group's observed treated share "
                     "is used; read it as an assigned share only if it was randomized.")
    else:
        s = np.asarray(read_column(data, share).values, dtype=float)
        share_name = share
        if np.isnan(s).any() or (s < 0).any() or (s > 1).any():
            raise ValueError(f"share {share!r} must lie in [0, 1] with no missing value")
        spread = np.zeros(n_groups)
        np.maximum.at(spread, gi, np.abs(s - np.bincount(gi, weights=s)[gi]
                                         / np.bincount(gi)[gi]))
        if spread.max() > 1e-9:
            raise ValueError(f"share {share!r} must be constant within each group")
        observed = np.bincount(gi, weights=t) / np.bincount(gi)
        assigned = np.bincount(gi, weights=s) / np.bincount(gi)
        if np.any((assigned == 0) & (observed > 0)):
            raise ValueError("a group with share 0 has treated units")
    if n_groups < 4:
        raise ValueError("saturation_effects needs at least four groups")
    Z = (np.column_stack([np.asarray(read_column(data, c).values, dtype=float)
                          for c in covariates]) if covariates else np.empty((y.size, 0)))
    if np.isnan(Z).any():
        raise ValueError("covariates must have no missing value")
    Z = Z - Z.mean(axis=0) if Z.size else Z
    shares = np.unique(np.round(s, 12))
    has_control = bool(shares[0] == 0.0)
    if not has_control:
        notes.append("No group has share 0, so there is no pure control: spillovers and "
                     "total effects are not identified and only direct effects are reported.")
    dof = n_groups - 1
    crit = _t_quantile(0.5 + level / 2.0, dof)

    # Cell means of (share, treated) by one regression, so the covariance of
    # every contrast is clustered by group.
    cells = []
    for value in shares:
        at = np.isclose(s, value)
        for arm in (1.0, 0.0):
            if np.any(at & (t == arm)):
                cells.append((float(value), arm))
    D = np.column_stack([(np.isclose(s, v) & (t == arm)).astype(float) for v, arm in cells])
    beta, cov = _cluster_ols(y, np.column_stack([D, Z]) if Z.size else D, g)
    index = {cell: i for i, cell in enumerate(cells)}

    def contrast(weights):
        w = np.zeros(beta.size)
        for cell, weight in weights.items():
            w[index[cell]] += weight
        value = float(w @ beta)
        return value, float(math.sqrt(max(w @ cov @ w, 0.0)))

    by_share = []
    control = (0.0, 0.0) if has_control else None
    for value in shares:
        v = float(value)
        at = np.isclose(s, v)
        row = {"share": v, "groups": int(np.unique(gi[at]).size),
               "n_treated": int((at & (t == 1)).sum()),
               "n_untreated": int((at & (t == 0)).sum()),
               "mean_treated": float(y[at & (t == 1)].mean()) if np.any(at & (t == 1)) else math.nan,
               "mean_untreated": float(y[at & (t == 0)].mean()) if np.any(at & (t == 0)) else math.nan,
               "direct": math.nan, "direct_se": math.nan, "spillover": math.nan,
               "spillover_se": math.nan, "total": math.nan, "total_se": math.nan}
        if (v, 1.0) in index and (v, 0.0) in index:
            row["direct"], row["direct_se"] = contrast({(v, 1.0): 1.0, (v, 0.0): -1.0})
        if control is not None and v > 0:
            if (v, 0.0) in index:
                row["spillover"], row["spillover_se"] = contrast({(v, 0.0): 1.0, control: -1.0})
            weights = {control: -1.0}
            if (v, 1.0) in index:
                weights[(v, 1.0)] = v
            if (v, 0.0) in index:
                weights[(v, 0.0)] = weights.get((v, 0.0), 0.0) + (1 - v)
            row["total"], row["total_se"] = contrast(weights)
        by_share.append(row)

    # A line in the share: y = a + d t + b s + c s t.
    X = np.column_stack([np.ones_like(y), t, s, s * t])
    if Z.size:
        X = np.column_stack([X, Z])
    coef, vcov = _cluster_ols(y, X, g)
    top = float(shares.max())
    treated_shares = s[t == 1]
    mean_share = float(treated_shares.mean()) if treated_shares.size else top
    effects = []

    def line(name, w, at):
        value = float(w @ coef[:4])
        se = float(math.sqrt(max(w @ vcov[:4, :4] @ w, 0.0)))
        effects.append({"effect": name, "share": at, "estimate": value, "standard_error": se,
                        "lower": value - crit * se, "upper": value + crit * se,
                        "extrapolated": bool(at > top + 1e-12)})

    line("direct", np.array([0.0, 1.0, 0.0, mean_share]), mean_share)
    if has_control and top > 0:
        line("spillover", np.array([0.0, 0.0, 1.0, 0.0]), 1.0)
        line("rollout", np.array([0.0, 1.0, 1.0, 1.0]), 1.0)
        interaction = abs(coef[3]) / max(math.sqrt(vcov[3, 3]), 1e-300)
        if interaction > crit:
            notes.append("The direct effect changes with the share (the share-by-treatment "
                         "term is beyond its interval), so the direct effect at the mean "
                         "share does not hold at every share; read by_share.")
        if top < 1.0:
            warnings.warn(
                f"saturation_effects: the largest share in the design is {top:g}; the "
                "spillover at full saturation and the rollout effect extend the fitted "
                "line beyond it", ExtrapolationWarning, stacklevel=2)
    naive_value = float(y[t == 1].mean() - y[t == 0].mean()) if np.any(t == 1) else math.nan
    return SaturationEffects(
        outcome=outcome, treated=treated, group=group, share=share_name,
        by_share=tuple(by_share), effects=tuple(effects),
        naive={"estimate": naive_value}, n=int(y.size), n_groups=int(n_groups),
        level=level, notes=tuple(notes))
