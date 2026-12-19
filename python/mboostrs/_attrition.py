"""Bounds on a randomized effect when outcomes go missing at different rates.

When a trial loses more outcomes in one arm than the other, the responders
in the two arms are no longer comparable, and their difference is not the
effect. Adjusting for covariates (``aipw(..., outcome_missing="ipw")``)
assumes the outcomes are missing at random given those covariates, which
the data cannot check. :func:`attrition_bounds` reports what randomization
alone, with weaker assumptions, still says:

* Lee bounds: under monotonicity (treatment can only raise, or only lower,
  each unit's chance of responding), trimming the arm with the higher
  response rate by the excess share, from the top and then from the bottom,
  bounds the effect among units who would respond under either arm;
* Manski bounds: with only a known range for the outcome, filling every
  missing outcome with the smallest and then the largest possible value
  bounds the average effect over everyone;
* the tipping point: how far the missing outcomes in one arm would have to
  sit from that arm's responders for the effect to be zero.

No model is fitted; the bounds are arithmetic on sorted outcomes, and their
intervals come from a bootstrap stratified by arm.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from mboostrs._frame import read_column
from mboostrs._output import export_result, output_frame
from mboostrs._validate import check_int_at_least, check_unit_interval

__all__ = ["AttritionBounds", "attrition_bounds"]

BOUND_COLUMNS = ("bound", "lower", "upper", "ci_lower", "ci_upper", "assumption")


@dataclass(frozen=True)
class AttritionBounds:
    """Responder difference, Lee and Manski bounds, and the tipping point.

    ``response`` gives each arm's size, responders and response rate.
    ``naive`` is the difference in mean outcome between responders, which
    is the effect only if outcomes are missing completely at random. ``lee``
    bounds the effect among units who would respond in either arm, under
    monotonicity; ``trimmed_arm`` and ``trimmed_share`` say which arm was
    trimmed and by how much. ``manski`` bounds the average effect over every
    unit, given only that outcomes lie in ``support``. Each bound carries an
    interval that covers the whole identified set with probability at least
    ``level``. ``tipping`` gives, for each arm, the shift of its missing
    outcomes away from its responders' mean that would make the effect zero.
    """

    outcome: str
    treatment: str
    response: tuple[dict, ...]
    naive: dict
    lee: dict
    manski: dict
    support: tuple[float, float]
    tipping: dict
    n: int
    level: float
    n_boot: int
    notes: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self):
        for name in ("lee", "manski"):
            bound = getattr(self, name)
            missing = [k for k in ("lower", "upper", "ci_lower", "ci_upper") if k not in bound]
            if missing:
                raise ValueError(f"the {name} bound lacks {', '.join(missing)}; "
                                 "AttritionBounds always holds both bounds")
        if len(self.response) != 2:
            raise ValueError("AttritionBounds needs the response of both arms")

    def to_frame(self, output="auto"):
        """The two bounds as a frame, one row each."""
        rows = [{"bound": "lee", **_pick(self.lee), "assumption": "monotone response"},
                {"bound": "manski", **_pick(self.manski),
                 "assumption": "outcome within support"}]
        return output_frame(rows, output, columns=BOUND_COLUMNS)

    def to_dict(self, *, include_arrays=False):
        """A JSON-safe record of the bounds."""
        return export_result(self, include_arrays=include_arrays)

    def shift(self, treated: float = 0.0, control: float = 0.0) -> float:
        """The effect if the missing outcomes of each arm sit ``treated`` and
        ``control`` away from that arm's responders' mean."""
        r1, r0 = self.response[1], self.response[0]
        return float(r1["mean"] + (1 - r1["rate"]) * treated
                     - r0["mean"] - (1 - r0["rate"]) * control)

    def __repr__(self) -> str:
        return (f"AttritionBounds(lee=[{self.lee['lower']:.4g}, {self.lee['upper']:.4g}], "
                f"manski=[{self.manski['lower']:.4g}, {self.manski['upper']:.4g}])")

    def describe(self) -> str:
        """The findings in plain text."""
        pct = f"{self.level:.0%}"
        r0, r1 = self.response
        lee, man, tip = self.lee, self.manski, self.tipping
        lines = [
            f"Outcome {self.outcome!r} observed for {r1['rate']:.1%} of the treated and "
            f"{r0['rate']:.1%} of the controls.",
            f"Difference between responders: {self.naive['estimate']:.4g}. It is the effect "
            "only if outcomes are missing completely at random.",
            f"Lee bounds, for units who would respond in either arm, assuming treatment "
            f"moves every unit's response the same way: {lee['lower']:.4g} to "
            f"{lee['upper']:.4g} ({pct} interval {lee['ci_lower']:.4g} to "
            f"{lee['ci_upper']:.4g}); the {lee['trimmed_arm']} arm was trimmed by "
            f"{lee['trimmed_share']:.1%}.",
            f"Manski bounds, for everyone, assuming only that outcomes lie in "
            f"[{self.support[0]:.4g}, {self.support[1]:.4g}]: {man['lower']:.4g} to "
            f"{man['upper']:.4g} ({pct} interval {man['ci_lower']:.4g} to "
            f"{man['ci_upper']:.4g}).",
            f"The effect is zero if the treated arm's missing outcomes average "
            f"{tip['treated']:+.4g} from its responders, or the control arm's "
            f"{tip['control']:+.4g} from its responders.",
        ]
        if lee["lower"] <= 0 <= lee["upper"]:
            lines.append("The Lee bounds include zero: the trial alone does not sign the "
                         "effect. A point estimate needs an assumption about why outcomes "
                         "are missing, such as missing at random given covariates "
                         "(aipw with outcome_missing='ipw').")
        lines.extend(self.notes)
        return "\n".join(lines)


def _pick(bound):
    return {k: bound[k] for k in ("lower", "upper", "ci_lower", "ci_upper")}


def _trimmed_mean(sorted_values, share, top):
    """Mean after dropping ``share`` of the values from the top or bottom,
    with the boundary value weighted fractionally."""
    n = sorted_values.size
    keep = n * (1 - share)
    whole = int(math.floor(keep))
    part = keep - whole
    values = sorted_values if top else sorted_values[::-1]
    total = values[:whole].sum() + (part * values[whole] if whole < n and part > 0 else 0.0)
    return float(total / keep)


def _bounds(y, t, r, lo, hi):
    """(naive, lee lower, lee upper, manski lower, manski upper, trimmed arm, share)."""
    out = {}
    for arm in (0, 1):
        rows = t == arm
        out[arm] = (r[rows].mean(), np.sort(y[rows & r]))
    (q0, y0), (q1, y1) = out[0], out[1]
    m0, m1 = float(y0.mean()), float(y1.mean())
    naive = m1 - m0
    if q1 >= q0:
        share = (q1 - q0) / q1
        lee_lo = _trimmed_mean(y1, share, top=True) - m0
        lee_hi = _trimmed_mean(y1, share, top=False) - m0
        arm = "treated"
    else:
        share = (q0 - q1) / q0
        lee_lo = m1 - _trimmed_mean(y0, share, top=False)
        lee_hi = m1 - _trimmed_mean(y0, share, top=True)
        arm = "control"
    man_lo = (q1 * m1 + (1 - q1) * lo) - (q0 * m0 + (1 - q0) * hi)
    man_hi = (q1 * m1 + (1 - q1) * hi) - (q0 * m0 + (1 - q0) * lo)
    return naive, lee_lo, lee_hi, man_lo, man_hi, arm, share


def attrition_bounds(data, outcome, treatment, *, observed=None, support=None,  # noqa: C901
                     level=0.95, n_boot=999, seed=0):
    """Bound a randomized effect when outcomes are missing at different rates.

    Parameters
    ----------
    data : frame with one row per randomized unit, responders or not.
    outcome : name of the outcome column; a missing value marks a unit whose
        outcome was not observed, unless ``observed`` is given.
    treatment : name of the randomized 0/1 treatment column.
    observed : name of a 0/1 column marking the units whose outcome was
        observed; by default, the rows where ``outcome`` is not missing.
    support : ``(low, high)``, the smallest and largest values the outcome
        can take, for the Manski bounds. By default the smallest and largest
        observed outcome, which can be narrower than the truth; give the
        real range when it is known (0 and 100 for a percentage score).
    level : coverage of the intervals.
    n_boot : bootstrap replicates, resampled within each arm.
    seed : seed of the bootstrap.

    Returns
    -------
    AttritionBounds
    """
    level = check_unit_interval("level", level)
    n_boot = check_int_at_least("n_boot", n_boot, 50)
    y = np.asarray(read_column(data, outcome).values, dtype=float)
    t = np.asarray(read_column(data, treatment).values, dtype=float)
    if np.isnan(t).any() or not set(np.unique(t).tolist()) <= {0.0, 1.0}:
        raise ValueError(f"treatment {treatment!r} must be 0/1 with no missing value")
    t = t.astype(int)
    if observed is None:
        r = ~np.isnan(y)
    else:
        rv = np.asarray(read_column(data, observed).values, dtype=float)
        if np.isnan(rv).any() or not set(np.unique(rv).tolist()) <= {0.0, 1.0}:
            raise ValueError(f"observed {observed!r} must be 0/1 with no missing value")
        r = rv == 1
        if np.isnan(y[r]).any():
            raise ValueError(f"{outcome!r} is missing on rows that {observed!r} marks observed")
    for arm in (0, 1):
        if (r & (t == arm)).sum() < 2:
            raise ValueError("each arm needs at least two observed outcomes")
    notes = []
    observed_lo, observed_hi = float(np.min(y[r])), float(np.max(y[r]))
    if support is None:
        lo, hi = observed_lo, observed_hi
        notes.append("The Manski bounds use the observed outcome range as the support; "
                     "if the outcome can fall outside it, pass support= and the bounds widen.")
    else:
        lo, hi = (float(v) for v in support)
        if not lo < hi:
            raise ValueError("support must be (low, high) with low < high")
        if observed_lo < lo or observed_hi > hi:
            raise ValueError(f"observed outcomes fall outside support ({lo:g}, {hi:g})")
    y = np.where(r, y, 0.0)
    est = _bounds(y, t, r, lo, hi)
    rng = np.random.default_rng(seed)
    index = [np.flatnonzero(t == arm) for arm in (0, 1)]
    draws = np.empty((n_boot, 5))
    kept = 0
    for _ in range(n_boot):
        rows = np.concatenate([rng.choice(ix, ix.size) for ix in index])
        if any((r[rows] & (t[rows] == arm)).sum() < 1 for arm in (0, 1)):
            continue
        draws[kept] = _bounds(y[rows], t[rows], r[rows], lo, hi)[:5]
        kept += 1
    draws = draws[:kept]
    alpha = 1 - level
    sd_naive = float(np.std(draws[:, 0], ddof=1))
    z = _normal_quantile(1 - alpha / 2)

    def bound(i_lo, i_hi):
        # One-sided percentiles at each end: the pair covers the identified set
        # with probability at least ``level``.
        return {"lower": float(est[i_lo]), "upper": float(est[i_hi]),
                "ci_lower": float(np.quantile(draws[:, i_lo], alpha / 2)),
                "ci_upper": float(np.quantile(draws[:, i_hi], 1 - alpha / 2))}

    lee = {**bound(1, 2), "trimmed_arm": est[5], "trimmed_share": float(est[6])}
    manski = bound(3, 4)
    response = []
    for arm in (0, 1):
        rows = t == arm
        response.append({"arm": arm, "n": int(rows.sum()), "responders": int(r[rows].sum()),
                         "rate": float(r[rows].mean()),
                         "mean": float(y[rows & r].mean())})
    r0, r1 = response
    tipping = {
        "treated": (-est[0] / (1 - r1["rate"])) if r1["rate"] < 1 else math.nan,
        "control": (est[0] / (1 - r0["rate"])) if r0["rate"] < 1 else math.nan,
    }
    gap = abs(r1["rate"] - r0["rate"])
    if gap < 0.01:
        notes.append("The response rates differ by less than one point, so the Lee "
                     "bounds are close to the responder difference.")
    return AttritionBounds(
        outcome=outcome, treatment=treatment, response=tuple(response),
        naive={"estimate": float(est[0]), "standard_error": sd_naive,
               "lower": float(est[0] - z * sd_naive), "upper": float(est[0] + z * sd_naive)},
        lee=lee, manski=manski, support=(lo, hi), tipping=tipping, n=int(y.size),
        level=level, n_boot=int(kept), notes=tuple(notes))


def _normal_quantile(p):
    from statistics import NormalDist

    return NormalDist().inv_cdf(p)
