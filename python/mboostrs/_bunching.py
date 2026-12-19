"""Bunching at a threshold: excess mass below a notch or at a kink.

When crossing a threshold of a chosen quantity costs something (a tax notch
at an income of 50,000, an eligibility limit, a kink in a schedule), some
units move to just below it. Their distribution then shows a spike of excess
mass below the threshold and, for a notch, a hole of missing mass above it.
:func:`bunching` estimates both against a counterfactual distribution: a
polynomial fitted to the bin counts outside an excluded region around the
threshold (Chetty et al. 2011; Kleven and Waseem 2013).

* The lower end of the excluded region is the first of the contiguous bins
  below the threshold whose counts exceed a provisional counterfactual by
  more than two Poisson standard errors, unless given.
* For a notch, the upper end is the smallest one at which the missing mass
  above the threshold reaches the excess mass below it: the units in the
  spike came from the hole. For a kink there is no hole, and the region is
  the contiguous excess bins on both sides.

Intervals come from a bootstrap over rows, with the region's lower end held
fixed and its upper end chosen again in each replicate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from mboostrs._frame import read_column
from mboostrs._output import export_result, output_frame
from mboostrs._validate import check_int_at_least, check_unit_interval

__all__ = ["BunchingResult", "bunching"]

BIN_COLUMNS = ("lower", "upper", "count", "counterfactual", "excluded")


@dataclass(frozen=True)
class BunchingResult:
    """Excess and missing mass at a threshold, with the counterfactual.

    ``excess`` is the number of units above the counterfactual in the
    excluded bins below the threshold (around it, for a kink) and
    ``missing`` the number below it in the excluded bins above the threshold
    (notch only). ``excess_ratio`` is the excess divided by the
    counterfactual count of one bin at the threshold: how many bins' worth
    of units bunch. ``shifted_share`` is the excess as a share of the
    counterfactual count in the excluded region above the threshold: the
    share of units there that moved (notch only). ``excluded`` is the
    region left out of the counterfactual fit, and ``bins`` the counts and
    the counterfactual of every bin.
    """

    column: str
    threshold: float
    kind: str
    bin_width: float
    excluded: tuple[float, float]
    excess: dict
    missing: dict | None
    excess_ratio: dict
    shifted_share: dict | None
    degree: int
    bins: tuple[dict, ...]
    n: int
    level: float
    n_boot: int
    notes: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self):
        if not self.bins:
            raise ValueError("BunchingResult holds the bins its counterfactual was fitted to")

    def to_frame(self, output="auto"):
        """The bins with their counts and the counterfactual."""
        return output_frame([dict(r) for r in self.bins], output, columns=BIN_COLUMNS)

    def to_dict(self, *, include_arrays=False):
        """A JSON-safe record of the estimates and the bins."""
        return export_result(self, include_arrays=include_arrays)

    def __repr__(self) -> str:
        return (f"BunchingResult(threshold={self.threshold:g}, kind={self.kind!r}, "
                f"excess={self.excess['estimate']:.4g})")

    def describe(self) -> str:
        """The findings in plain text."""
        pct = f"{self.level:.0%}"
        lo, hi = self.excluded
        e = self.excess
        lines = [
            f"Bunching in {self.column!r} at the {self.kind} at {self.threshold:g}, against "
            f"a degree-{self.degree} polynomial fitted to {self.bin_width:g}-wide bins outside "
            f"[{lo:g}, {hi:g}].",
            f"Excess units {'below' if self.kind == 'notch' else 'around'} the threshold: "
            f"{e['estimate']:.0f} ({pct} interval {e['lower']:.0f} to {e['upper']:.0f}), "
            f"{self.excess_ratio['estimate']:.3g} times the counterfactual count of one bin "
            "there.",
        ]
        if self.missing is not None and self.shifted_share is not None:
            m, s = self.missing, self.shifted_share
            lines.append(
                f"Missing units between {self.threshold:g} and {hi:g}: {m['estimate']:.0f} "
                f"({pct} interval {m['lower']:.0f} to {m['upper']:.0f}); about "
                f"{s['estimate']:.1%} of the units the counterfactual puts there moved below "
                "the threshold.")
        lines.append("The counterfactual is the polynomial's shape carried across the "
                     "excluded region; a different degree or bin width can move the "
                     "estimates, so compare a few.")
        lines.extend(self.notes)
        return "\n".join(lines)


def _counterfactual(mids, counts, excluded, degree, centre, scale):
    """Polynomial in the bin midpoint fitted to the bins outside ``excluded``."""
    z = (mids - centre) / scale
    X = np.vander(z, degree + 1, increasing=True)
    keep = ~excluded
    beta = np.linalg.lstsq(X[keep], counts[keep], rcond=None)[0]
    return X @ beta


def _excess_run(mids, counts, fit, threshold, kind):
    """The contiguous bins just below the threshold (and, for a kink, just
    above it) whose counts exceed ``fit`` by more than two Poisson standard
    errors; returns the indices of the first and one past the last."""
    excess = counts - fit > 2 * np.sqrt(np.maximum(fit, 1.0))
    first_above = int(np.searchsorted(mids, threshold))
    start = first_above - 1
    while start > 0 and excess[start - 1]:
        start -= 1
    end = first_above
    if kind == "kink":
        end = first_above + 1
        while end < mids.size and excess[end - 1] and excess[end]:
            end += 1
    return start, end


def _upper_end(mids, counts, edges, threshold, z_low, degree, centre, scale):
    """For a notch: the smallest upper end at which the missing mass above the
    threshold reaches the excess mass below it, or, if none does, the one at
    which it comes closest."""
    below = mids < threshold
    best = None
    for top in edges[(edges > threshold)][1:]:
        excluded = (mids >= z_low) & (mids < top)
        if mids.size - excluded.sum() < degree + 3:
            break
        fit = _counterfactual(mids, counts, excluded, degree, centre, scale)
        excess = float(np.sum((counts - fit)[excluded & below]))
        missing = float(np.sum((fit - counts)[excluded & ~below]))
        if missing >= excess:
            return float(top), True
        if best is None or missing - excess > best[1]:
            best = (float(top), missing - excess)
    if best is None:
        raise ValueError("the bins leave too few points outside the excluded region to fit "
                         "the counterfactual; widen the window or lower the degree")
    return best[0], False


def _estimate(values, threshold, kind, b, lo_edge, hi_edge, degree, z_low, z_high):
    """Counts, counterfactual and region for one sample.

    Returns (edges, counts, fit, z_low, z_high, excess, missing, at_threshold,
    converged).
    """
    k_lo = math.floor((lo_edge - threshold) / b)
    k_hi = math.ceil((hi_edge - threshold) / b)
    edges = threshold + np.arange(k_lo, k_hi + 1) * b
    counts = np.histogram(values, bins=edges)[0].astype(float)
    mids = edges[:-1] + b / 2
    centre, scale = threshold, max(abs(edges[0] - threshold), abs(edges[-1] - threshold))
    below = mids < threshold
    converged = True
    find_low, find_high = z_low is None, z_high is None
    if find_low:
        # Start from a fit without ten bins on each side, then alternate:
        # the excess run gives the lower end, the lower end gives the upper
        # end, and the fit without both gives the excess run again.
        excluded = np.abs(mids - threshold) < 10 * b
        for _ in range(6):
            fit = _counterfactual(mids, counts, excluded, degree, centre, scale)
            start, end = _excess_run(mids, counts, fit, threshold, kind)
            new_low = float(edges[start])
            if kind == "kink":
                new_high = float(edges[end]) if find_high else z_high
            elif find_high:
                new_high, converged = _upper_end(mids, counts, edges, threshold, new_low,
                                                 degree, centre, scale)
            else:
                new_high = z_high
            if new_low == z_low and new_high == z_high:
                break
            z_low, z_high = new_low, new_high
            excluded = (mids >= z_low) & (mids < z_high)
    elif find_high:
        if kind == "kink":
            raise ValueError("for a kink, give both ends of excluded or neither")
        z_high, converged = _upper_end(mids, counts, edges, threshold, z_low, degree,
                                       centre, scale)
    excluded = (mids >= z_low) & (mids < z_high)
    if mids.size - excluded.sum() < degree + 3:
        raise ValueError("the bins leave too few points outside the excluded region to fit "
                         "the counterfactual; widen the window or lower the degree")
    fit = _counterfactual(mids, counts, excluded, degree, centre, scale)
    if kind == "kink":
        excess = float(np.sum((counts - fit)[excluded]))
        return edges, counts, fit, z_low, z_high, excess, None, float(np.mean(fit[excluded])), True
    spike = excluded & below
    excess = float(np.sum((counts - fit)[spike]))
    missing = float(np.sum((fit - counts)[excluded & ~below]))
    at = float(np.mean(fit[spike])) if spike.any() else math.nan
    return edges, counts, fit, z_low, z_high, excess, missing, at, converged


def bunching(data, column, threshold, *, kind="notch", bin_width=None, window=None,  # noqa: C901
             degree=7, excluded=None, level=0.95, n_boot=200, seed=0):
    """Excess mass below a notch, or at a kink, against a polynomial counterfactual.

    Parameters
    ----------
    data : frame with one row per unit.
    column : name of the numeric quantity units choose (income, hours, price).
    threshold : where crossing becomes costly. Bins are aligned so that it
        is a bin edge.
    kind : ``"notch"`` (a jump in cost: excess mass below the threshold and
        missing mass above it) or ``"kink"`` (a change in slope: excess mass
        around the threshold and no hole).
    bin_width : width of the bins; by default the window divided into 120.
    window : ``(low, high)``, the range of ``column`` binned and fitted; by
        default its 1st to 99th percentiles.
    degree : degree of the counterfactual polynomial.
    excluded : ``(low, high)``, the region left out of the counterfactual fit.
        By default its lower end is found from the data and, for a notch, its
        upper end is where the missing mass reaches the excess mass.
    level : coverage of the bootstrap intervals.
    n_boot : bootstrap replicates over rows.
    seed : seed of the bootstrap.

    Returns
    -------
    BunchingResult
    """
    if kind not in ("notch", "kink"):
        raise ValueError(f"kind must be 'notch' or 'kink', got {kind!r}")
    level = check_unit_interval("level", level)
    n_boot = check_int_at_least("n_boot", n_boot, 20)
    degree = check_int_at_least("degree", degree, 1)
    values = np.asarray(read_column(data, column).values, dtype=float)
    values = values[np.isfinite(values)]
    threshold = float(threshold)
    if window is None:
        lo_edge, hi_edge = (float(v) for v in np.quantile(values, [0.01, 0.99]))
    else:
        lo_edge, hi_edge = (float(v) for v in window)
    if not lo_edge < threshold < hi_edge:
        raise ValueError(f"threshold {threshold:g} must lie inside the window "
                         f"({lo_edge:g}, {hi_edge:g})")
    b = float(bin_width) if bin_width is not None else (hi_edge - lo_edge) / 120.0
    if not b > 0:
        raise ValueError("bin_width must be positive")
    z_low = z_high = None
    if excluded is not None:
        z_low, z_high = (float(v) for v in excluded)
        if not z_low < threshold < z_high:
            raise ValueError("excluded must be (low, high) around the threshold")
    inside = values[(values >= lo_edge) & (values < hi_edge)]
    given_high = z_high is not None
    edges, counts, fit, z_low, z_high, excess, missing, at, converged = _estimate(
        inside, threshold, kind, b, lo_edge, hi_edge, degree, z_low, z_high)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        sample = inside[rng.integers(0, inside.size, inside.size)]
        try:
            res = _estimate(sample, threshold, kind, b, lo_edge, hi_edge, degree, z_low,
                            z_high if (given_high or kind == "kink") else None)
        except ValueError:
            continue
        r_excess, r_missing, r_at = res[5], res[6], res[7]
        mids = res[0][:-1] + b / 2
        above = (mids >= threshold) & (mids < res[4])
        cf_above = float(np.sum(res[2][above])) if kind == "notch" else math.nan
        draws.append((r_excess, r_missing if r_missing is not None else math.nan,
                      r_excess / r_at if r_at > 0 else math.nan,
                      r_excess / cf_above if cf_above and cf_above > 0 else math.nan))
    draws = np.array(draws)
    alpha = 1 - level

    def summary(value, i):
        col = draws[:, i] if draws.size else np.array([math.nan])
        col = col[np.isfinite(col)]
        if col.size < 10:
            return {"estimate": value, "standard_error": math.nan, "lower": math.nan,
                    "upper": math.nan}
        return {"estimate": value, "standard_error": float(np.std(col, ddof=1)),
                "lower": float(np.quantile(col, alpha / 2)),
                "upper": float(np.quantile(col, 1 - alpha / 2))}

    mids = edges[:-1] + b / 2
    region = (mids >= z_low) & (mids < z_high)
    above = region & (mids >= threshold)
    cf_above = float(np.sum(fit[above]))
    notes = []
    if kind == "notch" and not converged:
        notes.append("The missing mass above the threshold never reached the excess below "
                     "it, so the excluded region ends where they come closest; some "
                     "bunchers may come from beyond the window, or the lower end may be "
                     "too low.")
    if excess <= 0:
        notes.append("There is no excess mass at the threshold.")
    bins = tuple({"lower": float(edges[i]), "upper": float(edges[i + 1]),
                  "count": float(counts[i]), "counterfactual": float(fit[i]),
                  "excluded": bool(region[i])} for i in range(mids.size))
    return BunchingResult(
        column=column, threshold=threshold, kind=kind, bin_width=b,
        excluded=(float(z_low), float(z_high)), excess=summary(excess, 0),
        missing=summary(missing, 1) if kind == "notch" else None,
        excess_ratio=summary(excess / at if at > 0 else math.nan, 2),
        shifted_share=(summary(excess / cf_above if cf_above > 0 else math.nan, 3)
                       if kind == "notch" else None),
        degree=int(degree), bins=bins, n=int(values.size), level=level,
        n_boot=int(len(draws)), notes=tuple(notes))
