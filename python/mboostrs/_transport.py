"""Applying a fitted effect to another population.

:meth:`mboostrs.causal.EffectModel.transport` averages a fitted conditional
effect ``tau(x)`` over the rows of a target population. The average is only
as good as ``tau`` at the target's covariate values, and part of the target
may lie where the source has few or no rows. The result therefore states,
next to the target average, how much of the target lies outside the source's
support, how much of the average those rows contribute, and what the average
is under two assumptions about them: the effect continues the fitted curve's
slope (``"allow"``), or it stays at its value at the edge of the source's
range (``"clip"``).
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from statistics import NormalDist

import numpy as np

from mboostrs._frame import column_names, read_column
from mboostrs._output import export_result, output_frame
from mboostrs._validate import check_unit_interval

__all__ = ["TransportResult", "transport"]


_TRANSPORT_ASSUMPTIONS = (
    "transportability: at the same values of the modifiers, the effect is the "
    "same in the source and the target population, so the modifiers capture "
    "every difference in the effect between them",
    "the source estimate's own assumptions (consistency, conditional "
    "exchangeability, positivity, no interference) hold in the source",
    "where the target lies outside the source's range, the effect follows the "
    "stated extrapolation; the data say nothing about it there",
)

ROW_COLUMNS = ("row", "estimate", "estimate_continued", "estimate_clipped",
               "outside_range", "outside_overlap")


@dataclass(frozen=True)
class TransportResult:
    """The average of a fitted effect over a target population.

    ``estimate`` is the target average under ``extrapolation``.
    ``scenarios`` gives it under both extrapolations, ``"continued"`` (the
    fitted curve's slope continues past the source's range) and
    ``"clipped"`` (the effect stays at its value at the edge), each with the
    contribution of the rows outside the source's range. ``inside`` is the
    average over the target rows inside the range. ``share_outside_range``
    is the share of target rows with a modifier outside the source's range;
    it is a statement about covariate support, which ``share_outside_overlap``
    (the treatment propensity) is not.
    """

    estimate: float
    standard_error: float | None
    interval: tuple[float, float] | None
    level: float
    extrapolation: str
    n_target: int
    share_outside_range: float
    share_outside_overlap: float | None
    outside_by_modifier: dict
    scenarios: dict
    inside: dict
    source_average: float
    rows: tuple[dict, ...] = ()
    assumptions: tuple[str, ...] = _TRANSPORT_ASSUMPTIONS
    notes: tuple[str, ...] = field(default_factory=tuple)

    def to_frame(self, output="auto"):
        """One row per target row: the effect under each extrapolation and
        the support flags."""
        return output_frame([dict(r) for r in self.rows], output, columns=ROW_COLUMNS)

    def to_dict(self, *, include_arrays=False):
        """A JSON-safe record; the per-row table only on request."""
        return export_result(self, include_arrays=include_arrays, arrays=("rows",))

    def __repr__(self) -> str:
        interval = ("" if self.interval is None
                    else f", interval=({self.interval[0]:.4g}, {self.interval[1]:.4g})")
        return (f"TransportResult(estimate={self.estimate:.4g}{interval}, "
                f"share_outside_range={self.share_outside_range:.3g}, "
                f"n_target={self.n_target})")

    def describe(self) -> str:
        """The target average, how much of it is extrapolation, and the
        assumptions it rests on."""
        cont, clip = self.scenarios["continued"], self.scenarios["clipped"]
        lines = [
            f"Average effect over the {self.n_target} target rows: "
            f"{self.estimate:.4g} with the effect {self._words(self.extrapolation)}"
            + ("" if self.interval is None else
               f" ({self.level:.0%} interval {self.interval[0]:.4g} to "
               f"{self.interval[1]:.4g}, given the fitted nuisances)")
            + f". The source average is {self.source_average:.4g}.",
            f"{self.share_outside_range:.1%} of the target rows have a modifier "
            "outside the source's range"
            + (": " + ", ".join(f"{name} {share:.1%}" for name, share in
                                self.outside_by_modifier.items() if share > 0)
               if self.share_outside_range > 0 else "") + ".",
        ]
        if self.share_outside_range > 0:
            lines.append(
                f"Those rows contribute {cont['outside_contribution']:.4g} of the "
                f"average if the fitted slope continues (average {cont['estimate']:.4g}) "
                f"and {clip['outside_contribution']:.4g} if the effect stays at its "
                f"value at the edge (average {clip['estimate']:.4g}). The data do not "
                "choose between the two. Over the target rows inside the range the "
                f"average is {self.inside['estimate']:.4g} ({self.inside['n']} rows).")
        if self.share_outside_overlap is not None:
            lines.append(
                f"{self.share_outside_overlap:.1%} of the target rows have an estimated "
                "propensity outside the overlap bounds. That flag concerns treatment "
                "assignment in the source; a row can be inside the overlap bounds and "
                "still outside the source's covariate range.")
        lines.extend(self.notes)
        lines.append("Assumes: " + "; ".join(self.assumptions) + ".")
        return "\n".join(lines)

    @staticmethod
    def _words(extrapolation):
        return ("held at its value at the edge of the source's range"
                if extrapolation == "clip"
                else "continuing the fitted slope past the source's range")


def _weights(weights, n):
    if weights is None:
        return np.full(n, 1.0 / n)
    w = np.asarray(weights, dtype=float).ravel()
    if w.size != n or np.any(~np.isfinite(w)) or np.any(w < 0) or w.sum() <= 0:
        raise ValueError(f"weights must be {n} non-negative finite values with a "
                         "positive sum")
    return w / w.sum()


def _tau(model, target, extrapolation):
    """The fitted effect at the target rows, without the range warnings that
    the result reports in its own fields."""
    from mboostrs._extrapolation import ExtrapolationWarning

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExtrapolationWarning)
        return np.asarray(model.predict(target, extrapolation=extrapolation,
                                        output="numpy"), dtype=float).ravel()


def _outside(model, inputs, n):
    """Per row, and per modifier, whether a modifier lies outside the range
    the effect's spline was fitted on. None when the fitted effect records no
    ranges (a tree effect is flat beyond its data, so it has none to check)."""
    from mboostrs.selection import _range_rows

    ranges = getattr(model.model, "_ranges", None)
    if not ranges:
        return None, {}
    any_outside = np.zeros(n, dtype=bool)
    by_name = {}
    for row, values in _range_rows(ranges, inputs):
        with np.errstate(invalid="ignore"):
            mask = (values < row.train_low) | (values > row.train_high)
        by_name[row.variable] = mask
        any_outside |= mask
    return any_outside, by_name


def _refit_mean_se(model, target, w, extrapolation):
    """The weighted target mean of one smooth fit's ``tau`` and its standard
    error from the second stage's covariance."""
    from mboostrs._extrapolation import ExtrapolationWarning
    from mboostrs.selection import _apply_range_policy, _range_rows
    from mboostrs.uncertainty import constrained_design_matrix

    refit = model.model
    inputs = model._model_inputs(target)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExtrapolationWarning)
        inputs = _apply_range_policy(_range_rows(refit._ranges, inputs), inputs,
                                     extrapolation)
    x_star = constrained_design_matrix(refit, inputs)
    a = w @ x_star
    mean = float(w @ _tau(model, target, extrapolation))
    return mean, float(math.sqrt(max(a @ refit.vcov("bayesian") @ a, 0.0)))


def _mean_se(model, target, w, extrapolation):
    """Standard error of the weighted target mean of ``tau``, conditional on
    the nuisances, or None when the fit has no covariance or draws for it.
    It follows the fit's ``interval_method``, as the per-row intervals of
    :meth:`EffectModel.predict` do."""
    from mboostrs.selection import GamRefit

    method = model.interval_method
    if method == "bootstrap" and model.interval_fits:
        means = np.array([float(w @ _tau(f, target, extrapolation))
                          for f in model.interval_fits])
        return float(np.std(means, ddof=1))
    if method == "repeats" and model.interval_fits and isinstance(model.model, GamRefit):
        # The median rule of Chernozhukov et al. (2018), as predict uses it.
        parts = [_refit_mean_se(f, target, w, extrapolation)
                 for f in (model, *model.interval_fits)]
        means = np.array([m for m, _ in parts])
        center = float(np.median(means))
        return float(math.sqrt(np.median([se * se + (m - center) ** 2
                                          for m, se in parts])))
    if method == "second_stage_bootstrap" and model.second_stage is not None:
        from mboostrs._extrapolation import ExtrapolationWarning

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ExtrapolationWarning)
            draws = np.asarray(model._second_stage_draws(target, extrapolation))
        return float(np.std(draws @ w, ddof=1))
    if method == "refit" and isinstance(model.model, GamRefit):
        return _refit_mean_se(model, target, w, extrapolation)[1]
    return None


def transport(model, target, *, extrapolation=None, level=0.95, weights=None):
    """Average a fitted effect over a target population, with its support.

    See :meth:`mboostrs.causal.EffectModel.transport`.
    """
    from mboostrs.selection import GamRefit

    level = check_unit_interval("level", level)
    if extrapolation is None:
        extrapolation = "clip" if isinstance(model.model, GamRefit) else "allow"
    if extrapolation not in ("clip", "allow"):
        raise ValueError(f"extrapolation must be 'clip' or 'allow', got {extrapolation!r}")
    names = column_names(target)
    missing = [m for m in model.modifiers if m not in names]
    if missing:
        raise ValueError(f"the target rows lack the effect modifiers {missing}")
    n = len(read_column(target, model.modifiers[0]).values)
    if n == 0:
        raise ValueError("the target has no rows")
    w = _weights(weights, n)
    continued = _tau(model, target, "allow")
    clipped = _tau(model, target, "clip")
    inputs = model._model_inputs(target)
    outside, by_name = _outside(model, inputs, n)
    notes = []
    if outside is None:
        notes.append("the fitted effect is a tree, which is flat beyond the source's "
                     "data, so no range check applies and both extrapolations agree")
        outside = np.zeros(n, dtype=bool)
    outside_overlap = None
    if model.propensity_model is not None and all(c in names for c in model.spec.covariates):
        from mboostrs.causal import _propensity_of

        e = _propensity_of(model.propensity_model, model.spec, target)
        lower, upper = model.overlap_bounds
        outside_overlap = (e < lower) | (e > upper)

    def scenario(tau):
        return {"estimate": float(w @ tau),
                "outside_contribution": float(w @ np.where(outside, tau, 0.0))}

    scenarios = {"continued": scenario(continued), "clipped": scenario(clipped)}
    chosen = continued if extrapolation == "allow" else clipped
    estimate = float(w @ chosen)
    se = _mean_se(model, target, w, extrapolation)
    interval = None
    if se is not None:
        z = NormalDist().inv_cdf(0.5 + level / 2.0)
        interval = (estimate - z * se, estimate + z * se)
    else:
        notes.append(f"no interval: interval_method={model.interval_method!r} with "
                     f"terms={model.terms!r} gives no covariance for an average over "
                     "new rows")
    inside_w = w * ~outside
    inside = {"n": int((~outside).sum()),
              "estimate": (float(inside_w @ chosen / inside_w.sum())
                           if inside_w.sum() > 0 else float("nan"))}
    rows = tuple(
        {"row": i, "estimate": float(chosen[i]),
         "estimate_continued": float(continued[i]),
         "estimate_clipped": float(clipped[i]),
         "outside_range": bool(outside[i]),
         "outside_overlap": None if outside_overlap is None else bool(outside_overlap[i])}
        for i in range(n))
    return TransportResult(
        estimate=estimate, standard_error=se, interval=interval, level=level,
        extrapolation=extrapolation, n_target=n,
        share_outside_range=float(w @ outside),
        share_outside_overlap=None if outside_overlap is None else float(w @ outside_overlap),
        outside_by_modifier={name: float(w @ mask) for name, mask in by_name.items()},
        scenarios=scenarios, inside=inside, source_average=float(np.mean(model.tau)),
        rows=rows, notes=tuple(notes))
