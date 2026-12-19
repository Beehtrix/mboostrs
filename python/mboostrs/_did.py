"""Difference-in-differences for a treatment adopted at different times.

:func:`did` estimates group-time average treatment effects on the treated,
ATT(g, t), for entities that start treatment in period ``g`` (Callaway and
Sant'Anna, 2021, without covariates). Each cell compares the change in the
outcome from the period before adoption to period ``t`` in the cohort with
the same change in entities that are not treated by ``t``. The cells are then
averaged into one overall ATT, an event-time profile and one effect per
cohort. Uncertainty comes from a bootstrap that resamples entities, so
outcomes of one entity may be correlated across periods without biasing the
standard errors.

The two-way fixed-effects coefficient is reported next to it, because it is
what a regression of the outcome on a treatment indicator with entity and
period effects returns, and under staggered adoption with effects that grow
or differ by cohort it is a weighted average that can put negative weight on
some cells.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from statistics import NormalDist

import numpy as np

from mboostrs._frame import read_column
from mboostrs._output import export_result, output_frame
from mboostrs._validate import check_int_at_least, check_unit_interval

__all__ = ["DiDResult", "did"]


_DID_ASSUMPTIONS = (
    "parallel trends: without treatment, the average outcome of each cohort "
    "would have changed over time as the comparison entities' did",
    "no anticipation: an entity's outcome before its adoption period does not "
    "respond to the coming treatment",
    "absorbing treatment: once an entity is treated it stays treated",
    "no interference: one entity's treatment does not change another's outcome",
)

GROUP_TIME_COLUMNS = ("cohort", "period", "event_time", "post", "estimate",
                      "standard_error", "lower", "upper", "n_treated",
                      "n_control")
EVENT_COLUMNS = ("event_time", "estimate", "standard_error", "lower", "upper",
                 "n_cohorts")
COHORT_COLUMNS = ("cohort", "estimate", "standard_error", "lower", "upper",
                  "n_entities", "n_periods")


@dataclass(frozen=True)
class DiDResult:
    """Group-time ATTs under staggered adoption and their averages.

    ``estimate`` is the overall ATT: the average of the post-adoption
    group-time effects, each cohort weighted by its number of entities, so
    it is the average effect over treated entity-periods. ``event_study``
    averages the same cells by periods since adoption, ``by_cohort`` by
    cohort. ``pretrend`` tests whether the pre-adoption placebo cells are
    zero, by their largest |t| and by their mean; a small p-value is
    evidence against parallel trends.
    """

    estimate: float
    standard_error: float
    interval: tuple[float, float]
    level: float
    outcome: str
    entity: str
    time: str
    control: str
    group_time: tuple[dict, ...]
    event_study: tuple[dict, ...]
    by_cohort: tuple[dict, ...]
    pretrend: dict
    twfe: dict
    diagnostics: dict
    assumptions: tuple[str, ...] = _DID_ASSUMPTIONS
    notes: tuple[str, ...] = field(default_factory=tuple)

    def to_frame(self, what="group_time", output="auto"):
        """One of the result's tables as a frame.

        ``what`` is ``"group_time"`` (one row per cohort and period),
        ``"event_study"`` (one row per period relative to adoption) or
        ``"by_cohort"``.
        """
        tables = {"group_time": (self.group_time, GROUP_TIME_COLUMNS),
                  "event_study": (self.event_study, EVENT_COLUMNS),
                  "by_cohort": (self.by_cohort, COHORT_COLUMNS)}
        if what not in tables:
            raise ValueError(f"what must be one of {sorted(tables)}, got {what!r}")
        rows, columns = tables[what]
        return output_frame([dict(r) for r in rows], output, columns=columns)

    def to_dict(self, *, include_arrays=False):
        """A JSON-safe record of the estimates, tables and diagnostics."""
        return export_result(self, include_arrays=include_arrays)

    def __repr__(self) -> str:
        lo, hi = self.interval
        return (f"DiDResult(ATT={self.estimate:.4g}, se={self.standard_error:.3g}, "
                f"{self.level:.0%} interval=({lo:.4g}, {hi:.4g}), "
                f"cohorts={self.diagnostics.get('n_cohorts')}, "
                f"entities={self.diagnostics.get('n_entities')})")

    def describe(self) -> str:
        """The estimate, its design and what it rests on, in plain text."""
        lo, hi = self.interval
        d = self.diagnostics
        control = ("never-treated entities" if self.control == "never"
                   else "entities not yet treated by each period")
        lines = [
            f"Average effect on the treated of the switch in {self.outcome!r}: "
            f"{self.estimate:.4g} (standard error {self.standard_error:.3g}, "
            f"{self.level:.0%} interval {lo:.4g} to {hi:.4g}).",
            f"It averages {d['n_post_cells']} cohort-period effects from "
            f"{d['n_cohorts']} adoption cohorts ({d['n_treated_entities']} treated "
            f"entities), compared against {control}. Standard errors resample "
            f"the {d['n_entities']} values of {self.entity!r} within their "
            "cohorts.",
        ]
        for row in self.by_cohort:
            lines.append(
                f"Cohort adopting at {self.time}={row['cohort']:g}: "
                f"{row['estimate']:.4g} (se {row['standard_error']:.3g}) over "
                f"{row['n_periods']} periods.")
        pre = self.pretrend
        if pre.get("n_cells"):
            lines.append(
                f"Pre-adoption placebo cells: {pre['n_cells']}, mean "
                f"{pre['mean']:.3g}, largest |t| {pre['statistic']:.3g}, "
                f"p = {pre['p_value']:.3g}" + (
                    "; the data show a difference in trends before adoption, so "
                    "parallel trends is in doubt."
                    if pre["p_value"] < 0.05 else
                    "; no difference in trends before adoption is detected, which "
                    "does not prove parallel trends after it."))
        else:
            lines.append("No pre-adoption periods were available to check "
                         "parallel trends.")
        twfe = self.twfe
        if np.isfinite(twfe.get("estimate", np.nan)):
            lines.append(
                f"Two-way fixed effects on the treatment indicator gives "
                f"{twfe['estimate']:.4g}; under staggered adoption it is not "
                "the average effect on the treated and is reported only for "
                "comparison.")
        lines.extend(self.notes)
        lines.append("Assumes: " + "; ".join(self.assumptions) + ".")
        return "\n".join(lines)


def _entity_codes(column):
    values = column.values
    if np.isnan(values).any():
        raise ValueError(f"entity column {column.name!r} has missing values")
    labels, codes = np.unique(values, return_inverse=True)
    return codes, labels


def _period_index(column):
    values = column.values
    if np.isnan(values).any():
        raise ValueError(f"time column {column.name!r} has missing values")
    if not column.ordered:
        raise ValueError(
            f"time column {column.name!r} is an unordered category; pass "
            "numbers, dates or an ordered categorical")
    periods, index = np.unique(values, return_inverse=True)
    return index, periods


def _first_treated(treatment, codes, index, n_entities, name):
    """The period index each entity is first treated at, inf when never."""
    values = treatment.values
    if np.isnan(values).any():
        raise ValueError(f"treatment column {name!r} has missing values")
    distinct = np.unique(values)
    if not set(distinct.tolist()) <= {0.0, 1.0}:
        raise ValueError(
            f"treatment column {name!r} must be 0/1, got values {distinct[:6].tolist()}")
    order = np.lexsort((index, codes))
    on = values[order]
    entity = codes[order]
    step = np.diff(on)
    same = entity[1:] == entity[:-1]
    off_again = np.unique(entity[1:][same & (step < 0)])
    if off_again.size:
        raise ValueError(
            f"treatment column {name!r} turns off again within "
            f"{off_again.size} entities; this route needs a treatment that "
            "stays on once adopted")
    first = np.full(n_entities, np.inf)
    treated_rows = order[on == 1]
    np.minimum.at(first, codes[treated_rows], index[treated_rows].astype(float))
    return first


def _adoption_index(adoption, codes, periods, n_entities, name):
    """Map an adoption-period column to period indices, inf for never."""
    values = adoption.values
    first = np.full(n_entities, np.nan)
    for e in range(n_entities):
        vals = np.unique(values[codes == e])
        vals = vals[~np.isnan(vals)] if vals.size > 1 else vals
        if vals.size != 1:
            raise ValueError(
                f"adoption column {name!r} must be constant within each entity")
        first[e] = vals[0]
    out = np.full(n_entities, np.inf)
    lookup = {float(p): i for i, p in enumerate(periods)}
    for e, v in enumerate(first):
        if np.isnan(v) or v > periods[-1] or (v == 0 and 0.0 not in lookup):
            continue
        if float(v) not in lookup:
            raise ValueError(
                f"adoption value {v:g} in {name!r} is not one of the observed "
                f"periods of the time column; mark never-treated entities with "
                "0, a missing value, or a value after the last period")
        out[e] = lookup[float(v)]
    return out


def _twfe(y, d, codes, index, iterations=500):
    """The two-way fixed-effects coefficient of ``d``, by alternating demeaning."""
    def demean(v):
        v = v.astype(float).copy()
        n_e = codes.max() + 1
        n_t = index.max() + 1
        for _ in range(iterations):
            before = v.copy()
            v -= (np.bincount(codes, v, n_e) / np.bincount(codes, minlength=n_e))[codes]
            v -= (np.bincount(index, v, n_t) / np.bincount(index, minlength=n_t))[index]
            if np.max(np.abs(v - before)) < 1e-12:
                break
        return v
    dd = demean(d)
    denom = float(dd @ dd)
    if denom <= 0:
        return float("nan")
    return float(demean(y) @ dd / denom)


def did(data, outcome, entity, time, *, treatment=None, adoption=None,  # noqa: C901
        control="never", level=0.95, n_boot=999, seed=0):
    """Average effect of a treatment adopted at different times (staggered DiD).

    For panel data -- each entity observed over several periods -- where
    entities start a treatment at different periods and stay treated. The
    estimate is built from group-time effects ATT(g, t): for the cohort that
    adopts at period ``g``, the change in the mean outcome from the last
    period before ``g`` to period ``t``, minus the same change among
    comparison entities. Comparing each cohort only with entities untreated
    at both periods avoids the "forbidden comparisons" that make the
    two-way fixed-effects coefficient a poor summary when effects change
    over time or differ between cohorts.

    Parameters
    ----------
    data : frame with one row per entity and period.
    outcome : name of the outcome column.
    entity : name of the column identifying the entity (store, patient,
        county).
    time : name of the period column: numbers, dates or an ordered
        categorical.
    treatment : name of a 0/1 column that is 1 from the adoption period on.
        Give this or ``adoption``.
    adoption : name of a column holding each entity's first treated period,
        constant within the entity. 0, a missing value or a value after the
        last period marks a never-treated entity.
    control : ``"never"`` compares with entities never treated in the data;
        ``"not_yet"`` also uses entities treated later, until they adopt.
    level : interval coverage.
    n_boot : bootstrap draws; each draw resamples entities with replacement
        within their adoption cohort (the never-treated are one cohort).
    seed : random seed of the bootstrap.

    Returns
    -------
    DiDResult
        Overall ATT with standard error and interval, the group-time table,
        the event-time and per-cohort averages, a joint test of the
        pre-adoption placebo cells, and the two-way fixed-effects coefficient
        for comparison.
    """
    if (treatment is None) == (adoption is None):
        raise ValueError("pass exactly one of treatment= (a 0/1 column) and "
                         "adoption= (each entity's first treated period)")
    if control not in ("never", "not_yet"):
        raise ValueError(f"control must be 'never' or 'not_yet', got {control!r}")
    level = check_unit_interval("level", level)
    n_boot = check_int_at_least("n_boot", n_boot, 50)
    for name in (outcome, entity, time):
        if not isinstance(name, str):
            raise TypeError("outcome, entity and time must be column names")
    ent_col = read_column(data, entity)
    time_col = read_column(data, time)
    y_col = read_column(data, outcome)
    if y_col.kind not in ("numeric", "boolean"):
        raise ValueError(f"outcome {outcome!r} must be numeric")
    codes, _ = _entity_codes(ent_col)
    index, periods = _period_index(time_col)
    n_e, n_t = int(codes.max()) + 1, int(periods.size)
    if n_t < 2:
        raise ValueError("the time column needs at least two periods")
    cell = codes * n_t + index
    if np.unique(cell).size != cell.size:
        raise ValueError(
            f"{entity!r} and {time!r} do not identify the rows: some entity "
            "appears more than once in a period")
    if treatment is not None:
        first = _first_treated(read_column(data, treatment), codes, index, n_e,
                               treatment)
    else:
        first = _adoption_index(read_column(data, adoption), codes, periods, n_e,
                                adoption)
    y = np.full((n_e, n_t), np.nan)
    y[codes, index] = y_col.values
    notes = []
    always = first == 0
    if always.any():
        notes.append(
            f"{int(always.sum())} entities are treated from the first period, so "
            "no pre-treatment change is observed for them; they are left out")
    first = np.where(always, np.nan, first)
    never = np.isinf(first)
    cohorts = np.unique(first[np.isfinite(first)]).astype(int)
    if cohorts.size == 0:
        raise ValueError("no entity adopts the treatment within the observed periods")
    if control == "never" and not never.any():
        raise ValueError(
            "no never-treated entities to compare with; pass control='not_yet' "
            "to use entities that adopt later")

    # Entities are resampled within their adoption cohort (the never-treated
    # form one stratum), so each draw keeps the observed cohort sizes: the
    # interval is for the effect averaged over the cohorts as they are in
    # the data, and a draw cannot lose a cohort.
    rng = np.random.default_rng(seed)
    weights = np.zeros((n_boot, n_e))
    stratum = np.where(np.isfinite(first), first, np.where(never, -1.0, -2.0))
    for value in np.unique(stratum):
        members = np.flatnonzero(stratum == value)
        counts = rng.multinomial(members.size, np.full(members.size, 1.0 / members.size),
                                 size=n_boot)
        weights[:, members] = counts

    def mean_change(members, t, b):
        """Point and bootstrap means of y[t] - y[b] over `members`."""
        change = y[:, t] - y[:, b]
        rows = members & np.isfinite(change)
        n = int(rows.sum())
        if n == 0:
            return None
        point = float(change[rows].mean())
        w = weights[:, rows]
        total = w.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            draws = (w @ change[rows]) / total
        return point, draws, n

    cells = []
    for g in cohorts:
        members = first == g
        for t in range(n_t):
            if t == g - 1:
                continue
            post = t >= g
            b = g - 1 if post else t - 1
            if b < 0:
                continue
            if control == "never":
                comparison = never.copy()
            else:
                comparison = (never | (first > max(t, b))) & ~members
            comparison &= np.isfinite(first) | never
            treated = mean_change(members, t, b)
            compared = mean_change(comparison, t, b)
            if treated is None or compared is None:
                continue
            cells.append({
                "cohort": int(g), "period": int(t), "post": bool(post),
                "estimate": treated[0] - compared[0],
                "draws": treated[1] - compared[1],
                "n_treated": treated[2], "n_control": compared[2],
                "cohort_weight": float(members.sum()),
                "cohort_draws": weights[:, members].sum(axis=1),
            })
    post_cells = [c for c in cells if c["post"]]
    if not post_cells:
        raise ValueError("no post-adoption cohort-period effect could be computed")

    z = NormalDist().inv_cdf(0.5 + level / 2.0)

    def summarize(point, draws):
        ok = np.isfinite(draws)
        se = float(np.std(draws[ok], ddof=1)) if ok.sum() > 1 else float("nan")
        return {"estimate": float(point), "standard_error": se,
                "lower": float(point - z * se), "upper": float(point + z * se)}, int((~ok).sum())

    def aggregate(selected):
        w = np.array([c["cohort_weight"] for c in selected])
        est = np.array([c["estimate"] for c in selected])
        wd = np.stack([c["cohort_draws"] for c in selected], axis=1)
        ed = np.stack([c["draws"] for c in selected], axis=1)
        point = float(w @ est / w.sum())
        with np.errstate(invalid="ignore", divide="ignore"):
            masked = np.where(np.isfinite(ed), ed, 0.0)
            wd_ok = np.where(np.isfinite(ed), wd, 0.0)
            draws = (wd_ok * masked).sum(axis=1) / wd_ok.sum(axis=1)
        return point, draws

    failed = 0
    group_time = []
    for c in cells:
        stats, bad = summarize(c["estimate"], c["draws"])
        failed = max(failed, bad)
        group_time.append({
            "cohort": float(periods[c["cohort"]]), "period": float(periods[c["period"]]),
            "event_time": int(c["period"] - c["cohort"]), "post": c["post"],
            **stats, "n_treated": c["n_treated"], "n_control": c["n_control"]})

    overall_point, overall_draws = aggregate(post_cells)
    overall, _ = summarize(overall_point, overall_draws)

    event_rows = []
    for e in sorted({c["period"] - c["cohort"] for c in cells}):
        selected = [c for c in cells if c["period"] - c["cohort"] == e]
        point, draws = aggregate(selected)
        stats, _ = summarize(point, draws)
        event_rows.append({"event_time": int(e), **stats, "n_cohorts": len(selected)})

    cohort_rows = []
    for g in cohorts:
        selected = [c for c in post_cells if c["cohort"] == g]
        if not selected:
            continue
        est = np.array([c["estimate"] for c in selected])
        draws = np.stack([c["draws"] for c in selected], axis=1).mean(axis=1)
        stats, _ = summarize(est.mean(), draws)
        cohort_rows.append({"cohort": float(periods[g]), **stats,
                            "n_entities": int((first == g).sum()),
                            "n_periods": len(selected)})

    pre_cells = [c for c in cells if not c["post"]]
    pretrend = {"n_cells": len(pre_cells), "statistic": float("nan"),
                "p_value": float("nan"), "max_abs": float("nan"),
                "test": ("the smaller of two p-values, doubled: the largest "
                         "absolute t over the placebo cells, calibrated by the "
                         "same bootstrap, and the t of their mean")}
    if pre_cells:
        vec = np.array([c["estimate"] for c in pre_cells])
        draws = np.stack([c["draws"] for c in pre_cells], axis=1)
        draws = draws[np.all(np.isfinite(draws), axis=1)]
        se = draws.std(axis=0, ddof=1) if draws.shape[0] > 1 else np.full(vec.size, np.nan)
        # The bootstrap null of a mean over m entities is narrower than its
        # sampling distribution: its variance is short by (m - 1) / m and its
        # tails are normal where a studentized mean of m values has t tails.
        # Uncorrected, with 20 entities a cohort and 20 placebo cells, the
        # test below rejected one time in ten at the 5% level. Each cell's
        # |t| is corrected for both before it is compared with the
        # bootstrap's maximum.
        smallest = np.array([min(c["n_treated"], c["n_control"]) for c in pre_cells],
                            dtype=float)
        if np.all(se > 0):
            t_obs = np.abs(vec / se) * np.sqrt(np.maximum(smallest - 1, 1) / smallest)
            dof = np.maximum(smallest - 1, 1)
            from mboostrs.gamlss import _special

            tail = 1.0 - _special("t_cdf", t_obs, dof)
            z_obs = np.array([-NormalDist().inv_cdf(max(float(q), 1e-300))
                              for q in tail])
            stat = float(np.max(np.abs(vec / se)))
            null = np.max(np.abs((draws - vec) / se), axis=1)
            observed = float(np.max(z_obs))
            p_max = float((1 + np.sum(null >= observed)) / (1 + null.size))
            # The largest |t| catches one placebo cell far from zero; a
            # steady drift moves every cell a little and shows in their mean.
            mean = float(vec.mean())
            mean_draws = draws.mean(axis=1)
            mean_se = float(mean_draws.std(ddof=1))
            m = float(smallest.min())
            t_mean = abs(mean) / mean_se * np.sqrt(max(m - 1, 1) / m)
            p_mean = float(2.0 * (1.0 - _special("t_cdf", t_mean, max(m - 1, 1))))
            pretrend.update({"statistic": stat,
                             "p_value": min(1.0, 2.0 * min(p_max, p_mean)),
                             "max_t_p_value": p_max,
                             "mean": mean, "mean_standard_error": mean_se,
                             "mean_p_value": p_mean,
                             "max_abs": float(np.max(np.abs(vec)))})

    d = (index >= np.nan_to_num(first, nan=-1.0, posinf=np.inf)[codes]).astype(float)
    keep = ~np.isnan(first[codes]) | never[codes]
    twfe = {"estimate": _twfe(y_col.values[keep], d[keep], codes[keep], index[keep]),
            "note": ("coefficient of the treatment indicator in a regression with "
                     "entity and period effects; a weighted average of cohort-period "
                     "comparisons that include already-treated entities as controls")}

    if failed:
        notes.append(f"{failed} bootstrap draws left a comparison group without "
                     "an observed change and were dropped from that cell's "
                     "standard error")
    diagnostics = {
        "n_entities": n_e, "n_periods": n_t, "n_cohorts": int(cohorts.size),
        "n_treated_entities": int(np.isfinite(first).sum()),
        "n_never_treated": int(never.sum()), "n_always_treated": int(always.sum()),
        "n_post_cells": len(post_cells), "n_pre_cells": len(pre_cells),
        "n_boot": n_boot, "seed": seed,
        "variance": "entity bootstrap within adoption cohorts",
        "base_period": "period before adoption (post); previous period (pre)",
    }
    return DiDResult(
        estimate=overall["estimate"], standard_error=overall["standard_error"],
        interval=(overall["lower"], overall["upper"]), level=level,
        outcome=outcome, entity=entity, time=time, control=control,
        group_time=tuple(group_time), event_study=tuple(event_rows),
        by_cohort=tuple(cohort_rows), pretrend=pretrend, twfe=twfe,
        diagnostics=diagnostics, notes=tuple(notes))
