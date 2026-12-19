"""Design-based estimates for survey samples: weights, strata and clusters.

A survey that samples with unequal probabilities, within strata and in
clusters (primary sampling units, PSUs), describes its population only when
each row is weighted by the number of population units it stands for. The
unweighted mean estimates the sample's own mean, which differs from the
population's whenever the inclusion probability moves with the outcome. The
weighted point estimate is not enough on its own: rows in one cluster are
alike, so the sample carries less information than its row count suggests,
and an interval that treats rows as independent is too narrow.

:func:`survey_mean` gives the weighted (Hajek) mean, overall or by domain,
and :func:`survey_regression` the weighted least-squares coefficients. Both
compute standard errors by Taylor linearization over the design: each
estimate is written as a weighted total of per-row influence values, those
are summed within PSUs, and the variance is the spread of the PSU totals
within each stratum. This is the with-replacement (ultimate cluster)
approximation that R's ``survey`` package uses by default; it ignores a
finite population correction, which makes it slightly conservative when a
large share of a stratum's PSUs is sampled. Intervals use the t
distribution with the design's degrees of freedom (PSUs minus strata).

Each result also reports the standard error the same weights would get if
every row were sampled on its own, and the design effect (the ratio of the
two variances), so the cost of clustering is visible.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from mboostrs._frame import read_column
from mboostrs._output import export_result, output_frame
from mboostrs._validate import check_unit_interval

__all__ = ["SurveyMean", "SurveyRegression", "survey_mean", "survey_regression"]

LONELY_PSU = ("error", "adjust", "remove")
MEAN_COLUMNS = ("domain", "estimate", "se", "ci_lower", "ci_upper", "iid_se",
                "design_effect", "n", "weight_total")
COEF_COLUMNS = ("term", "estimate", "se", "t", "ci_lower", "ci_upper", "iid_se",
                "design_effect")


@dataclass(frozen=True)
class _Design:
    """The rows' weights and their stratum and PSU codes, checked."""

    weights: np.ndarray
    strata: np.ndarray
    psu: np.ndarray
    n_strata: int
    n_psu: int
    lonely_psu: str
    lonely: tuple

    @property
    def df(self) -> int:
        return max(self.n_psu - self.n_strata, 1)


def _codes(values):
    """Integer codes of a grouping column's distinct values."""
    _levels, codes = np.unique(values, return_inverse=True)
    return codes.astype(np.int64)


def _design(data, n, weights, strata, psu, lonely_psu) -> _Design:
    if lonely_psu not in LONELY_PSU:
        raise ValueError(f"lonely_psu must be one of {LONELY_PSU}, got {lonely_psu!r}")
    w = _numeric(data, weights, "weights", n)
    if np.any(w < 0) or not np.any(w > 0):
        raise ValueError("weights must be non-negative with at least one positive weight")
    stratum = np.zeros(n, dtype=np.int64) if strata is None else _codes(
        _grouping(data, strata, "strata", n))
    cluster = np.arange(n, dtype=np.int64) if psu is None else _codes(
        _grouping(data, psu, "psu", n))
    # A PSU is identified within its stratum: the same label in two strata
    # names two clusters, as R's survey package reads it with nest=TRUE.
    pairs = np.unique(np.column_stack([stratum, cluster]), axis=0, return_inverse=True)[1]
    cluster = pairs.ravel().astype(np.int64)
    n_strata = int(stratum.max()) + 1
    psu_per_stratum = np.array([np.unique(cluster[stratum == h]).size
                                for h in range(n_strata)])
    lonely = tuple(int(h) for h in np.flatnonzero(psu_per_stratum < 2))
    if lonely and lonely_psu == "error":
        labels = (_level_names(data, strata, n)[list(lonely)]
                  if strata is not None else ["(one stratum)"])
        raise ValueError(
            f"stratum {list(labels)[:6]} has a single PSU, so its variance is not "
            "estimable. Pass lonely_psu='adjust' to measure that PSU against the "
            "mean of all PSU totals (conservative) or lonely_psu='remove' to let "
            "it add nothing (it then counts as sampled with certainty)")
    return _Design(w, stratum, cluster, n_strata, int(cluster.max()) + 1,
                   lonely_psu, lonely)


def _level_names(data, name_or_values, n):
    """The distinct values of a grouping column, as their labels, sorted as
    :func:`_codes` numbers them."""
    values = np.unique(_grouping(data, name_or_values, "group", n))
    if isinstance(name_or_values, str):
        levels = read_column(data, name_or_values).levels
        if levels is not None:
            return np.asarray([levels[int(v)] for v in values], dtype=object)
    return values


def _numeric(data, name_or_values, label, n):
    if isinstance(name_or_values, str):
        column = read_column(data, name_or_values)
        if column.kind not in ("numeric", "boolean"):
            raise ValueError(f"{label} column {name_or_values!r} must be numeric")
        values = column.values.astype(np.float64)
    else:
        values = np.asarray(name_or_values, dtype=np.float64).ravel()
    if values.shape != (n,):
        raise ValueError(f"{label} must have one value per row ({n}), got {values.size}")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{label} has missing or non-finite values; drop or impute "
                         "those rows first, since the estimate depends on which")
    return values


def _grouping(data, name_or_values, label, n):
    if isinstance(name_or_values, str):
        column = read_column(data, name_or_values)
        values = column.values
    else:
        values = np.asarray(name_or_values).ravel()
    if values.shape != (n,):
        raise ValueError(f"{label} must have one value per row ({n}), got {values.size}")
    if values.dtype.kind == "f" and np.any(np.isnan(values)):
        raise ValueError(f"{label} has missing values; every row needs one")
    return values


def _row_count(data, outcome):
    return int(read_column(data, outcome).values.size)


def _psu_variance(scores, design: _Design):
    """Design covariance of the totals of ``scores`` (rows x k).

    The per-row scores are summed within PSUs; within each stratum the PSU
    totals' spread around their stratum mean, times ``n_h / (n_h - 1)``,
    estimates the variance of the stratum total.
    """
    scores = np.asarray(scores, dtype=np.float64).reshape(scores.shape[0], -1)
    k = scores.shape[1]
    totals = np.zeros((design.n_psu, k))
    np.add.at(totals, design.psu, scores)
    psu_stratum = np.zeros(design.n_psu, dtype=np.int64)
    psu_stratum[design.psu] = design.strata
    grand = totals.mean(axis=0)
    cov = np.zeros((k, k))
    for h in range(design.n_strata):
        block = totals[psu_stratum == h]
        n_h = block.shape[0]
        if n_h < 2:
            if design.lonely_psu == "adjust":
                deviation = block - grand
                cov += deviation.T @ deviation
            continue
        deviation = block - block.mean(axis=0)
        cov += n_h / (n_h - 1) * (deviation.T @ deviation)
    return cov


def _iid_design(design: _Design) -> _Design:
    """The same weights with every row sampled on its own, in one stratum."""
    n = design.weights.size
    return _Design(design.weights, np.zeros(n, dtype=np.int64),
                   np.arange(n, dtype=np.int64), 1, n, "error", ())


def _critical(level, df):
    from mboostrs.cvrisk import _t_quantile

    return _t_quantile(0.5 + level / 2.0, df)


def _design_record(design):
    return {"n_strata": design.n_strata, "n_psu": design.n_psu, "df": design.df,
            "lonely_psu": design.lonely_psu, "n_lonely_strata": len(design.lonely)}


@dataclass(frozen=True)
class SurveyMean:
    """Weighted means with design-based standard errors.

    ``rows`` holds one record per domain (one, named ``"all"``, without
    ``by``): the Hajek estimate ``sum(w y) / sum(w)``, its linearized design
    standard error and ``level`` interval on ``df`` degrees of freedom, the
    standard error the same weights give rows sampled one by one
    (``iid_se``), the design effect (the ratio of the two variances), the
    row count and the weight total. ``unweighted`` is the plain sample mean
    over all rows, which estimates the sample's mean, not the population's.
    """

    outcome: str
    rows: tuple[dict, ...]
    unweighted: float
    design: dict
    level: float
    by: str | None = None
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def estimate(self) -> float:
        """The estimate of the first domain (the overall mean without ``by``)."""
        return float(self.rows[0]["estimate"])

    @property
    def se(self) -> float:
        """The design standard error of :attr:`estimate`."""
        return float(self.rows[0]["se"])

    @property
    def interval(self) -> tuple[float, float]:
        """The ``level`` interval of :attr:`estimate`."""
        return (float(self.rows[0]["ci_lower"]), float(self.rows[0]["ci_upper"]))

    def to_frame(self, output="auto"):
        """One row per domain."""
        return output_frame(list(self.rows), output, columns=MEAN_COLUMNS)

    def to_dict(self, *, include_arrays=False):
        """A JSON-safe record of the estimates."""
        return export_result(self, include_arrays=include_arrays)

    def __repr__(self) -> str:
        return (f"SurveyMean({self.outcome!r}, estimate={self.estimate:.4g}, "
                f"se={self.se:.4g}, domains={len(self.rows)})")

    def describe(self) -> str:
        """The estimates in plain text."""
        d = self.design
        pct = f"{self.level:.0%}"
        lines = [
            f"Weighted mean of {self.outcome!r} over {d['n_psu']} PSUs in "
            f"{d['n_strata']} strata ({d['df']} degrees of freedom).",
        ]
        for row in self.rows:
            label = "" if self.by is None else f"{self.by} = {row['domain']}: "
            lines.append(
                f"{label}{row['estimate']:.4g} (SE {row['se']:.3g}, {pct} interval "
                f"{row['ci_lower']:.4g} to {row['ci_upper']:.4g}); rows sampled one by "
                f"one would give SE {row['iid_se']:.3g}, a design effect of "
                f"{row['design_effect']:.2f}.")
        lines.append(f"The unweighted sample mean is {self.unweighted:.4g}; it describes "
                     "the sample, not the population the weights stand for.")
        lines.extend(self.notes)
        return "\n".join(lines)


def survey_mean(data, outcome, *, weights, strata=None, psu=None, by=None,
                level=0.95, lonely_psu="error"):
    """Estimate a population mean from a weighted, stratified, clustered sample.

    Parameters
    ----------
    data : DataFrame or mapping
    outcome : str
        The column to average. A 0/1 column gives a proportion.
    weights : str or array
        Sampling weights: the number of population units each row stands
        for (the inverse of its inclusion probability).
    strata : str or array, optional
        The sampling strata. Without it the sample is one stratum.
    psu : str or array, optional
        The primary sampling units (clusters). A label is read within its
        stratum. Without it each row is its own PSU.
    by : str, optional
        A column whose values define domains (subpopulations); each gets its
        own estimate, with the variance computed over the whole design.
    level : float
        Interval coverage.
    lonely_psu : {"error", "adjust", "remove"}
        What to do with a stratum that has one PSU, whose variance cannot be
        estimated: refuse (default), measure it against the mean of all PSU
        totals, or let it add nothing.

    Returns
    -------
    SurveyMean

    Notes
    -----
    The variance is the Taylor linearization of the ratio estimator under
    with-replacement sampling of PSUs within strata, as R's ``svymean`` with
    ``svydesign(ids=~psu, strata=~strata, weights=~w, nest=TRUE)`` computes it.
    """
    level = check_unit_interval("level", level)
    n = _row_count(data, outcome)
    y = _numeric(data, outcome, "outcome", n)
    design = _design(data, n, weights, strata, psu, lonely_psu)
    iid = _iid_design(design)
    crit = _critical(level, design.df)
    if by is None:
        domains = [("all", np.ones(n, dtype=bool))]
    else:
        labels = _grouping(data, by, "by", n)
        names = _level_names(data, by, n)
        domains = []
        for code, name in zip(np.unique(labels), names, strict=True):
            domains.append((name.item() if hasattr(name, "item") else name,
                            labels == code))
    rows = []
    for name, member in domains:
        w = design.weights * member
        total = w.sum()
        if total <= 0:
            continue
        estimate = float(np.sum(w * y) / total)
        scores = w * (y - estimate) / total
        variance = float(_psu_variance(scores[:, None], design)[0, 0])
        iid_variance = float(_psu_variance(scores[:, None], iid)[0, 0])
        se = float(np.sqrt(variance))
        rows.append({
            "domain": name, "estimate": estimate, "se": se,
            "ci_lower": estimate - crit * se, "ci_upper": estimate + crit * se,
            "iid_se": float(np.sqrt(iid_variance)),
            "design_effect": variance / iid_variance if iid_variance > 0 else float("nan"),
            "n": int(member.sum()), "weight_total": float(total),
        })
    notes = []
    if design.lonely:
        notes.append(f"{len(design.lonely)} stratum(s) had a single PSU and were "
                     f"handled with lonely_psu={design.lonely_psu!r}.")
    return SurveyMean(outcome, tuple(rows), float(y.mean()), _design_record(design),
                      level, by if isinstance(by, str) else None, tuple(notes))


@dataclass(frozen=True)
class SurveyRegression:
    """Weighted least-squares coefficients with design-based standard errors.

    ``coefficients`` holds one record per term: the estimate, its
    linearized (sandwich) design standard error, the t statistic, the
    ``level`` interval on ``df`` degrees of freedom, the standard error the
    same weights give rows sampled one by one, and the design effect. The
    coefficients describe the population linear projection of the outcome
    on the covariates, whatever the true shape of the relation.
    """

    outcome: str
    covariates: tuple[str, ...]
    coefficients: tuple[dict, ...]
    covariance: np.ndarray
    design: dict
    level: float
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def coef(self) -> dict:
        """Term name to estimate."""
        return {row["term"]: row["estimate"] for row in self.coefficients}

    def to_frame(self, output="auto"):
        """One row per term."""
        return output_frame(list(self.coefficients), output, columns=COEF_COLUMNS)

    def to_dict(self, *, include_arrays=False):
        """A JSON-safe record of the coefficients."""
        return export_result(self, include_arrays=include_arrays)

    def __repr__(self) -> str:
        terms = ", ".join(f"{r['term']}={r['estimate']:.4g}" for r in self.coefficients)
        return f"SurveyRegression({self.outcome!r}, {terms})"

    def describe(self) -> str:
        """The coefficients in plain text."""
        d = self.design
        pct = f"{self.level:.0%}"
        lines = [f"Weighted least squares of {self.outcome!r} over {d['n_psu']} PSUs "
                 f"in {d['n_strata']} strata ({d['df']} degrees of freedom)."]
        for row in self.coefficients:
            lines.append(
                f"{row['term']}: {row['estimate']:.4g} (SE {row['se']:.3g}, {pct} "
                f"interval {row['ci_lower']:.4g} to {row['ci_upper']:.4g}; design "
                f"effect {row['design_effect']:.2f}).")
        lines.extend(self.notes)
        return "\n".join(lines)


def survey_regression(data, outcome, covariates, *, weights, strata=None, psu=None,
                      intercept=True, level=0.95, lonely_psu="error"):
    """Fit a linear regression to a weighted, stratified, clustered sample.

    Parameters
    ----------
    data : DataFrame or mapping
    outcome : str
    covariates : sequence of str
        Numeric columns. Code a categorical column as indicators first.
    weights, strata, psu, level, lonely_psu
        As in :func:`survey_mean`.
    intercept : bool
        Add an intercept term, named ``"(Intercept)"``.

    Returns
    -------
    SurveyRegression

    Notes
    -----
    The estimate solves the weighted normal equations. Its covariance is the
    sandwich ``A^{-1} B A^{-1}`` with ``A = X' W X`` and ``B`` the design
    covariance of the per-row score totals ``w_i x_i e_i``, as R's ``svyglm``
    with the Gaussian family computes it.
    """
    level = check_unit_interval("level", level)
    if isinstance(covariates, str):
        covariates = (covariates,)
    covariates = tuple(covariates)
    n = _row_count(data, outcome)
    y = _numeric(data, outcome, "outcome", n)
    columns = [_numeric(data, name, f"covariate {name!r}", n) for name in covariates]
    names = (("(Intercept)",) if intercept else ()) + covariates
    x = np.column_stack(([np.ones(n)] if intercept else []) + columns) if names else None
    if x is None:
        raise ValueError("survey_regression needs at least one term")
    design = _design(data, n, weights, strata, psu, lonely_psu)
    w = design.weights
    a = x.T @ (x * w[:, None])
    if np.linalg.matrix_rank(a) < a.shape[0]:
        raise ValueError("the weighted design matrix is rank deficient: a covariate is "
                         "constant or a combination of others among rows with weight")
    beta = np.linalg.solve(a, x.T @ (w * y))
    residual = y - x @ beta
    scores = x * (w * residual)[:, None]
    a_inv = np.linalg.inv(a)
    covariance = a_inv @ _psu_variance(scores, design) @ a_inv
    iid_covariance = a_inv @ _psu_variance(scores, _iid_design(design)) @ a_inv
    crit = _critical(level, design.df)
    rows = []
    for j, term in enumerate(names):
        se = float(np.sqrt(covariance[j, j]))
        iid_se = float(np.sqrt(iid_covariance[j, j]))
        rows.append({
            "term": term, "estimate": float(beta[j]), "se": se,
            "t": float(beta[j] / se) if se > 0 else float("nan"),
            "ci_lower": float(beta[j] - crit * se), "ci_upper": float(beta[j] + crit * se),
            "iid_se": iid_se,
            "design_effect": se**2 / iid_se**2 if iid_se > 0 else float("nan"),
        })
    notes = []
    if design.lonely:
        notes.append(f"{len(design.lonely)} stratum(s) had a single PSU and were "
                     f"handled with lonely_psu={design.lonely_psu!r}.")
    return SurveyRegression(outcome, covariates, tuple(rows), covariance,
                            _design_record(design), level, tuple(notes))
