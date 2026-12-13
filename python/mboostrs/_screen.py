"""Reading the response and the predictors before a fit.

The family a response's values call for, the checks behind it, and the
small helpers that name coordinate pairs, grouping columns and fold
schemes. `autofit`, `discover` and the specification tools share them.
"""

from __future__ import annotations

import warnings

import numpy as np

from mboostrs._frame import read_column
from mboostrs.families import Binomial, GammaReg, Gaussian, Multinomial, Poisson, PropOdds


def _scheme_rows(scheme, rows):
    """The `FoldScheme` restricted to (or reordered as) ``rows``: row ``i``
    of the result is row ``rows[i]`` of ``scheme``, in every per-row array."""
    import dataclasses

    rows = np.asarray(rows)

    def take(value):
        return None if value is None else np.asarray(value)[rows]

    return dataclasses.replace(
        scheme, weights=np.asarray(scheme.weights)[rows],
        held_out=np.asarray(scheme.held_out)[rows], judge=take(scheme.judge),
        groups=take(scheme.groups), strata=take(scheme.strata),
        base_weights=take(scheme.base_weights))


#: Column-name pairs that read as coordinates. When the predictors include
#: one, the default smooth-pair machinery is the wrong tool for the
#: geography: California house prices change sharply at city boundaries,
#: which a latitude-longitude tensor smooths over. The residual-tree offer
#: rule of #244 keys on these.
_COORDINATE_PAIRS = frozenset([
    frozenset(("latitude", "longitude")),
    frozenset(("lat", "lon")),
    frozenset(("lat", "lng")),
    frozenset(("lat", "long")),
    frozenset(("x", "y")),
    frozenset(("easting", "northing")),
])


def _coordinate_pair_names(modelled):
    """The matched coordinate column names in modelled case, or None.

    The names come back in the order the columns appear in ``modelled``, so
    the term is written ``bspatial(x, y)`` rather than ``bspatial(y, x)``
    whatever order the set of known pairs happens to iterate in.
    """
    lowered = {c.name.lower() for c in modelled}
    for pair in _COORDINATE_PAIRS:
        if pair <= lowered:
            return tuple(c.name for c in modelled if c.name.lower() in pair)
    return None


def _group_labels(data, groups):
    """One label per row for the declared group columns, combined."""
    columns = [read_column(data, name) for name in groups]
    if len(columns) == 1:
        return columns[0].values
    return np.array(["|".join(str(column.values[row]) for column in columns)
                     for row in range(len(columns[0].values))])


def _infer_family(data, response):
    """The family the response calls for, or a reason it cannot be guessed."""
    column = read_column(data, response)
    present = column.values[~np.isnan(column.values)]

    if column.kind == "boolean":
        return Binomial()

    if column.kind == "categorical":
        levels = column.levels or ()
        n_levels = len(levels)
        if n_levels == 2:
            raise ValueError(
                f"response column {response!r} has two levels, which would be "
                f"Binomial, but its values are labels {list(levels)} "
                f"and Binomial reads a numeric {{0, 1}} or boolean response. "
                f"Recode the column first. A three-or-more-level label column "
                f"would infer Multinomial."
            )
        if column.ordered:
            # An ordered categorical (an Enum or an ordered Categorical) is
            # an ordinal response: the declared order is the model's, and an
            # unordered Multinomial would discard it.
            return PropOdds(levels=levels)
        return Multinomial(n_levels)

    # Numeric response: classify by what the numbers are.
    if present.size == 0:
        return Gaussian()
    if np.all((present == 0) | (present == 1)):
        return Binomial()
    if (present.min() >= 0 and np.all(present == np.round(present))
            and not _large_whole_numbers(present)):
        # Whole-number floating measurements and floating count columns have
        # the same values. Retain the established count default, but make the
        # assumption visible so a caller can declare the response meaning.
        source_dtype = getattr(data[response], "dtype", None)
        if source_dtype is not None and "float" in str(source_dtype).lower():
            warnings.warn(
                f"response {response!r} has whole-number values stored as "
                "floating point; it is read as counts and the family is Poisson. "
                "Pass family=Gaussian() for a rounded continuous measurement "
                "or declare another known family.",
                UserWarning, stacklevel=3)
        return Poisson()
    if _large_whole_numbers(present):
        warnings.warn(
            f"response {response!r} has whole-number values with median "
            f"{float(np.median(present)):,.0f}; at that magnitude a count and a "
            "rounded measurement are indistinguishable, so it is treated as "
            "a continuous positive measurement (GammaReg or Gaussian) rather "
            "than Poisson counts. Pass family=Poisson() or NBinomial() to model "
            "it as counts.",
            UserWarning, stacklevel=3)
    if present.min() > 0 and present.max() <= 1:
        warnings.warn(
            f"response {response!r} lies in (0, 1). GammaReg's support "
            "continues past 1, so the family is Gaussian. A proportion "
            "is a BetaLSS mean and precision; pass family=BetaLSS() to "
            "glmboostLSS or gamboostLSS.",
            UserWarning, stacklevel=3)
        return Gaussian()
    if present.min() > 0 and not _narrow_positive(present):
        return GammaReg()
    return Gaussian()


#: Whole numbers whose median exceeds this are read as a continuous
#: measurement, not counts.
COUNT_MEDIAN_LIMIT = 1000.0


def _large_whole_numbers(present):
    """Whether whole-number values are too large to be told from a rounded
    measurement.

    Above a median of a thousand, rounding to integers changes a value by
    less than 0.05%, and a Poisson standard deviation (the square root of
    the mean) is under 3% of the mean -- far below the spread real data of
    that size carry, so the Poisson family is never the right model and the
    choice left is the one between constant and growing spread. Poisson's
    negative gradient ``y - mu`` is also on the response's scale, so a fixed
    step on counts near 1e5 overflows the log link in the first iteration
    (house values in California, median 180,000). GammaReg's gradient
    ``y/mu - 1`` is scale-free.
    """
    return bool(np.all(present == np.round(present))
                and float(np.median(present)) > COUNT_MEDIAN_LIMIT)


#: A positive response whose standard deviation is below this fraction of its
#: mean is modelled as Gaussian rather than Gamma.
NARROW_POSITIVE_CV = 0.1


def _narrow_positive(present):
    """Whether a positive response varies too little, relative to its level,
    for a Gamma to differ from a Gaussian.

    A Gamma's variance grows with the square of its mean. Over a range of means
    that differ by a few percent, that growth is a few percent too, which the
    data cannot tell from constant variance. The Gamma's shape is then in the
    thousands, its gradient on the log scale is correspondingly large, and
    boosting it with a fixed step length diverges from the first step: life
    expectancy at 40 across US commuting zones (mean 76, standard deviation
    1.3 years) is such a response.
    """
    mean = float(np.mean(present))
    return mean > 0 and float(np.std(present)) < NARROW_POSITIVE_CV * mean
