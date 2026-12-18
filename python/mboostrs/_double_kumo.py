"""Cross-fitted expert spread for the double model."""
from __future__ import annotations

from statistics import NormalDist

import numpy as np
import polars as pl

from mboostrs.folds import FoldScheme

_LEVELS = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
_BAND_SD = NormalDist().inv_cdf(0.9) - NormalDist().inv_cdf(0.1)


def _predict_quantiles(model, context, query, target, features, seed):
    for n_estimators in (4, 2, 1):
        try:
            frame = model.predict(context, query, target=target, features=features,
                                  num_estimators=n_estimators, quantiles=_LEVELS, seed=seed)
        except RuntimeError as exc:
            if "context-cache budget" not in str(exc):
                raise
        else:
            return np.sort(frame.select([f"q{p}" for p in _LEVELS]).to_numpy(), axis=1)
    raise RuntimeError("no estimator count fits Kumo's context cache")


def _coverage(covered, widths, weights):
    """Weighted coverage overall and by width, with finite-sample tolerance."""
    def summary(mask, practical_tolerance):
        w = weights[mask]
        n_eff = w.sum() ** 2 / (w @ w)
        value = float(np.average(covered[mask], weights=w))
        tolerance = max(practical_tolerance, 3.5 * np.sqrt(0.16 / n_eff))
        return value, abs(value - 0.8) <= tolerance

    overall, ok = summary(np.ones(len(widths), dtype=bool), 0.05)
    strata = np.searchsorted(np.unique(np.quantile(widths, [0.2, 0.4, 0.6, 0.8])), widths,
                            side="right")
    by_width = [summary(strata == group, 0.10) for group in np.unique(strata)]
    return overall, [value for value, _ in by_width], ok and all(good for _, good in by_width)


def kumo_targets(data, target, name, surrogate, folds, groups, time, seed, weights):
    """Return positive spread targets on the model's scale, or a fallback record."""
    from mboostrs.staged import _normalize_groups, _resolve_fold_splits, _validate_time_col

    if not hasattr(surrogate, "predict"):
        if not isinstance(surrogate, str):
            return None, {"source": "residuals", "note": "the supplied specification has no Kumo predictor"}
        try:
            from onceover_kumo import KumoModel

            surrogate = KumoModel(task="regression")
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            return None, {"source": "residuals", "note": str(exc)}

    groups = _normalize_groups(groups, data.columns, target)
    time = _validate_time_col(time, data.columns, target)
    if isinstance(folds, FoldScheme) and not groups and time is None:
        if folds.ordered:
            column = "_kumo_time"
            while column in data.columns:
                column = "_" + column
            data = data.with_columns(pl.Series(column, folds.times if folds.times is not None
                                              else np.arange(data.height)))
            time = column
        elif folds.groups is not None:
            column = "_kumo_groups"
            while column in data.columns:
                column = "_" + column
            data = data.with_columns(pl.Series(column, folds.groups))
            groups = (column,)

    y = data[target].cast(pl.Float64).to_numpy()
    w = np.ones(data.height) if weights is None else weights
    features = [col for col in data.columns if col not in (*groups, target)]
    quantiles = np.full((data.height, len(_LEVELS)), np.nan)
    try:
        splits, _, count, _ = _resolve_fold_splits(
            data, y, folds=5, groups=groups, time_col=time, stratified=False, seed=seed, weights=weights)
        if count != 5 or not features:
            raise ValueError("five Kumo folds with usable predictors are required")
        for train, held in splits:
            train = train[w[train] > 0]
            held = held[w[held] > 0]
            if not train.size or not held.size:
                raise ValueError("a Kumo fold has no positively weighted training or calibration rows")
            quantiles[held] = _predict_quantiles(
                surrogate, data[train.tolist()].select(*features, target),
                data[held.tolist()].select(features), target, features, seed)
        rows = np.flatnonzero(np.isfinite(quantiles).all(axis=1))
        if rows.size == 0:
            raise ValueError("Kumo returned no finite held-out quantile bands")
        q = quantiles[rows]
        lower, upper = q[:, 1], q[:, 5]
        overall, by_width, calibrated = _coverage((lower <= y[rows]) & (y[rows] <= upper),
                                                 upper - lower, w[rows])
        middle = q[:, 4] - q[:, 2]
        valid = middle > 0
        tail = float(np.median((q[valid, 6] - q[valid, 0]) / middle[valid])) if valid.any() else None
        left = q[:, 3] - lower
        valid = left > 0
        skew = float(np.median((upper[valid] - q[valid, 3]) / left[valid])) if valid.any() else None
        evidence = dict(source="kumo", folds=5, coverage=overall, coverage_by_width=by_width,
                        tail_ratio=tail, asymmetry=skew)
        if not calibrated:
            return None, {**evidence, "source": "residuals", "note": "Kumo band failed the coverage check"}
        if name in ("GammaLSS", "LogNormalLSS"):
            if np.any(lower <= 0):
                return None, {**evidence, "source": "residuals", "note": "Kumo band crosses zero on the log scale"}
            lower, upper = np.log(lower), np.log(upper)
        target_values = np.full(data.height, np.nan)
        target_values[rows] = ((upper - lower) / _BAND_SD) ** 2
        if not np.any(target_values[rows] > 0):
            return None, {**evidence, "source": "residuals", "note": "all Kumo bands have zero width"}
        # Zero-weight rows have no effect but can stay in an ordinary fold design.
        target_values[w == 0] = np.nanmean(target_values)
        return target_values, evidence
    except (OSError, RuntimeError, ValueError, pl.exceptions.PolarsError) as exc:
        return None, {"source": "residuals", "note": str(exc)}
