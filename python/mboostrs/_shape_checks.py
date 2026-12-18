"""Paired distributional shape checks with a shared ALE design."""
from __future__ import annotations

import re
from dataclasses import replace
from statistics import NormalDist

import numpy as np
import polars as pl

from mboostrs._names import partition_tilde, split_terms, split_top_level, unquote_name
from mboostrs._refit import refit_spec
from mboostrs.effects import _ale_design, _ale_integrate
from mboostrs.folds import FoldScheme
from mboostrs.staged import _to_polars

_SHAPE = re.compile(r"^bmono\s*\((.*)\)$")
_NORMAL_SPREAD = NormalDist().inv_cdf(.9) - NormalDist().inv_cdf(.1)


def shape_terms(formulas):
    """Parameter, full term, original variable, named shape, solver."""
    from mboostrs.learners import Bmono

    for parameter, formula in formulas.items():
        for term in split_terms(partition_tilde(formula)[2]):
            match = _SHAPE.fullmatch(term)
            if match is None:
                continue
            arg, *rest = [part.strip() for _, part in split_top_level(match[1], ",")]
            model = Bmono(unquote_name(arg), **{
                key.strip(): value.strip().strip("'\"") for key, _, value in (arg.partition("=") for arg in rest)
                if key.strip() in ("constraint", "type")
            })
            yield parameter, term, model.name, model.constraint, model.type


def _raw_recipe(model):
    spec = refit_spec(model)
    if spec.raw_data is not None:
        return replace(spec, formula=spec.raw_formula, arguments=spec.raw_arguments or spec.arguments,
                       transform_recipe=None, response_transform=None, interactions=None,
                       refits_preprocessing=True)
    return spec


def _predictions(model, frame):
    return model.predict(frame, type="response", extrapolation="clip", unseen_levels="average")


def _kumo_parameter(kumo, context, query, target, parameter, fitted, family):
    columns = [c for c in context.columns if c != target]
    positive_log = family == "LogNormalLSS"
    location = family in ("LogNormalLSS", "StudentTLSS")
    if parameter not in (None, "mu", "sigma"):
        return None, f"Kumo quantiles do not identify the {parameter} parameter."
    probabilities = [0.1, 0.9] if parameter == "sigma" else [0.5] if location else []
    p = kumo.predict(context, query.select(columns), target=target, features=columns,
                     num_estimators=2, quantiles=probabilities)
    if parameter != "sigma":
        location_values = p["q0.5"].to_numpy() if location else p["mean"].to_numpy()
        if positive_log:
            if np.any(location_values <= 0):
                return None, "Kumo's median crosses zero on the log scale."
            return np.log(location_values), "log of Kumo's median"
        return location_values, "Kumo median" if location else "Kumo response mean"
    lo, hi = np.sort(p.select("q0.1", "q0.9").to_numpy(), axis=1).T
    if positive_log:
        if np.any(lo <= 0):
            return None, "Kumo's 10–90% band crosses zero on the log scale."
        return (np.log(hi) - np.log(lo)) / _NORMAL_SPREAD, "log-scale 10–90% band"
    if family == "GaussianLSS":
        return (hi - lo) / _NORMAL_SPREAD, "10–90% band divided by the normal band width"
    if family in ("GammaLSS", "NBinomialLSS", "NegativeBinomialLSS"):
        mu = p["mean"].to_numpy()
        variance = ((hi - lo) / _NORMAL_SPREAD) ** 2
        if np.any(mu <= 0) or np.any(variance <= 0):
            return None, "Kumo's band does not yield positive moments for this family."
        if family == "GammaLSS":
            return mu**2 / variance, "Gamma shape from Kumo mean and band-implied variance"
        dispersion = np.maximum((variance - mu) / mu**2, 1e-6)
        return (1.0 / dispersion if family == "NBinomialLSS" else dispersion,
                "NB2 dispersion or size from Kumo mean and band-implied variance")
    if family == "StudentTLSS":
        import mboostrs as mb

        standard = dict(mu=np.zeros_like(lo), sigma=np.ones_like(lo), df=fitted["df"])
        width = mb.StudentTLSS().quantile(.9, standard) - mb.StudentTLSS().quantile(.1, standard)
        return (hi - lo) / width, "10–90% band scaled using the fitted degrees of freedom"
    return None, f"A Kumo scale approximation is unavailable for {family}."


def _path_curve(model, data, variable, parameter, *, bins, kumo=None, target=None,
                contrast=None, shape=None, weights=None):
    from mboostrs._rust import ale_compare_curves, ale_shape

    values = data[variable].cast(pl.Float64).to_numpy()
    weights = np.ones(len(data)) if weights is None else weights
    edges, index, rows, lo, hi = _ale_design(values, weights, bins)
    base = data[rows.tolist()]
    stacked = pl.concat([base.with_columns(pl.Series(variable, v)) for v in (lo, hi)])

    def effect(prediction):
        lower, upper = np.split(prediction, 2)
        local, curve, _, _ = _ale_integrate(edges, index, weights, lower, upper)
        ends = contrast or tuple(float(v) for v in np.quantile(values, [.1, .9]))
        if shape in ("positive", "negative"):
            widths = edges[1:] - edges[:-1]
            overlap = np.maximum(0., np.minimum(ends[1], edges[1:]) - np.maximum(ends[0], edges[:-1]))
            violations, change = [], float(local @ (overlap / widths))
        else:
            violations, change = ale_shape(edges.tolist(), local.tolist(), shape, *ends)
        return dict(curve=curve.tolist(), edges=edges.tolist(), local_change=local.tolist(),
                    violation_ranges=violations, contrast=change, endpoints=list(ends))

    predictions = _predictions(model, stacked)
    selected = predictions if parameter is None else predictions[parameter]
    out = effect(np.asarray(selected))
    if kumo is not None:
        predicted, convention = _kumo_parameter(
            kumo, data, stacked, target, parameter, predictions, type(model._family).__name__)
        if predicted is None:
            out["kumo"] = {"note": convention}
        else:
            out["kumo"] = {**effect(predicted), "parameter_convention": convention}
            differences, rmse = ale_compare_curves(out["curve"], out["kumo"]["curve"])
            out["kumo"].update(curve_rmse=rmse, fitted_minus_kumo=differences)
    return out


def _scored(model, held, target, weights, level=0.9):
    y = held[target].cast(pl.Float64).to_numpy()
    prediction = _predictions(model, held)
    if isinstance(prediction, dict):
        family = model._family
        mu = family.mean(prediction)
        link = model.predict(held, type="link", extrapolation="clip", unseen_levels="average")
        from mboostrs._rust import lss_row_nll

        eta = [np.ascontiguousarray(link[p], dtype=float) for p in family.param_names]
        nll, _ = lss_row_nll(family._rust_name, family.n_params, y, eta)
        try:
            alpha = (1. - level) / 2.
            lo, hi = family.quantile(np.asarray([[alpha], [1. - alpha]]), prediction)
            coverage = float(np.average((lo <= y) & (y <= hi), weights=weights))
            width = float(np.average(hi - lo, weights=weights))
        except (NotImplementedError, ValueError, RuntimeError):
            coverage, width = None, None
        return dict(rmse=float(np.sqrt(np.average((y - mu) ** 2, weights=weights))),
                    nll=float(np.average(nll, weights=weights)),
                    coverage=coverage, width=width)
    return dict(rmse=float(np.sqrt(np.average((y - prediction) ** 2, weights=weights))),
                nll=None, coverage=None, width=None)


def _complete_frame(frame, formulas, target, folds, weights):
    from mboostrs.formula import term_variables

    used = {var for formula in formulas.values() for var in term_variables(partition_tilde(formula)[2])}
    complete = pl.lit(True)
    for name in sorted({target} | used.intersection(frame.columns)):
        col = pl.col(name)
        complete &= col.is_finite() if frame[name].dtype.is_float() else col.is_not_null()
    keep = frame.select(complete.fill_null(False)).to_series().to_numpy()
    if weights is not None:
        if len(weights) != frame.height:
            raise ValueError("training weights must align with the declaration data")
        weights = np.asarray(weights)[keep]
    if isinstance(folds, FoldScheme) and not np.all(keep):
        folds = folds.take(keep)
    return frame.filter(pl.Series(keep)), folds, weights, int(np.count_nonzero(~keep))


def check_shapes(model, data, *, folds, seed, surrogate, contrast, bins):
    from mboostrs._rust import declaration_restriction_cost
    from mboostrs.cvrisk import cv_weights
    from mboostrs.declarations import DeclarationCheck, _unconstrained
    from mboostrs.formula import parse_response

    frame = _to_polars(data)
    spec = _raw_recipe(model)
    lss = isinstance(spec.formula, dict)
    formulas = spec.formula if lss else {None: spec.formula}
    target = parse_response(next(iter(formulas.values())))
    if not isinstance(target, str):
        raise ValueError("shape comparison needs one plain response column")
    frame, folds, observations, dropped = _complete_frame(
        frame, formulas, target, folds, spec.arguments.get("weights"))
    design = folds if isinstance(folds, FoldScheme) else cv_weights(frame.height, type="kfold", B=folds, seed=seed)
    bag = np.asarray(design)
    if bag.shape[0] != frame.height:
        raise ValueError("FoldScheme does not match the declaration data rows")
    judge = (design.judge if design.judge is not None else design.held_out) if isinstance(
        design, FoldScheme) else bag == 0
    if isinstance(surrogate, str):
        if surrogate == "kumo":
            from onceover_kumo import KumoModel

            surrogate = KumoModel(task="regression")
        elif surrogate == "none":
            surrogate = None
        else:
            raise ValueError("surrogate must be 'none', 'kumo' or a Kumo predictor")
    held_weights = np.ones(frame.height) if observations is None else observations
    includes_case_weights = isinstance(design, FoldScheme) and np.array_equal(design.base_weights, observations)
    results = []
    for parameter, term, variable, shape, solver in shape_terms(formulas):
        relaxed = {**formulas, parameter: _unconstrained(formulas[parameter], term)}
        unrestricted = replace(spec, formula=relaxed if lss else relaxed[None])
        fold_scores = []
        for j in range(bag.shape[1]):
            train = np.flatnonzero((bag[:, j] > 0) & (held_weights > 0))
            held = np.flatnonzero(judge[:, j] & (held_weights > 0))
            if not held.size:
                continue
            assess = frame[held.tolist()]
            train_weights = bag[train, j]
            if not includes_case_weights:
                train_weights = train_weights * held_weights[train]
            fit_u = unrestricted.build(data=frame[train.tolist()], weights=train_weights)
            fit_c = spec.build(data=frame[train.tolist()], weights=train_weights)
            fold_scores.append({"rows": len(held), "unrestricted": _scored(fit_u, assess, target, held_weights[held]),
                                "restricted": _scored(fit_c, assess, target, held_weights[held])})
        if len(fold_scores) < 2:
            raise ValueError("shape comparison needs at least two positively weighted assessment folds")
        criterion = "nll" if lss else "rmse"
        avg, se, tradeoff = declaration_restriction_cost(
            [r["restricted"][criterion] for r in fold_scores],
            [r["unrestricted"][criterion] for r in fold_scores], 0.01,
        )
        curve = _path_curve(unrestricted.build(data=frame, weights=observations), frame, variable, parameter, bins=bins,
                            kumo=surrogate, target=target, contrast=contrast, shape=shape, weights=observations)
        enforcement = "exact" if solver in ("quad.prog", "quadprog") else "approximate"
        if 'by=' in term.replace(" ", ""):
            enforcement += " on the coefficient function"
        agrees = not curve["violation_ranges"]
        if shape in ("positive", "negative"):
            agrees = curve["contrast"] * (1 if shape == "positive" else -1) >= 0
        evidence = {**curve, "parameter": parameter, "scale": "response", "fold_scores": fold_scores,
                    "rows": frame.height, "rows_dropped": dropped,
                    "enforcement": enforcement, "enforcement_scope": "constrained spline on its fitted support",
                    "prediction_tradeoff": tradeoff,
                    "mean_paired_loss_change": avg, "paired_standard_error": se, "loss": criterion,
                    "contrast_population": "observed rows in each ALE interval, other covariates unchanged"}
        verdict = "agrees" if agrees else "contradicts" if tradeoff == "costly" else "inconclusive"
        results.append(DeclarationCheck(f"{shape}({variable})", shape, variable, "shape", verdict,
                                        f"The restriction is {tradeoff} on paired held-out {criterion.upper()}.",
                                        evidence))
    return results
