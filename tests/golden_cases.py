"""End-to-end output snapshots: the cases behind `tests/golden/*.json`.

Each case fits one model with fixed data and seeds and returns the numbers a
refactor must not move: predictions, the risk path and the learner chosen at
each iteration for the explicit models; predictions, stage names, stage
iteration counts and the chosen family for `staged` and `autofit`; and the
final formula, iteration count and predictions for `discover`.

`tools/generate_golden.py` writes them; `tests/test_golden_snapshots.py`
recomputes them and compares. The refactoring plan (REFACTORING.md, Phase 0)
requires every phase except the one that retires the legacy automatic
search to reproduce these exactly.

Only attributes that both boosted-model classes share are read, so the
snapshots survive merging `GLMBoostModel` into `GAMBoostModel`.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import polars as pl

import mboostrs as mb

N = 200
SEED = 20261212


def _base_frame(seed: int = SEED, n: int = N) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.uniform(-2.0, 2.0, n)
    z = rng.uniform(-2.0, 2.0, n)
    w = rng.normal(0.0, 1.0, n)
    g = rng.choice(["a", "b", "c", "d"], size=n)
    eta = 0.6 * x + np.sin(1.5 * z) + np.where(g == "b", 0.5, 0.0) - np.where(g == "d", 0.4, 0.0)
    return pl.DataFrame({"x": x, "z": z, "w": w, "g": g, "eta": eta})


def _with_response(family: str, frame: pl.DataFrame, seed: int = SEED + 1) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    eta = frame["eta"].to_numpy()
    n = frame.height
    if family in {"Gaussian", "Laplace", "Quantile", "Expectile", "Huber", "GaussReg"}:
        y = eta + rng.standard_t(4, n) * 0.5
    elif family in {"Binomial", "AdaExp", "HingeLoss", "AUC"}:
        y = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-1.5 * eta))).astype(float)
    elif family in {"Poisson", "NBinomial", "Hurdle"}:
        mu = np.exp(0.3 + 0.6 * eta)
        y = rng.poisson(mu).astype(float)
        if family == "NBinomial":
            y = rng.negative_binomial(3, 3 / (3 + mu)).astype(float)
        if family == "Hurdle":
            y = np.where(rng.uniform(size=n) < 0.3, 0.0, y)
    elif family == "GammaReg":
        mu = np.exp(0.5 + 0.4 * eta)
        y = rng.gamma(3.0, mu / 3.0)
    elif family in {"CoxPH", "Weibull", "Loglog", "Lognormal", "Gehan", "Cindex"}:
        t = rng.exponential(np.exp(-0.5 * eta))
        c = rng.exponential(1.5, n)
        return frame.with_columns(pl.Series("time", np.minimum(t, c)), pl.Series("event", (t <= c).astype(float)))
    elif family == "PropOdds":
        y = 1.0 + np.digitize(eta + rng.logistic(size=n) * 0.5, [-0.5, 0.5]).astype(float)
    elif family == "Multinomial":
        y = np.digitize(eta + rng.normal(size=n) * 0.5, [-0.4, 0.6]).astype(float)
    else:  # pragma: no cover - guarded by FAMILIES
        raise KeyError(family)
    return frame.with_columns(pl.Series("y", y))


FAMILIES: dict[str, Callable[[], Any]] = {
    "Gaussian": lambda: mb.Gaussian(),
    "Binomial": lambda: mb.Binomial(),
    "Poisson": lambda: mb.Poisson(),
    "Laplace": lambda: mb.Laplace(),
    "GammaReg": lambda: mb.GammaReg(),
    "GaussReg": lambda: mb.GaussReg(),
    "AdaExp": lambda: mb.AdaExp(),
    "Quantile": lambda: mb.Quantile(tau=0.3),
    "Expectile": lambda: mb.Expectile(tau=0.7),
    "Huber": lambda: mb.Huber(),
    "NBinomial": lambda: mb.NBinomial(),
    "Hurdle": lambda: mb.Hurdle(),
    "PropOdds": lambda: mb.PropOdds(n_levels=3),
    "CoxPH": lambda: mb.CoxPH(),
    "Weibull": lambda: mb.Weibull(),
    "Loglog": lambda: mb.Loglog(),
    "Lognormal": lambda: mb.Lognormal(),
    "HingeLoss": lambda: mb.HingeLoss(),
    "Multinomial": lambda: mb.Multinomial(n_classes=3),
    "AUC": lambda: mb.AUC(),
    "Gehan": lambda: mb.Gehan(),
    "Cindex": lambda: mb.Cindex(),
}

SURVIVAL = {"CoxPH", "Weibull", "Loglog", "Lognormal", "Gehan", "Cindex"}

# (name, fitting function, right-hand side)
LEARNER_SETS: list[tuple[str, str, str]] = [
    ("glm", "glmboost", "x + z + w"),
    ("bols", "gamboost", "bols(x) + bols(z) + bols(g)"),
    ("bbs", "gamboost", "bbs(x, df=4) + bbs(z, df=4) + bbs(w, df=4)"),
    ("bmono", "gamboost", "bmono(x, constraint='increasing', df=4) + bbs(z, df=4)"),
    ("brandom", "gamboost", "bbs(x, df=4) + brandom(g, df=2)"),
    ("bspatial", "gamboost", "bspatial(x, z, df=6)"),
    ("btree", "gamboost", "btree(x, z, w, maxdepth=2)"),
    ("brad", "gamboost", "brad(x, z, df=10, kernel='matern32', scale=True)"),
    ("mixed", "gamboost", "bols(w) + bbs(x, df=4) + bbs(z, df=4) + brandom(g, df=2)"),
]

CONTROLS: dict[str, dict[str, Any]] = {
    "m80_nu01": {"mstop": 80, "nu": 0.1},
    "m40_nu03": {"mstop": 40, "nu": 0.3},
    "m60_oob": {"mstop": 60, "nu": 0.1, "selection": "oob", "selection_seed": 3},
}

# The control variants run for the three families most fits use.
CONTROL_FAMILIES = {"Gaussian", "Binomial", "Poisson"}

# Multinomial fits only linear, spline and random-effect learners with gamboost.
MULTINOMIAL_SETS = {"bols", "bbs", "brandom", "mixed"}


def _array(value: Any) -> list[float]:
    arr = np.asarray(value, dtype=np.float64)
    return [float(v) for v in arr.ravel()]


def _boost_case(family: str, learner_set: str, control: str) -> dict[str, Any]:
    _, fun, rhs = next(s for s in LEARNER_SETS if s[0] == learner_set)
    data = _with_response(family, _base_frame())
    lhs = "Surv(time, event)" if family in SURVIVAL else "y"
    fit = getattr(mb, fun)(
        f"{lhs} ~ {rhs}",
        data,
        family=FAMILIES[family](),
        control=mb.boost_control(**CONTROLS[control]),
    )
    return {
        "predict_link": _array(fit.predict(newdata=data, type="link")),
        "risk": _array(fit.risk),
        "selected": [str(s) for s in fit.selected],
    }


def boost_cases() -> dict[str, Callable[[], dict[str, Any]]]:
    cases: dict[str, Callable[[], dict[str, Any]]] = {}
    for family in FAMILIES:
        for learner_set, _, _ in LEARNER_SETS:
            if family == "Multinomial" and learner_set not in MULTINOMIAL_SETS:
                continue
            controls = CONTROLS if family in CONTROL_FAMILIES else {"m80_nu01": None}
            for control in controls:
                key = f"boost/{family}/{learner_set}/{control}"
                cases[key] = lambda f=family, s=learner_set, c=control: _boost_case(f, s, c)
    return cases


def _lss_case() -> dict[str, Any]:
    data = _with_response("Gaussian", _base_frame())
    fit = mb.gamboostLSS(
        "y ~ bbs(x, df=4) + bbs(z, df=4)",
        data,
        families=mb.GaussianLSS(),
        control=mb.boost_control(mstop=60, nu=0.1),
    )
    out: dict[str, Any] = {}
    pars = fit.predict(newdata=data, type="link")
    if isinstance(pars, dict):
        for name, value in pars.items():
            out[f"predict_link_{name}"] = _array(value)
    else:
        out["predict_link"] = _array(pars)
    return out


# Real datasets named in the plan: bodyfat, munichrent and mcycle.
DATASETS: dict[str, tuple[Callable[[], pl.DataFrame], str]] = {
    "bodyfat": (lambda: mb.datasets.bodyfat(), "DEXfat"),
    "mcycle": (lambda: mb.datasets.motorcycle(), "accel"),
    "munichrent": (lambda: mb.datasets.munich_rent().drop("rentsqm"), "rent"),
}


def _staged_summary(model: Any, data: pl.DataFrame) -> dict[str, Any]:
    return {
        "predict": _array(model.predict(data)),
        "stage_names": [str(s) for s in model.stage_names],
        "stage_status": [str(s.status) for s in model.stages],
        "stage_mstop": [int(s.mstop) for s in model.stages],
        "family": type(model.family).__name__,
        "cv_risk": float(model.cv_risk),
    }


def _autofit_case(dataset: str) -> dict[str, Any]:
    load, target = DATASETS[dataset]
    data = load()
    model = mb.autofit(data, target, surrogate="none", folds=5, seed=SEED)
    return _staged_summary(model, data)


def _staged_case(dataset: str) -> dict[str, Any]:
    load, target = DATASETS[dataset]
    data = load()
    features = [c for c in data.columns if c != target and data[c].dtype.is_numeric()]
    rhs = " + ".join(f"bbs({c}, df=4)" for c in features[:4])
    model = (
        mb.staged(data, target, family="auto", folds=5, seed=SEED)
        .boost(rhs, name="main")
        .boost(f"btree({', '.join(features[:3])}, maxdepth=3)", name="tree")
    )
    return _staged_summary(model, data)


def _discover_case(dataset: str) -> dict[str, Any]:
    load, target = DATASETS[dataset]
    data = load()
    result = mb.discover(data, target, seed=SEED)
    return {
        "formula": str(result.formula),
        "spread_formula": str(result.spread_formula),
        "mstop": [int(v) for v in np.ravel(np.asarray(result.mstop))],
        "predict": _predictions(result.model.predict(newdata=data, type="response")),
    }


def _predictions(pred: Any) -> Any:
    """An LSS model predicts one array per distribution parameter."""
    if isinstance(pred, dict):
        return {name: _array(values) for name, values in sorted(pred.items())}
    return _array(pred)


def all_cases() -> dict[str, Callable[[], dict[str, Any]]]:
    cases = boost_cases()
    cases["lss/GaussianLSS/bbs/m60_nu01"] = _lss_case
    for dataset in DATASETS:
        cases[f"autofit/{dataset}"] = lambda d=dataset: _autofit_case(d)
        cases[f"staged/{dataset}"] = lambda d=dataset: _staged_case(d)
        cases[f"discover/{dataset}"] = lambda d=dataset: _discover_case(d)
    return cases


def run_case(fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """Run one case; a case the current code cannot fit records its error."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return {"status": "ok", **fn()}
        except Exception as exc:  # noqa: BLE001 - the error text is the snapshot
            return {"status": "error", "error": f"{type(exc).__name__}: {exc}"[:300]}


RTOL = 1e-12
ATOL = 1e-12


def compare(expected: dict[str, Any] | None, actual: dict[str, Any]) -> str | None:
    """Describe the first difference between two snapshots, or return None."""
    if expected is None:
        return "no recorded snapshot"
    if set(expected) != set(actual):
        return f"fields {sorted(expected)} became {sorted(actual)}"
    for field, want in expected.items():
        got = actual[field]
        if isinstance(want, list) and want and isinstance(want[0], float):
            a, b = np.asarray(want, dtype=np.float64), np.asarray(got, dtype=np.float64)
            if a.shape != b.shape:
                return f"{field}: length {a.size} became {b.size}"
            if not np.allclose(b, a, rtol=RTOL, atol=ATOL, equal_nan=True):
                i = int(np.argmax(np.abs(b - a)))
                return f"{field}[{i}]: {a[i]!r} became {b[i]!r}"
        elif isinstance(want, float):
            if not np.isclose(got, want, rtol=RTOL, atol=ATOL, equal_nan=True):
                return f"{field}: {want!r} became {got!r}"
        elif want != got:
            return f"{field}: {str(want)[:120]} became {str(got)[:120]}"
    return None
