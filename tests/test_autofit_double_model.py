"""autofit with GaussianLSS or GammaLSS fits the double model (mboostrs.double_model)."""
from __future__ import annotations

import pickle
import warnings

import numpy as np
import polars as pl
import pytest

import mboostrs as mb
from mboostrs._extrapolation import ExtrapolationWarning

FAST = {"surrogate": "none", "folds": 3, "seed": 0, "max_mstop": 300,
        "include_radial": False, "include_tree": False, "joint_refit": "none"}


def _gaussian(n: int, seed: int = 1) -> tuple[pl.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    x1, x2, x3 = rng.uniform(-2, 2, n), rng.uniform(0, 2, n), rng.uniform(-2, 2, n)
    sd = 0.2 + 0.5 * x2
    y = np.sin(x1) + sd * rng.normal(size=n)
    return pl.DataFrame({"x1": x1, "x2": x2, "x3": x3, "y": y}), sd


def _gamma(n: int, seed: int = 2) -> tuple[pl.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    x1, x2, x3 = rng.uniform(-2, 2, n), rng.uniform(0, 2, n), rng.uniform(-2, 2, n)
    mu = np.exp(1 + 0.5 * np.sin(x1))
    shape = 1 / (0.05 + 0.3 * x2)
    y = rng.gamma(shape, mu / shape)
    return pl.DataFrame({"x1": x1, "x2": x2, "x3": x3, "y": y}), shape


def _fit(*args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExtrapolationWarning)
        return mb.autofit(*args, **kwargs)


def _covered(model, test: pl.DataFrame, level: float) -> float:
    pi = model.prediction_interval(test, level)
    y = test["y"].to_numpy()
    return float(np.mean((y >= pi["lower"].to_numpy()) & (y <= pi["upper"].to_numpy())))


def test_gaussian_double_model_recovers_the_standard_deviation_and_covers():
    data, sd = _gaussian(1200)
    train, test = data[:800], data[800:]
    model = _fit(train, "y", family=mb.GaussianLSS(), **FAST)

    assert isinstance(model, mb.DoubleModel)
    assert model.family_name == "GaussianLSS"
    p = model.params(test)
    assert np.corrcoef(p["sigma"], sd[800:])[0, 1] > 0.95
    assert np.sqrt(np.mean((p["sigma"] - sd[800:]) ** 2)) < 0.1
    assert abs(_covered(model, test, 0.9) - 0.9) < 0.05
    # The spread search selected the driver of the spread.
    assert any("x2" in t for t in model.rounds[-1]["spread_terms"])
    # The rounds are recorded; converged means the last two selected the same terms.
    assert 1 <= len(model.rounds) <= 3
    if model.converged:
        assert model.rounds[-1]["mean_terms"] == model.rounds[-2]["mean_terms"]
        assert model.rounds[-1]["spread_terms"] == model.rounds[-2]["spread_terms"]
    # The string spelling fits the same model.
    same = _fit(train, "y", family="gaussianlss", **FAST)
    np.testing.assert_allclose(same.params(test)["sigma"], p["sigma"], rtol=1e-12)


def test_gamma_double_model_recovers_the_shape_and_covers():
    data, shape = _gamma(1200)
    train, test = data[:800], data[800:]
    model = _fit(train, "y", family=mb.GammaLSS(), **FAST)

    assert model.family_name == "GammaLSS"
    p = model.params(test)
    assert np.all(p["mu"] > 0) and np.all(p["sigma"] > 0)
    assert np.corrcoef(np.log(p["sigma"]), np.log(shape[800:]))[0, 1] > 0.9
    assert abs(_covered(model, test, 0.9) - 0.9) < 0.05


def test_double_model_uses_the_family_distribution_functions():
    data, _ = _gaussian(400)
    # The response's raw name is also the sanitized name of a predictor.
    data = data.rename({"x1": "x 1", "y": "x_1"})
    model = _fit(data, "x_1", family=mb.GaussianLSS(),
                 **{**FAST, "include_tree": True, "gate": 1.0})
    new = data[:7]
    p = model.params(new)
    fam = mb.GaussianLSS()

    probs = np.linspace(0.1, 0.9, 7)
    np.testing.assert_allclose(model.quantile(new, probs), fam.quantile(probs, p), rtol=1e-12)
    pi = model.prediction_interval(new, 0.8)
    assert pi.columns == ["index", "lower", "median", "upper", "level", "lower_prob",
                          "upper_prob"]
    np.testing.assert_allclose(pi["lower"].to_numpy(), fam.quantile(np.full(7, 0.1), p))
    np.testing.assert_allclose(pi["median"].to_numpy(), p["mu"])
    y = new["x_1"].to_numpy()
    np.testing.assert_allclose(model.log_density(new), np.log(fam.pdf(y, p)), rtol=1e-10)
    np.testing.assert_allclose(model.predict(new), p["mu"])
    np.testing.assert_allclose(model.predict(new, parameter="sigma"), p["sigma"])
    # sigma is the square root of the spread model's prediction (the variance).
    features = new.drop("x_1")
    np.testing.assert_allclose(p["sigma"] ** 2, model.spread_model.predict(features), rtol=1e-12)
    # A frame without the response predicts the same.
    np.testing.assert_allclose(model.params(features)["sigma"], p["sigma"])
    with pytest.raises(ValueError, match="p must be in"):
        model.quantile(features, np.nan)

    clone = pickle.loads(pickle.dumps(model))
    np.testing.assert_allclose(clone.params(new)["sigma"], p["sigma"])
    assert "GaussianLSS" in model.summary() and "DoubleModel" in repr(model)
    assert set(model.formulas) == {"mu", "sigma"}
    # The high gate rejected the tree in the initial mean search.
    assert "tree" in model.spread_model.stage_names
    assert "tree" not in model.mean_model.stage_names


def test_double_model_gamma_sigma_is_the_shape():
    data, _ = _gamma(400)
    model = _fit(data, "y", family="gammalss", **FAST)
    new = data[:5]
    np.testing.assert_allclose(model.params(new)["sigma"],
                               1.0 / model.spread_model.predict(new), rtol=1e-12)


def test_double_model_takes_weights_and_time_folds():
    data, _ = _gaussian(360)
    w = np.r_[np.zeros(40), np.ones(320)]
    weighted = _fit(data, "y", family=mb.GaussianLSS(), weights=w, **FAST)
    assert weighted.weighted and weighted.mean_model.weighted
    # A zero-weight response contributes no residual information to the spread.
    moved = data.with_columns(pl.Series("y", np.r_[np.full(40, 50.0), data["y"][40:]]))
    again = _fit(moved, "y", family=mb.GaussianLSS(), weights=w, **FAST)
    new = data[100:110]
    for name in ("mu", "sigma"):
        np.testing.assert_allclose(again.params(new)[name], weighted.params(new)[name],
                                   rtol=1e-4)

    # Rolling-origin folds leave the first window without out-of-fold
    # predictions; the spread search reads the other rows only.
    timed = data.with_columns(pl.Series("t", np.arange(data.height)))
    model = _fit(timed, "y", family=mb.GaussianLSS(), time="t", **FAST)
    held = np.isfinite(model.mean_model.oof_predictions())
    assert not held.all()
    assert len(model.spread_model.oof_predictions()) == int(held.sum())
    assert np.all(np.isfinite(model.params(timed.filter(pl.Series(held)))["sigma"]))

    # A supplied k-fold scheme holds out every row and is used as it is.
    scheme = mb.grouped_folds(np.arange(data.height) % 30, B=3, seed=0)
    given = _fit(data, "y", family=mb.GaussianLSS(), **{**FAST, "folds": scheme})
    assert len(given.spread_model.oof_predictions()) == data.height
    assert given.spread_model.folds_supplied

    # A supplied rolling scheme drops the fold that trains on the first window.
    rolling = mb.rolling_folds(data.height, 3)
    rolled = _fit(data, "y", family=mb.GaussianLSS(), **{**FAST, "folds": rolling})
    held = np.isfinite(rolled.mean_model.oof_predictions())
    assert len(rolled.spread_model.oof_predictions()) == int(held.sum()) < data.height


def test_double_model_refusals():
    data, _ = _gaussian(120)
    with pytest.raises(NotImplementedError, match="GaussianLSS, GammaLSS"):
        mb.autofit(data, "y", family=mb.BetaLSS(), **FAST)
    with pytest.raises(ValueError, match="cannot fit a censored survival response"):
        mb.autofit(data, "y", family=mb.LogNormalLSS(), **FAST)
    with pytest.raises(ValueError, match="location-scale family already models the spread"):
        mb.autofit(data, "y", family=mb.GaussianLSS(), copula=True, **FAST)
    with pytest.raises(ValueError, match="positive response"):
        mb.autofit(data, "y", family=mb.GammaLSS(), **FAST)
    with pytest.raises(ValueError, match="finite response"):
        mb.autofit(data.with_columns(pl.lit(float("nan")).alias("y")), "y",
                   family=mb.GaussianLSS(), **FAST)
    with pytest.raises(ValueError, match="joint_refit must be"):
        mb.autofit(data, "y", family=mb.GaussianLSS(), **{**FAST, "joint_refit": "invalid"})
    # One-parameter families still return a staged model.
    assert isinstance(_fit(data, "y", family="gaussian", **FAST), mb.StagedBoostModel)


def test_copula_calls_warn_and_still_fit():
    data, _ = _gaussian(120)
    with pytest.warns(FutureWarning, match="copula=True is deprecated"):
        automatic = mb.autofit(data, "y", family="gaussian", copula=True, **FAST)
    with pytest.warns(FutureWarning, match="copula=True is deprecated"):
        specified = mb.staged(data, "y", "bols(x1)", family="gaussian", copula=True,
                              folds=3, mstop=10)
    assert automatic.copula and specified.copula
