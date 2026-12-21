"""#148: every prediction-effect function runs on every public fit type it
claims to support, so a consumer that assumes the boosted predict signature
cannot come back on another fit type."""

import warnings

import numpy as np
import polars as pl
import pytest

import mboostrs as mb

DISTRIBUTIONAL = {"gamboostLSS", "gamlss", "gamlss_refit"}


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    n = 600
    x = rng.uniform(1, 5, n)
    z = rng.normal(size=n)
    y = 3 + x + rng.normal(size=n) * np.exp(0.3 * z)
    return pl.DataFrame({"y": y, "x": x, "z": z})


@pytest.fixture(scope="module")
def fits(data):
    lss_formulas = {"mu": "y ~ bbs(x)", "sigma": "y ~ bbs(z)"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        boosted = mb.gamboost("y ~ bbs(x) + bbs(z)", data)
        lss = mb.gamboostLSS(lss_formulas, data, family=mb.GaussianLSS())
        return {
            "glmboost": mb.glmboost("y ~ x + z", data),
            "gamboost": boosted,
            "gam": mb.gam("y ~ bbs(x) + bbs(z)", data),
            "gam_refit": mb.gam_refit(boosted),
            "gamboostLSS": lss,
            "gamlss": mb.gamlss(lss_formulas, data, family=mb.GaussianLSS()),
            "gamlss_refit": mb.gamlss_refit(lss),
        }


CALLS = {
    "prediction_contrast": lambda f, d, extra: mb.prediction_contrast(f, d, "x", 2.0, 3.0, **extra),
    "average_marginal_effect": lambda f, d, extra: mb.average_marginal_effect(f, d, "x", **extra),
    "average_elasticity": lambda f, d, extra: mb.average_elasticity(f, d, "x", **extra),
    "accumulated_local_effect": lambda f, d, extra: mb.accumulated_local_effect(
        f, d, "x", **extra),
    "prediction_profile": lambda f, d, extra: mb.prediction_profile(f, d, "x", **extra),
}
FIT_TYPES = ["glmboost", "gamboost", "gam", "gam_refit", "gamboostLSS", "gamlss",
             "gamlss_refit"]


@pytest.mark.parametrize("function", sorted(CALLS))
@pytest.mark.parametrize("fit_type", FIT_TYPES)
def test_each_effect_function_runs_on_each_fit_type(fits, data, function, fit_type):
    extra = {"parameter": "mu"} if fit_type in DISTRIBUTIONAL else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = CALLS[function](fits[fit_type], data, extra)
    assert result is not None


@pytest.mark.parametrize("fit_type", sorted(DISTRIBUTIONAL))
def test_distributional_contrast_runs_on_each_distributional_fit(fits, data, fit_type):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = mb.distributional_contrast(fits[fit_type], data, "x", 2.0, 3.0,
                                            quantity="mean")
    assert result.estimate == pytest.approx(1.0, abs=0.3)


@pytest.mark.parametrize("fit_type", ["gamlss", "gamlss_refit"])
def test_mstop_on_a_distributional_refit_is_refused_by_name(fits, data, fit_type):
    with pytest.raises(ValueError, match="mstop is only valid for a boosted model"):
        mb.distributional_contrast(fits[fit_type], data, "x", 2.0, 3.0,
                                   quantity="mean", mstop=50)
