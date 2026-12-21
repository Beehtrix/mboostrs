"""Regression tests for #229: predict() warns once on the default link scale.

The default stays ``type="link"`` (R mboost parity); the first default-scale
prediction on a non-identity-link family must name the scale it returns.
"""
import warnings

import numpy as np
import polars as pl
import pytest

import mboostrs as mb


@pytest.fixture()
def gamma_data():
    rng = np.random.default_rng(0)
    n = 200
    x = rng.normal(size=n)
    y = np.exp(1 + 0.5 * x) * rng.gamma(shape=5.0, scale=0.2, size=n)
    return pl.DataFrame({"x": x, "y": y})


@pytest.fixture()
def gaussian_data():
    rng = np.random.default_rng(0)
    n = 200
    x = rng.normal(size=n)
    y = 1.5 * x + rng.normal(scale=0.3, size=n)
    return pl.DataFrame({"x": x, "y": y})


def _scale_warnings(w):
    return [x for x in w if "default type='link'" in str(x.message)]


def test_gamma_default_predict_warns_once(gamma_data):
    fit = mb.glmboost("y ~ bols(x)", data=gamma_data, family=mb.GammaReg(),
                      control=mb.boost_control(mstop=50, nu=0.1))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        fit.predict()
        fit.predict()  # second call must not warn again
    msgs = _scale_warnings(w)
    assert len(msgs) == 1
    assert "log-mean" in str(msgs[0].message)
    assert "GammaReg" in str(msgs[0].message)


def test_explicit_type_never_warns(gamma_data):
    fit = mb.glmboost("y ~ bols(x)", data=gamma_data, family=mb.GammaReg(),
                      control=mb.boost_control(mstop=50, nu=0.1))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        fit.predict(type="link")
        fit.predict(type="response")
    assert _scale_warnings(w) == []


def test_gaussian_default_predict_does_not_warn(gaussian_data):
    fit = mb.gamboost("y ~ bols(x)", data=gaussian_data, family=mb.Gaussian(),
                      control=mb.boost_control(mstop=50, nu=0.1))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        fit.predict()
        fit.predict_parameters()
    assert _scale_warnings(w) == []


def test_gamboost_gamma_warns(gamma_data):
    fit = mb.gamboost("y ~ bbs(x, df=4)", data=gamma_data, family=mb.GammaReg(),
                      control=mb.boost_control(mstop=50, nu=0.1))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        fit.predict()
    assert len(_scale_warnings(w)) == 1


def test_lss_predict_parameters_defaults_to_response_without_warning():
    rng = np.random.default_rng(1)
    n = 300
    x = rng.normal(size=n)
    y = np.exp(0.5 + 0.3 * x + rng.normal(scale=0.4, size=n))
    data = pl.DataFrame({"x": x, "y": y})
    fit = mb.glmboostLSS("y ~ bols(x)", data=data, family=mb.GammaLSS(),
                         control=mb.boost_control(mstop=30, nu=0.1))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        pp = fit.predict_parameters()
        fit.predict_parameters()
    # #326: an omitted type means the response scale, and never warns.
    assert _scale_warnings(w) == []
    response = fit.predict(type="response")
    assert set(pp) == {"mu", "sigma"}
    for name in ("mu", "sigma"):
        np.testing.assert_allclose(pp[name], np.asarray(response[name]))
    # predict() itself keeps the link-scale default and its #229 warning.
    with pytest.warns(UserWarning, match="default type='link'") as record:
        link = fit.predict()
    message = str(record[0].message)
    assert "predict()" in message
    assert "mu: log-mean" in message
    assert "sigma: log-shape" in message
    for name in ("mu", "sigma"):
        np.testing.assert_allclose(np.asarray(link[name]), np.log(np.asarray(pp[name])))


def test_summary_reports_prediction_scale(gamma_data, gaussian_data):
    fit = mb.glmboost("y ~ bols(x)", data=gamma_data, family=mb.GammaReg(),
                      control=mb.boost_control(mstop=50, nu=0.1))
    d = fit.summary(as_dict=True)
    assert d["prediction_scale"] == "link (log-mean)"
    assert "Default predict scale" in str(fit.summary())

    fitg = mb.glmboost("y ~ bols(x)", data=gaussian_data, family=mb.Gaussian(),
                       control=mb.boost_control(mstop=50, nu=0.1))
    assert fitg.summary(as_dict=True)["prediction_scale"] == \
        "link (identity: same as response)"


@pytest.fixture()
def gamlss_refit():
    rng = np.random.default_rng(42)
    n = 800
    x = rng.uniform(-3, 3, n)
    z = rng.uniform(0, 2, n)
    y = 10 + 2 * np.sin(1.5 * x) + rng.normal(0, np.exp(-0.5 + 0.9 * z))
    data = pl.DataFrame({"y": y, "x": x, "z": z})
    fit = mb.gamlss({"mu": "y ~ bbs(x)", "sigma": "y ~ bols(z)"}, data,
                    family=mb.GaussianLSS())
    grid = data.head(3).with_columns(z=pl.Series([0.0, 1.0, 2.0]))
    return fit, grid


def test_gamlss_refit_default_predict_warns_once(gamlss_refit):
    # #80: the default is log-sigma, and nothing in the array says so.
    fit, grid = gamlss_refit
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        link = fit.predict(grid, parameter="sigma")
        fit.predict(grid, parameter="sigma")
    msgs = _scale_warnings(w)
    assert len(msgs) == 1
    assert "sigma: log-scale" in str(msgs[0].message)
    assert "GaussianLSS" in str(msgs[0].message)
    np.testing.assert_allclose(
        np.exp(np.asarray(link)),
        np.asarray(fit.predict(grid, parameter="sigma", type="response")))


def test_gamlss_refit_explicit_type_never_warns(gamlss_refit):
    fit, grid = gamlss_refit
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        fit.predict(grid, parameter="sigma", type="link")
        fit.predict(grid, parameter="sigma", type="response")
        fit.predict(grid, "sigma", "link")
    assert _scale_warnings(w) == []


def test_gamlss_refit_coef_per_parameter(gamlss_refit):
    fit, _ = gamlss_refit
    coef = fit.coef()
    assert coef.columns == ["parameter", "term", "coefficient", "estimate",
                            "se", "lower", "upper", "identified"]
    assert coef.height == fit.vcov().shape[0]
    assert set(coef["parameter"].to_list()) == {"mu", "sigma"}
    sigma = fit.coef(parameter="sigma")
    assert sigma["term"].to_list() == ["(Intercept)", "bols(z)"]
    intercept = sigma.filter(pl.col("term") == "(Intercept)")["estimate"][0]
    assert intercept == pytest.approx(fit.intercepts["sigma"]["estimate"])
    assert np.all(coef["lower"].to_numpy() <= coef["estimate"].to_numpy())
    assert np.all(coef["estimate"].to_numpy() <= coef["upper"].to_numpy())
    with pytest.raises(ValueError, match="parameter must be one of"):
        fit.coef(parameter="tau")


# ─── GamRefit: the same warning on the other REML refit (#80) ──────


@pytest.fixture()
def count_data():
    rng = np.random.default_rng(3)
    n = 400
    x = rng.uniform(-2, 2, n)
    y = rng.poisson(np.exp(0.5 + 0.6 * np.sin(x)))
    return pl.DataFrame({"x": x, "y": y})


@pytest.mark.parametrize("family, label", [
    ("poisson", "log-mean for Poisson"),
    ("binomial", "log-odds for Binomial"),
])
def test_gam_refit_default_predict_warns_once(count_data, family, label):
    data = count_data if family == "poisson" else count_data.with_columns(
        y=(pl.col("y") > 1).cast(pl.Int64))
    fit = mb.gam("y ~ bbs(x)", data, family=family)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        link = fit.predict(data.head(5))
        fit.predict(data.head(5))
    msgs = _scale_warnings(w)
    assert len(msgs) == 1
    assert label in str(msgs[0].message)
    # Values unchanged: the default is still the link scale.
    np.testing.assert_allclose(link, fit.predict(data.head(5), type="link"))


def test_gam_refit_binomial_label_is_the_full_log_odds(count_data):
    """The boosted Binomial predicts half the log-odds (mboost's +/-1 coding);
    the REML refit predicts the log-odds itself, so the warning must not borrow
    the boosted label."""
    data = count_data.with_columns(y=(pl.col("y") > 1).cast(pl.Int64))
    fit = mb.gam("y ~ bbs(x)", data, family="binomial")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        link = np.asarray(fit.predict(data.head(5)))
    assert "half" not in str(_scale_warnings(w)[0].message)
    np.testing.assert_allclose(1 / (1 + np.exp(-link)),
                               fit.predict(data.head(5), type="response"))


def test_gam_refit_identity_link_and_explicit_type_never_warn(gaussian_data, count_data):
    gaussian = mb.gam("y ~ bbs(x)", gaussian_data)
    poisson = mb.gam("y ~ bbs(x)", count_data, family="poisson")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        gaussian.predict(gaussian_data.head(3))
        poisson.predict(count_data.head(3), type="link")
        poisson.predict(count_data.head(3), type="response")
        poisson.predict(count_data.head(3), "link")
        poisson.predict(count_data.head(3), interval=True, type="link")
    assert _scale_warnings(w) == []


def test_gam_refit_records_its_family(count_data, gaussian_data):
    assert mb.gam("y ~ bbs(x)", count_data, family="poisson").family == "Poisson"
    assert mb.gam("y ~ bbs(x)", gaussian_data).family == "Gaussian"
    boosted = mb.gamboost("y ~ bbs(x)", count_data, family=mb.Poisson(),
                          control=mb.boost_control(mstop=50, nu=0.1))
    assert mb.gam_refit(boosted).family == "Poisson"
