"""#121: a boosted Binomial fit's coef() is on mboost's half log-odds scale,
and the first call says so; the numbers keep mboost's coding."""

import warnings

import numpy as np
import polars as pl
import pytest

import mboostrs as mb


@pytest.fixture(scope="module")
def exposure():
    rng = np.random.default_rng(0)
    n = 4000
    exposed = rng.integers(0, 2, n).astype(float)
    p = 1 / (1 + np.exp(-(-0.5 + 1.13 * exposed)))
    y = (rng.uniform(size=n) < p).astype(float)
    return pl.DataFrame({"y": y, "exposed": exposed})


def _scale_warnings(caught):
    return [w for w in caught if "half log-odds" in str(w.message)]


def _call(function):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = function()
    return out, _scale_warnings(caught)


def _glm(data, family):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return mb.glmboost("y ~ exposed", data, family=family,
                           control=mb.boost_control(mstop=2000))


def test_glmboost_binomial_coef_names_its_scale_once(exposure):
    model = _glm(exposure, mb.Binomial())
    coefficients, caught = _call(model.coef)
    assert len(caught) == 1
    assert "exp(2 * coefficient) the odds ratio" in str(caught[0].message)
    assert caught[0].filename == __file__
    _, again = _call(model.coef)
    assert again == []
    y = exposure["y"].to_numpy()
    x = exposure["exposed"].to_numpy()
    odds = [y[x == v].mean() / (1 - y[x == v].mean()) for v in (0.0, 1.0)]
    assert 2 * coefficients["exposed"] == pytest.approx(np.log(odds[1] / odds[0]), abs=0.01)


def test_internal_reads_leave_the_warning_for_the_caller(exposure):
    model = _glm(exposure, mb.Binomial())
    _, caught = _call(lambda: model.summary())
    assert caught == []
    _, caught = _call(model.coef)
    assert len(caught) == 1


def test_gamboost_binomial_coef_names_its_scale(exposure):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = mb.gamboost("y ~ bols(exposed)", exposure, family=mb.Binomial())
    _, caught = _call(model.coef)
    assert len(caught) == 1


def test_gaussian_and_refit_coefficients_are_silent(exposure):
    _, caught = _call(_glm(exposure, mb.Gaussian()).coef)
    assert caught == []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        refit = mb.gam("y ~ bols(exposed)", exposure, family="binomial")
    _, caught = _call(refit.coef)
    assert caught == []


@pytest.mark.parametrize("surface", ["coefficients_", "coef_path"])
def test_each_coefficient_surface_names_its_scale_once(exposure, surface):
    model = _glm(exposure, mb.Binomial())

    def read():
        return model.coefficients_ if surface == "coefficients_" else model.coef_path()

    values, caught = _call(read)
    assert len(caught) == 1
    assert caught[0].filename == __file__
    final = values["exposed"] if surface == "coefficients_" else values["exposed"][-1]
    assert final != 0.0
    _, again = _call(read)
    assert again == []
    # One warning per model, whichever surface reads first.
    _, after = _call(model.coef)
    assert after == []


def test_confint_bootstrap_reads_quietly(exposure):
    model = _glm(exposure.head(600), mb.Binomial())
    _, caught = _call(lambda: model.confint(B=4, B_mstop=0, seed=1))
    assert caught == []
    _, caught = _call(lambda: model.confint(B=4, B_mstop=0, seed=1, n_jobs=2))
    assert caught == []
