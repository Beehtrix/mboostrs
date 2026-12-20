"""Issue #139: with exactly collinear terms (age-period-cohort), the refit's
summary and contrast() no longer present the arbitrary split as an estimate."""

import warnings

import numpy as np
import polars as pl
import pytest

import mboostrs as mb


@pytest.fixture(scope="module")
def apc():
    rng = np.random.default_rng(0)
    n = 6000
    age = rng.integers(20, 70, n)
    period = rng.integers(2000, 2020, n)
    cohort = period - age
    y = 50 - 0.015 * (age - 45) ** 2 - 0.15 * (cohort - 1965) + rng.normal(0, 3, n)
    data = pl.DataFrame({"age": age, "period": period, "cohort": cohort, "outcome": y})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = mb.gam("outcome ~ bbs(age) + bols(period) + bols(cohort)", data)
    return fit, data


def test_unidentified_terms_are_named(apc):
    fit, _ = apc
    assert set(fit.unidentified_terms) == {"bbs(age)", "bols(period)", "bols(cohort)"}


def test_summary_gives_no_test_for_an_unidentified_term(apc):
    fit, _ = apc
    text = str(fit.summary())
    for term in ("bbs(age)", "bols(period)", "bols(cohort)"):
        line = next(row for row in text.splitlines() if row.startswith(term))
        assert "not identified" in line and "2e-16" not in line
    assert "cannot separate the linear parts" in text


@pytest.mark.parametrize("variable, low, high", [
    ("period", 2000, 2001), ("cohort", 1965, 1966), ("age", 30, 31)])
def test_a_move_against_the_dependency_is_refused(apc, variable, low, high):
    fit, data = apc
    with pytest.raises(ValueError, match="exactly linearly dependent"):
        fit.contrast(variable, low, high, data=data)


def test_a_move_along_the_dependency_is_identified(apc):
    fit, data = apc
    drift = fit.contrast(("period", "cohort"), (2000, 1965), (2001, 1966), data=data)
    assert drift.estimate == pytest.approx(-0.15, abs=0.02)


def test_an_unknown_variable_is_refused(apc):
    fit, data = apc
    with pytest.raises(ValueError, match="no term of this refit reads 'income'"):
        fit.contrast("income", 0, 1, data=data)


def test_an_identified_model_is_unchanged():
    rng = np.random.default_rng(1)
    data = pl.DataFrame({"x": rng.normal(size=500), "z": rng.normal(size=500)})
    data = data.with_columns((data["x"] + data["z"] + rng.normal(size=500)).alias("y"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = mb.gam("y ~ bols(x) + bols(z)", data)
    assert fit.unidentified_terms == ()
    assert fit.contrast("x", 0, 1, data=data).estimate == pytest.approx(1.0, abs=0.15)
    assert "not identified" not in str(fit.summary())


def test_tests_carry_no_statistic_for_unidentified_terms(apc):
    fit, _ = apc
    for term, entry in fit.tests.items():
        assert entry["identified"] is False
        assert np.isnan(entry["statistic"]) and np.isnan(entry["p_value"]), term


def test_coef_marks_unidentified_coefficients(apc):
    fit, _ = apc
    table = fit.coef()
    rows = table.filter(table["term"].is_in(list(fit.unidentified_terms)))
    assert rows.height > 0 and not rows["identified"].any()
    assert rows["estimate"].is_nan().all() and rows["se"].is_nan().all()
    # In original units the intercept is the prediction at period = cohort = 0,
    # which the split decides; at the centred average of every term it is not.
    intercept = table.filter(table["term"] == "(Intercept)")
    assert not intercept["identified"].any() and intercept["estimate"].is_nan().all()
    basis = fit.coef(units="basis").filter(pl.col("term") == "(Intercept)")
    assert basis["identified"].all() and not basis["estimate"].is_nan().any()


def test_effects_are_nan_with_a_warning_and_predictions_stay(apc):
    fit, data = apc
    with pytest.warns(UserWarning, match="cannot separate"):
        effects = fit.effects(data.head(20))
    for term in fit.unidentified_terms:
        assert np.all(np.isnan(effects[term][0]))
    predicted = np.asarray(fit.predict(data.head(20), type="link"), dtype=float)
    assert np.all(np.isfinite(predicted))


def test_contrast_refuses_when_the_dependency_cannot_be_rebuilt():
    rng = np.random.default_rng(2)
    n = 2000
    age = rng.integers(20, 70, n)
    period = rng.integers(2000, 2020, n)
    data = pl.DataFrame({"age": age, "period": period, "cohort": period - age,
                         "y": rng.normal(size=n)})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = mb.gam("y ~ bbs(age) + bols(period) + bols(cohort)", data)
    # Without its training frame the refit cannot rebuild the dependency.
    object.__setattr__(fit, "_training_data", None)
    with pytest.raises(ValueError, match="could not be rebuilt"):
        fit.contrast("period", 2000, 2001, data=data)


@pytest.fixture(scope="module")
def apc_lss():
    rng = np.random.default_rng(0)
    n = 3000
    age = rng.integers(20, 70, n).astype(float)
    period = rng.integers(1990, 2020, n).astype(float)
    data = pl.DataFrame({"age": age, "period": period, "cohort": period - age,
                         "y": 0.02 * age + 0.01 * period + rng.normal(size=n)})
    with pytest.warns(RuntimeWarning, match="exactly linearly dependent"):
        fit = mb.gamlss({"mu": "y ~ bbs(age) + bols(period) + bols(cohort)",
                         "sigma": "y ~ bols(age)"}, data, family=mb.GaussianLSS())
    return fit, data


def test_gamlss_names_and_masks_the_unidentified_terms(apc_lss):
    fit, data = apc_lss
    assert set(fit.unidentified_terms) == {"mu"}
    assert set(fit.unidentified_terms["mu"]) == {"bbs(age)", "bols(period)", "bols(cohort)"}
    assert "cannot separate" in str(fit.summary())
    mu = fit.coef(parameter="mu")
    assert not mu.filter(mu["term"] == "bols(period)")["identified"].any()
    assert fit.coef(parameter="sigma")["identified"].all()
    with pytest.warns(UserWarning, match="cannot separate"):
        effects = fit.effects(data.head(10), parameter="mu")
    assert np.all(np.isnan(effects["bols(period)"][0]))
    with pytest.raises(ValueError, match="exactly linearly dependent"):
        fit.contrast("period", 2000, 2001, data=data)
    drift = fit.contrast(("period", "cohort"), (2000, 1970), (2001, 1971), data=data)
    assert drift["mu"].estimate == pytest.approx(0.01, abs=0.005)


def test_edge_slope_check_uses_the_fit_on_an_unidentified_model():
    # The edge-slope check of predict sums the terms with the fit's split, as
    # predict does: the masked effects() would give NaN, no edge warning and a
    # masking warning from inside predict.
    rng = np.random.default_rng(4)
    n = 4000
    age = rng.integers(20, 70, n)
    period = rng.integers(2000, 2020, n)
    cohort = period - age
    y = (5 * np.maximum(0, age - 64) - 0.15 * (cohort - 1965)
         + rng.normal(0, 1, n))
    data = pl.DataFrame({"age": age, "period": period, "cohort": cohort, "outcome": y})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = mb.gam("outcome ~ bbs(age) + bols(period) + bols(cohort)", data)
    assert "bbs(age)" in fit.unidentified_terms
    edge = data.filter(pl.col("age") == 69).head(5).with_columns(
        (pl.col("age") + 2).alias("age"), (pl.col("cohort") - 2).alias("cohort"))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        predicted = fit.predict(edge, type="link")
    messages = [str(w.message) for w in caught]
    assert np.all(np.isfinite(predicted))
    assert not any("cannot separate" in m for m in messages)
    assert any("edge value" in m for m in messages)
