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


def test_summary_gives_no_test_for_an_unidentified_linear_term(apc):
    fit, _ = apc
    text = str(fit.summary())
    for term in ("bols(period)", "bols(cohort)"):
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
