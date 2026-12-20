"""Issue #126: conformal_interval refuses decay= and time= for a method that
would ignore them, and method='adaptive' still reads them."""

import warnings

import numpy as np
import polars as pl
import pytest

import mboostrs as mb


def _frame(t, y):
    return pl.DataFrame({"sales": y, "t_yr": t / 365.25,
                         "sin1": np.sin(2 * np.pi * t / 365.25),
                         "cos1": np.cos(2 * np.pi * t / 365.25)})


@pytest.fixture(scope="module")
def variance_break():
    rng = np.random.default_rng(0)
    t = np.arange(500, dtype=float)
    sd = np.where(t < 300, 4.0, 12.0)
    y = 100 + 0.02 * t + 8 * np.sin(2 * np.pi * t / 365.25) + rng.normal(scale=sd)
    future = np.arange(500, 528, dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = mb.gamboost("sales ~ bols(t_yr) + bols(sin1) + bols(cos1)", _frame(t, y),
                            family=mb.Gaussian())
    return model, _frame(future, np.zeros(future.size))


def _width(model, future, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ci = mb.conformal_interval(model, future, level=0.9, seed=1, **kw)
    return float(np.mean(np.asarray(ci.upper) - np.asarray(ci.lower)))


@pytest.mark.parametrize("method", ["split", "cv+", "cqr"])
@pytest.mark.parametrize("kw", [{"decay": 0.95}, {"decay": 0.99}, {"time": np.arange(500)}])
def test_non_adaptive_methods_refuse_decay_and_time(variance_break, method, kw):
    model, future = variance_break
    with pytest.raises(ValueError, match="read only by method='adaptive'"):
        mb.conformal_interval(model, future, method=method, **kw)


def test_both_arguments_are_named(variance_break):
    model, future = variance_break
    with pytest.raises(ValueError, match="decay and time are read only"):
        mb.conformal_interval(model, future, decay=0.9, time=np.arange(500))


def test_adaptive_reads_decay_and_widens_after_a_variance_break(variance_break):
    model, future = variance_break
    split = _width(model, future)
    adaptive = _width(model, future, method="adaptive")
    assert adaptive > 1.3 * split
    assert _width(model, future, method="adaptive", decay=0.95) != pytest.approx(adaptive)


def test_an_explicit_decay_of_099_is_used_as_given(variance_break):
    model, future = variance_break
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        unset = mb.conformal_interval(model, future, level=0.9, seed=1, method="adaptive")
        given = mb.conformal_interval(model, future, level=0.9, seed=1, method="adaptive",
                                      decay=0.99)
    # The default chooses gamma from the scores (0.989 on these data); a
    # given 0.99 is used as 0.99. Before, a given 0.99 also triggered the choice.
    assert "(decay=0.99)" in given.calibration_source
    assert "(decay=0.99)" not in unset.calibration_source


def test_the_gamma_rule_takes_a_given_decay_literally():
    from mboostrs.conformal import _adaptive_gamma
    scores = np.abs(np.random.default_rng(0).normal(size=200)) * np.r_[np.ones(100), 3 * np.ones(100)]
    assert _adaptive_gamma(scores, 0.99) == 0.99
    assert _adaptive_gamma(scores, 0.5) == 0.5
    assert _adaptive_gamma(scores, None) != 0.99
