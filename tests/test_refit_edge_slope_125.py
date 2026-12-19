"""Issue #125: GamRefit.predict warns when a spline's edge slope moves a
prediction materially at rows just past the training range."""

import warnings

import numpy as np
import polars as pl

import mboostrs as mb
from mboostrs._extrapolation import ExtrapolationWarning


def _frame(t, y):
    return pl.DataFrame({"sales": y, "t_yr": t / 365.25,
                         "sin1": np.sin(2 * np.pi * t / 365.25),
                         "cos1": np.cos(2 * np.pi * t / 365.25)})


def _series(ramp):
    rng = np.random.default_rng(0)
    t = np.arange(730, dtype=float)
    y = 100 + 0.02 * t + 8 * np.sin(2 * np.pi * t / 365.25) + rng.normal(scale=6, size=730)
    if ramp:
        y[-30:] += np.linspace(0, 25, 30)
    future = np.arange(730, 758, dtype=float)
    return _frame(t, y), _frame(future, np.zeros(future.size))


def _predict(term, ramp, **kw):
    train, future = _series(ramp)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = mb.gam(f"sales ~ {term} + bols(sin1) + bols(cos1)", train)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pred = np.asarray(fit.predict(future, **kw), dtype=float)
    return pred, [w for w in caught if issubclass(w.category, ExtrapolationWarning)]


def test_spline_edge_slope_warns_at_short_horizon():
    pred, caught = _predict("bbs(t_yr)", ramp=True)
    assert len(caught) == 1
    message = str(caught[0].message)
    assert "t_yr in bbs(t_yr)" in message and "edge value" in message
    assert "extrapolation='clip'" in message
    assert caught[0].message.rows and caught[0].message.rows[0].variable == "t_yr"
    assert pred.mean() > 145


def test_linear_trend_does_not_warn():
    _, caught = _predict("bols(t_yr)", ramp=True)
    assert caught == []


def test_flat_spline_end_does_not_warn():
    _, caught = _predict("bbs(t_yr)", ramp=False)
    assert caught == []


def test_allow_and_clip_policies_are_silent_about_the_slope():
    _, allowed = _predict("bbs(t_yr)", ramp=True, extrapolation="allow")
    assert allowed == []
    clipped, caught = _predict("bbs(t_yr)", ramp=True, extrapolation="clip")
    assert all("edge value" not in str(w.message) for w in caught)
    raw, _ = _predict("bbs(t_yr)", ramp=True)
    assert clipped.mean() < raw.mean() - 5
