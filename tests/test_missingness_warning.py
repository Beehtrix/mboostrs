"""Deployment missingness the fit never saw must not pass silently (#244).

Training complete, a key predictor missing for a large fraction of the
prediction rows, a noisy proxy present: ``autofit(...).predict(...)`` used to
return finite predictions with no warning about the missing values, because
the default ``na_action="impute"`` records a training-median fill for every
predictor, complete or not, and the replay applied it silently. The fill has
no estimated missing-value effect behind it, so predicting through it now
emits one ``MissingnessWarning`` naming each such column and its missing
fraction. A column that was missing in training keeps its declared
semantics (fill plus estimated indicator) and does not warn.
"""

from __future__ import annotations

import warnings

import numpy as np
import polars as pl
import pytest

import mboostrs as mb


def _frame(n: int = 400, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    z = rng.normal(size=n)
    y = 2.0 * x + np.sin(z) + rng.normal(0, 0.3, n)
    return pl.DataFrame({"x": x, "z": z, "y": y})


def _missingness(caught) -> list:
    return [w for w in caught if issubclass(w.category, mb.MissingnessWarning)]


def test_gamboost_predict_warns_once_about_untrained_missingness():
    fit = mb.gamboost("y ~ bbs(x) + bols(z)", data=_frame(),
                      family=mb.Gaussian(), na_action="impute")
    new = pl.DataFrame({"x": [0.0, np.nan, 1.0], "z": [0.0, 0.0, np.nan]})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pred = fit.predict(new, type="response")
    assert np.all(np.isfinite(pred))
    found = _missingness(caught)
    assert len(found) == 1
    message = str(found[0].message)
    assert "'x' is missing in 1 of 3 rows (33.3%)" in message
    assert "'z' is missing in 1 of 3 rows (33.3%)" in message
    assert "complete in training" in message
    assert "training median" in message
    rows = found[0].message.rows
    assert [(row.column, row.count, row.n_rows) for row in rows] == [
        ("x", 1, 3), ("z", 1, 3)]


def test_missingness_warning_is_not_a_user_warning():
    # A blanket filterwarnings("ignore", category=UserWarning) must not
    # silence it, as with ExtrapolationWarning.
    assert issubclass(mb.MissingnessWarning, Warning)
    assert not issubclass(mb.MissingnessWarning, UserWarning)


def test_trained_missingness_does_not_warn():
    data = _frame()
    x = data["x"].to_numpy().copy()
    x[:40] = np.nan
    data = data.with_columns(pl.Series("x", x))
    fit = mb.gamboost("y ~ bbs(x) + bols(z)", data=data,
                      family=mb.Gaussian(), na_action="impute")
    new = pl.DataFrame({"x": [np.nan, 0.0], "z": [0.0, 0.0]})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pred = fit.predict(new, type="response")
    assert np.all(np.isfinite(pred))
    assert _missingness(caught) == []


def test_error_and_omit_still_refuse_missing_prediction_rows():
    for na_action in ("error", "omit"):
        fit = mb.gamboost("y ~ bbs(x) + bols(z)", data=_frame(),
                          family=mb.Gaussian(), na_action=na_action)
        with pytest.raises(ValueError, match="NaN"):
            fit.predict(pl.DataFrame({"x": [np.nan], "z": [0.0]}),
                        type="response")


def test_staged_predict_warns_once_across_stages():
    model = mb.staged(_frame(), "y", family=mb.Gaussian()).boost(
        "bbs(x) + bols(z)")
    new = pl.DataFrame({"x": [0.0, np.nan], "z": [np.nan, 0.0]})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pred = model.predict(new)
    assert np.all(np.isfinite(pred))
    found = _missingness(caught)
    assert len(found) == 1
    assert "'x' is missing in 1 of 2 rows (50.0%)" in str(found[0].message)
    assert "'z' is missing in 1 of 2 rows (50.0%)" in str(found[0].message)


def test_autofit_predict_warns_about_deployment_missingness():
    rng = np.random.default_rng(7)
    n = 300
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    proxy = x2 + rng.normal(0, 0.55, n)
    mu = 2.2 * np.sin(x1) + 2.8 * x2 - 0.9 * x2**2 + 1.1 * x1 * x2
    train = pl.DataFrame({"x1": x1, "x2": x2, "x2_proxy": proxy,
                          "y": mu + rng.normal(0, 0.6, n)})
    fit = mb.autofit(train, "y", surrogate="none", folds=3, seed=0,
                     max_mstop=300)
    m = 200
    test = pl.DataFrame({
        "x1": rng.normal(size=m),
        "x2": np.where(rng.random(m) < 0.45, np.nan, rng.normal(size=m)),
        "x2_proxy": rng.normal(size=m),
    })
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pred = np.asarray(fit.predict(test), dtype=float)
    assert np.all(np.isfinite(pred))
    found = _missingness(caught)
    assert len(found) == 1
    assert "'x2' is missing in" in str(found[0].message)
    assert "complete in training" in str(found[0].message)


def test_validate_reports_untrained_missingness_without_warning():
    fit = mb.gamboost("y ~ bbs(x) + bols(z)", data=_frame(),
                      family=mb.Gaussian(), na_action="impute")
    new = pl.DataFrame({"x": [np.nan, 0.0], "z": [0.0, 0.0]})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        records = mb.validate(fit, new, output="records")
    assert _missingness(caught) == []
    na = [r for r in records if r["kind"] == "na"]
    assert len(na) == 1
    assert na[0]["column"] == "x"
    assert na[0]["severity"] == "warning"
    assert "complete in training" in na[0]["message"]
    assert "MissingnessWarning" in na[0]["message"]
