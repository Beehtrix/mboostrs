"""Issue #128: a gam on two independent random walks says that its p-values
assume independent rows, and the residual checks accept what gam returns."""

import warnings

import numpy as np
import polars as pl
import pytest

import mboostrs as mb


def _walks(seed=3, n=300):
    rng = np.random.default_rng(seed)
    x = np.cumsum(rng.normal(0.08, 1.0, n))
    y = np.cumsum(rng.normal(0.05, 1.0, n))
    return pl.DataFrame({"month": np.arange(n), "x": x, "y": y})


def _fit(formula, data):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = mb.gam(formula, data=data)
    return fit, [str(w.message) for w in caught if "deprecated" not in str(w.message)]


def test_random_walk_regression_warns_and_summary_notes_it():
    fit, messages = _fit("y ~ bols(x)", _walks())
    serial = [m for m in messages if "lag-1 autocorrelation" in m]
    assert len(serial) == 1
    assert "0.97" in serial[0] and "period-to-period changes" in serial[0]
    assert "lag-1 autocorrelation 0.97" in str(fit.summary())


def test_independent_rows_get_no_note():
    rng = np.random.default_rng(5)
    x = rng.normal(size=300)
    data = pl.DataFrame({"x": x, "y": 1 + 0.5 * x + rng.normal(size=300)})
    fit, messages = _fit("y ~ bols(x)", data)
    assert not [m for m in messages if "lag-1 autocorrelation" in m]
    assert "autocorrelation" not in str(fit.summary())


def test_residuals_match_least_squares():
    data = _walks()
    fit, _ = _fit("y ~ bols(x)", data)
    x, y = data["x"].to_numpy(), data["y"].to_numpy()
    X = np.column_stack([np.ones_like(x), x])
    expected = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    np.testing.assert_allclose(fit.residuals(), expected, atol=1e-6)
    with pytest.raises(ValueError, match="response"):
        fit.residuals(type="pearson")


def test_residual_checks_accept_a_gam_fit():
    data = _walks()
    fit, _ = _fit("y ~ bols(x)", data)
    finding = mb.time_residual_check(fit, data["month"].to_numpy())
    assert finding.flagged
    assert "random walk" in finding.revision
    acf = mb.acf_residuals(fit, output="polars")
    lag_one = acf.filter((acf["power"] == 1) & (acf["lag"] == 1))["acf"][0]
    assert lag_one == pytest.approx(0.97, abs=0.02)
