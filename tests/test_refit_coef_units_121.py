"""Issue #121: GamRefit.coef() reports a numeric bols(x) term as a slope in x's units.

Before the fix the bols(x) row was a constrained-basis weight: for y = 3 + 2x it
read 2 when x was centred at 0 and 20 when x was centred at 10.
"""

import warnings

import numpy as np
import polars as pl
import pytest

import mboostrs as mb


def _fit(formula, data):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return mb.gam(formula, data=data)


def _line(mu, seed=1, n=2000):
    rng = np.random.default_rng(seed)
    x = rng.normal(mu, 1, n)
    y = 3 + 2 * x + rng.normal(0, 0.5, n)
    return pl.DataFrame({"x": x, "y": y})


@pytest.mark.parametrize("mu", [0.0, 10.0, -40.0])
def test_bols_slope_and_intercept_match_least_squares(mu):
    data = _line(mu)
    table = _fit("y ~ bols(x)", data).coef()
    x, y = data["x"].to_numpy(), data["y"].to_numpy()
    X = np.column_stack([np.ones_like(x), x])
    ols, rss = np.linalg.lstsq(X, y, rcond=None)[:2]
    ols_se = np.sqrt(np.diag(rss[0] / (x.size - 2) * np.linalg.inv(X.T @ X)))
    assert table["coefficient"].to_list() == ["(Intercept)", "x (per unit)"]
    assert table["units"].to_list() == ["original", "original"]
    np.testing.assert_allclose(table["estimate"].to_numpy(), ols, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(table["se"].to_numpy(), ols_se, rtol=1e-3)


def test_slope_does_not_depend_on_where_x_lies():
    near = _fit("y ~ bols(x)", _line(0.0)).coef()["estimate"][1]
    far = _fit("y ~ bols(x)", _line(10.0)).coef()["estimate"][1]
    assert near == pytest.approx(2.0, abs=0.05)
    assert far == pytest.approx(2.0, abs=0.05)


def test_basis_units_keep_the_vcov_scale():
    fit = _fit("y ~ bols(x)", _line(10.0))
    basis = fit.coef(units="basis")
    assert basis["units"].to_list() == ["basis", "basis"]
    np.testing.assert_allclose(basis["estimate"].to_numpy(), fit._coef)
    np.testing.assert_allclose(basis["se"].to_numpy(), np.sqrt(np.diag(fit.vcov())))
    assert basis["estimate"][1] == pytest.approx(20.0, rel=0.05)


def test_factor_and_smooth_rows_stay_in_the_basis():
    rng = np.random.default_rng(3)
    n = 600
    x, z = rng.normal(5, 1, n), rng.uniform(0, 1, n)
    g = rng.choice(["a", "b", "c"], n)
    y = 1 + 0.5 * x + np.sin(6 * z) + (g == "b") + rng.normal(0, 0.3, n)
    fit = _fit("y ~ bols(x) + bols(g) + bbs(z)",
               pl.DataFrame({"x": x, "z": z, "g": g, "y": y}))
    table = fit.coef()
    units = dict(zip(table["coefficient"].to_list(), table["units"].to_list(), strict=True))
    assert units["x (per unit)"] == "original"
    assert units["bols(g)[1]"] == "basis"
    assert all(u == "basis" for c, u in units.items() if c.startswith("bbs(z)"))
    assert fit.term_coefficients("bols(x)")["estimate"][0] == pytest.approx(0.5, abs=0.05)
    with pytest.raises(ValueError, match="units must be"):
        fit.coef(units="raw")


def _treated_row(fit):
    table = fit.coef()
    row = table.filter(pl.col("term") == "bols(treated)")
    assert row.height == 1 and row["units"][0] == "original"
    return float(row["estimate"][0])


def test_binary_treatment_with_a_random_intercept_matches_the_contrast():
    # A stepped-wedge shape: 24 clinics over 6 periods, treatment switched on
    # at a staggered period, period dummies and a clinic random intercept.
    rng = np.random.default_rng(0)
    start = np.repeat(np.arange(2, 7), 5)[:24]
    clinic = rng.normal(0, 2, 24)
    rows = []
    for c in range(24):
        for p in range(1, 7):
            treated = float(p >= start[c])
            rows.append({"clinic": str(c), "treated": treated,
                         **{f"p{k}": float(p == k) for k in range(2, 7)},
                         "y": 10 + 0.5 * p + 3 * treated + clinic[c] + rng.normal(0, 1.5)})
    data = pl.DataFrame(rows)
    periods = " + ".join(f"bols(p{k})" for k in range(2, 7))
    fit = _fit(f"y ~ bols(treated) + {periods} + brandom(clinic)", data)
    contrast = fit.contrast("treated", 0.0, 1.0, data=data).estimate
    assert _treated_row(fit) == pytest.approx(contrast, rel=1e-8)


def test_binary_treatment_in_a_logistic_fit_matches_the_link_contrast():
    rng = np.random.default_rng(2)
    n = 2000
    x = rng.normal(size=n)
    treated = rng.integers(0, 2, n).astype(float)
    p = 1 / (1 + np.exp(-(-0.3 + 0.8 * treated + 0.6 * x)))
    data = pl.DataFrame({"y": (rng.uniform(size=n) < p).astype(float),
                         "treated": treated, "x": x})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = mb.gam("y ~ bols(treated) + bbs(x)", data=data, family="binomial")
    contrast = fit.contrast("treated", 0.0, 1.0, data=data).estimate
    assert _treated_row(fit) == pytest.approx(contrast, rel=1e-8)
