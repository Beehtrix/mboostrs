"""sample_selection (issue #97): Heckman's model for an outcome observed only
for selected rows, by maximum likelihood."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import mboostrs as mb
from mboostrs.sample_selection import _loglik_and_grad, _numeric_matrix


def _wages(n=8000, seed=20261219, rho_scale=0.7):
    rng = np.random.default_rng(seed)
    educ = np.clip(rng.normal(13, 2.5, n), 8, 20)
    exper = np.clip(rng.normal(15, 8, n), 0, 40)
    childcare = rng.gamma(2.0, 1.0, n)
    u = rng.normal(0, 1, n)
    e = 8 * (rho_scale * u + np.sqrt(1 - rho_scale ** 2) * rng.normal(0, 1, n))
    wage = 10 + 2.0 * educ + 0.3 * exper + e
    employed = (-0.2 + 0.22 * (educ - 13) + 0.02 * (exper - 15)
                - 0.55 * (childcare - 2) + u > 0)
    return {"wage": np.where(employed, wage, np.nan), "employed": employed.astype(int),
            "educ": educ, "exper": exper, "childcare": childcare}


def test_issue_reproduction_recovers_the_population_figures():
    fit = mb.sample_selection(_wages(), "wage", "employed", ["educ", "exper"],
                              ["educ", "exper", "childcare"])
    educ = fit.coefficient("educ")
    assert educ["naive"] == pytest.approx(1.42, abs=0.01)
    assert educ["lower"] < 2.0 < educ["upper"]
    assert fit.population_mean["lower"] < 40.49 < fit.population_mean["upper"]
    assert fit.selected_mean == pytest.approx(46.05, abs=0.01)
    assert fit.rho["lower"] < 0.7 < fit.rho["upper"]
    assert fit.independence_test["p_value"] < 1e-10
    assert fit.exclusion == ("childcare",)
    assert fit.coefficient("childcare", "selection")["estimate"] < 0
    text = fit.describe()
    assert "'childcare' affects selection" in text and "1.42" in text


def test_no_selection_on_the_error_gives_rho_near_zero():
    fit = mb.sample_selection(_wages(rho_scale=0.0, seed=3), "wage", "employed",
                              ["educ", "exper"], ["educ", "exper", "childcare"])
    assert fit.rho["lower"] < 0 < fit.rho["upper"]
    assert fit.independence_test["p_value"] > 0.01
    educ = fit.coefficient("educ")
    assert educ["estimate"] == pytest.approx(educ["naive"], abs=3 * educ["standard_error"])


def test_the_gradient_is_the_derivative_of_the_likelihood():
    data = _wages(n=1500, seed=1)
    X = _numeric_matrix(data, ("educ", "exper"))
    Z = _numeric_matrix(data, ("educ", "exper", "childcare"))
    s = data["employed"].astype(float)
    y = np.nan_to_num(data["wage"])
    theta = np.array([10, 2, 0.3, 0, 0.2, 0.02, -0.5, np.log(8), 0.5])
    _, grad = _loglik_and_grad(theta, X, Z, y, s, 3)
    h = 1e-6
    numeric = [(_loglik_and_grad(theta + h * e, X, Z, y, s, 3)[0]
                - _loglik_and_grad(theta - h * e, X, Z, y, s, 3)[0]) / (2 * h)
               for e in np.eye(theta.size)]
    np.testing.assert_allclose(grad, numeric, rtol=1e-5, atol=1e-4)


def test_without_an_exclusion_it_warns_and_says_so():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = mb.sample_selection(_wages(n=3000), "wage", "employed", ["educ", "exper"],
                                  ["educ", "exper"])
    assert any("identified only by the normal shape" in str(w.message) for w in caught)
    assert fit.exclusion == ()
    assert any("fragile" in note for note in fit.notes)


def test_inputs_are_checked():
    data = _wages(n=500)
    with pytest.raises(ValueError, match="0/1"):
        mb.sample_selection({**data, "employed": data["employed"] * 2}, "wage", "employed",
                            ["educ"], ["educ", "childcare"])
    bad = dict(data)
    bad["wage"] = np.where(data["employed"] == 1, np.nan, 1.0)
    with pytest.raises(ValueError, match="missing on selected rows"):
        mb.sample_selection(bad, "wage", "employed", ["educ"], ["educ", "childcare"])
    with pytest.raises(KeyError):
        mb.sample_selection(data, "wage", "employed", ["educ"],
                            ["educ", "childcare"]).coefficient("nope")
