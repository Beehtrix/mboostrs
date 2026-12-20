"""Issue #131: effect_modifiers does not claim a covariate that only correlates
with a real modifier.

x3 = 0.7 x1 + noise does not modify the effect. Its marginal BLP slope is large
because x1 does; in the joint regression on x1, x2 and x3 its coefficient is
near zero, and the joint test decides the claim.
"""

import warnings

import numpy as np
import polars as pl
import pytest

from mboostrs import causal


@pytest.fixture(scope="module")
def proxy_design():
    rng = np.random.default_rng(11)
    n = 4000
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    x3 = 0.7 * x1 + rng.normal(scale=0.7, size=n)
    treat = (rng.random(n) < 0.5).astype(int)
    tau = 2.0 + 3.0 * x1 + 3.0 * x2
    y = 20 + 3 * x1 - 2 * x2 + treat * tau + rng.normal(scale=4, size=n)
    data = pl.DataFrame({"x1": x1, "x2": x2, "x3": x3, "treat": treat, "y": y})
    spec = causal.CausalSpec(treatment="treat", outcome="y", covariates=("x1", "x2", "x3"),
                             time_zero="randomization", follow_up="outcome",
                             adjustment_rationale="randomized")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = causal.aipw(data, spec, smooth=False, seed=1)
    return result, data


def _records(em):
    return {r["covariate"]: r for r in em.records}


def test_correlated_proxy_is_marginal_only_and_not_claimed(proxy_design):
    result, data = proxy_design
    em = causal.effect_modifiers(result, data, level=0.95, gate=False)
    rec = _records(em)
    assert rec["x3"]["marginal_decision"]
    assert rec["x3"]["marginal_only"]
    assert not rec["x3"]["decision"]
    assert abs(rec["x3"]["joint_slope"]) < 0.5 * abs(rec["x3"]["blp_slope"])
    assert em.selected() == ("x1", "x2")
    text = em.describe()
    assert "x3:" in text and "marginal only" in text


def test_joint_false_keeps_marginal_decisions(proxy_design):
    result, data = proxy_design
    em = causal.effect_modifiers(result, data, level=0.95, gate=False, joint=False)
    assert em.selected() == ("x1", "x2", "x3")
    assert "marginal tests alone" in em.describe()


def test_joint_check_does_not_drop_true_modifiers(proxy_design):
    result, data = proxy_design
    em = causal.effect_modifiers(result, data, covariates=["x1", "x2"], gate=False)
    rec = _records(em)
    assert em.selected() == ("x1", "x2")
    assert not rec["x1"]["marginal_only"] and not rec["x2"]["marginal_only"]
    assert rec["x1"]["joint_slope"] == pytest.approx(rec["x1"]["blp_slope"], rel=0.2)


def test_joint_must_be_bool(proxy_design):
    result, data = proxy_design
    with pytest.raises(TypeError, match="joint must be"):
        causal.effect_modifiers(result, data, gate=False, joint="yes")
