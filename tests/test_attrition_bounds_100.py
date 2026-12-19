"""attrition_bounds (issue #100): Lee and Manski bounds when a randomized
trial loses outcomes at different rates by arm."""

from __future__ import annotations

import numpy as np
import pytest

import mboostrs as mb


def _trial(seed=1, n=4000, effect=3.0, control_bias=0.08):
    rng = np.random.default_rng(seed)
    treated = rng.integers(0, 2, n)
    y0 = rng.normal(50, 10, n)
    score = y0 + effect * treated
    u = rng.random(n)
    p0 = 1 / (1 + np.exp(-(0.75 + control_bias * (y0 - 50))))
    p1 = np.maximum(p0, 1 / (1 + np.exp(-(1.75 + 0.02 * (y0 - 50)))))
    responded = np.where(treated == 1, u < p1, u < p0)
    return {"score": np.where(responded, score, np.nan), "treated": treated}


def test_bounds_bracket_the_effect_that_the_responder_difference_misses():
    bounds = mb.causal.attrition_bounds(_trial(), "score", "treated")
    assert bounds.naive["estimate"] == pytest.approx(1.07, abs=0.01)
    assert bounds.naive["upper"] < 3.0
    lee, manski = bounds.lee, bounds.manski
    assert lee["ci_lower"] <= lee["lower"] < 3.0 < lee["upper"] <= lee["ci_upper"]
    assert manski["lower"] < lee["lower"] and manski["upper"] > lee["upper"]
    assert lee["trimmed_arm"] == "treated"
    rates = [r["rate"] for r in bounds.response]
    assert lee["trimmed_share"] == pytest.approx((rates[1] - rates[0]) / rates[1])
    assert bounds.shift(treated=bounds.tipping["treated"]) == pytest.approx(0.0, abs=1e-9)
    assert bounds.shift(control=bounds.tipping["control"]) == pytest.approx(0.0, abs=1e-9)
    assert "does not sign the effect" in bounds.describe()
    frame = bounds.to_frame(output="polars")
    assert frame["bound"].to_list() == ["lee", "manski"]


def test_equal_response_rates_collapse_lee_bounds_to_the_difference():
    rng = np.random.default_rng(5)
    n = 3000
    treated = rng.integers(0, 2, n)
    y = rng.normal(10, 2, n) + treated
    y[rng.random(n) < 0.2] = np.nan
    bounds = mb.causal.attrition_bounds({"y": y, "t": treated}, "y", "t", n_boot=100)
    width = bounds.lee["upper"] - bounds.lee["lower"]
    assert width < 0.1


def test_lee_bounds_widen_with_the_response_gap():
    narrow = mb.causal.attrition_bounds(_trial(control_bias=0.0, seed=2), "score",
                                        "treated", n_boot=100)
    wide = mb.causal.attrition_bounds(_trial(control_bias=0.15, seed=2), "score",
                                      "treated", n_boot=100)
    assert wide.lee["trimmed_share"] > narrow.lee["trimmed_share"]
    assert (wide.lee["upper"] - wide.lee["lower"]) > (narrow.lee["upper"] - narrow.lee["lower"])


def test_support_and_observed_column():
    data = _trial()
    observed = (~np.isnan(data["score"])).astype(int)
    filled = {"score": np.nan_to_num(data["score"], nan=-1.0), "treated": data["treated"],
              "seen": observed}
    a = mb.causal.attrition_bounds(data, "score", "treated", support=(0, 100), n_boot=100)
    b = mb.causal.attrition_bounds(filled, "score", "treated", observed="seen",
                                   support=(0, 100), n_boot=100)
    assert a.lee["lower"] == pytest.approx(b.lee["lower"])
    assert a.manski["upper"] - a.manski["lower"] > 30
    with pytest.raises(ValueError, match="outside support"):
        mb.causal.attrition_bounds(data, "score", "treated", support=(40, 60))
    with pytest.raises(ValueError, match="0/1"):
        mb.causal.attrition_bounds({**data, "treated": data["treated"] * 2}, "score", "treated")
