"""EffectModel.transport: a fitted effect averaged over a target population (#94)."""

import json
import warnings

import numpy as np
import polars as pl
import pytest

import mboostrs as mb


def _spec():
    return mb.causal.CausalSpec(
        treatment="treated", outcome="outcome", covariates=("x",),
        time_zero="randomization", follow_up="outcome measured after treatment",
        adjustment_rationale="x is the only baseline covariate; randomized")


def _issue_data(seed=3):
    """The issue's source trial (tau(x) = 2 + 4x) and its shifted target."""
    rng = np.random.default_rng(seed)
    n = 3000
    x = rng.normal(0, 1, n)
    t = rng.integers(0, 2, n)
    y = 10 + 3 * x + (2 + 4 * x) * t + rng.normal(0, 2, n)
    src = pl.DataFrame({"x": x.round(3), "treated": t, "outcome": y.round(3)})
    xt = np.concatenate([rng.normal(1.0, 1, 1840), rng.uniform(3.0, 4.0, 160)])
    return src, pl.DataFrame({"x": xt.round(3)}), float(np.mean(2 + 4 * xt))


@pytest.fixture(scope="module")
def fitted():
    src, tgt, truth = _issue_data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = mb.causal.effect_model(src, _spec(), terms="smooth", interval_method="refit")
    return fit, tgt, truth


def test_transport_states_the_target_average_and_its_extrapolated_share(fitted):
    fit, tgt, truth = fitted
    res = fit.transport(tgt)
    assert res.extrapolation == "clip"
    assert 0.10 < res.share_outside_range < 0.25
    cont, clip = res.scenarios["continued"], res.scenarios["clipped"]
    # The linear continuation recovers the true target average; holding the
    # effect flat past the source's range gives less, and both are reported.
    assert abs(cont["estimate"] - truth) < 0.4
    assert clip["estimate"] < cont["estimate"] - 0.2
    assert res.estimate == pytest.approx(clip["estimate"])
    assert cont["outside_contribution"] > clip["outside_contribution"] > 1.0
    assert res.interval[0] < res.estimate < res.interval[1]
    assert res.inside["n"] == round(res.n_target * (1 - res.share_outside_range))
    assert res.outside_by_modifier["x"] == pytest.approx(res.share_outside_range)
    text = res.describe()
    assert "outside the source's range" in text and "transportability" in text
    assert "concerns treatment assignment" in text


def test_transport_with_the_continued_slope(fitted):
    fit, tgt, truth = fitted
    res = fit.transport(tgt, extrapolation="allow")
    assert res.estimate == pytest.approx(res.scenarios["continued"]["estimate"])
    assert res.interval[0] < truth < res.interval[1]


def test_transport_rows_carry_the_flags(fitted):
    fit, tgt, _ = fitted
    frame = fit.transport(tgt).to_frame(output="polars")
    assert frame.height == tgt.height
    outside = frame.filter(pl.col("outside_range"))
    assert outside.height > 0
    assert (outside["estimate_continued"] != outside["estimate_clipped"]).any()
    inside = frame.filter(~pl.col("outside_range"))
    assert (inside["estimate_continued"] - inside["estimate_clipped"]).abs().max() < 1e-9


def test_transport_weights_and_errors(fitted):
    fit, tgt, _ = fitted
    flat = fit.transport(tgt, weights=np.full(tgt.height, 3.0))
    assert flat.estimate == pytest.approx(fit.transport(tgt).estimate)
    tilted = fit.transport(tgt, weights=(tgt["x"] > 3).cast(float).to_numpy() + 1e-9)
    assert tilted.share_outside_range > 0.9
    with pytest.raises(ValueError, match="modifiers"):
        fit.transport(pl.DataFrame({"z": [1.0]}))
    with pytest.raises(ValueError, match="extrapolation"):
        fit.transport(tgt, extrapolation="warn")
    with pytest.raises(ValueError, match="weights"):
        fit.transport(tgt, weights=np.ones(3))


def test_transport_result_exports(fitted):
    fit, tgt, _ = fitted
    res = fit.transport(tgt)
    record = res.to_dict()
    json.dumps(record)
    assert "rows" not in record
    assert len(res.to_dict(include_arrays=True)["rows"]) == tgt.height


def test_transport_of_a_tree_effect_has_no_range_and_no_interval():
    src, tgt, _ = _issue_data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = mb.causal.effect_model(src, _spec(), terms="stumps")
    res = fit.transport(tgt)
    assert res.interval is None and res.standard_error is None
    assert res.share_outside_range == 0.0
    assert any("tree" in note for note in res.notes)
