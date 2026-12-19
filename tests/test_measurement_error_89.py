"""Measurement error in a continuous exposure (#89)."""

import json
import warnings

import numpy as np
import pytest

import mboostrs as mb


def _sensors(seed=7, n=6000, gold_share=0.15):
    """The issue's data: true slope 2.25, two sensors with reliability ~0.5."""
    rng = np.random.default_rng(seed)
    z = rng.normal(0, 1, n)
    x = 0.6 * z + rng.normal(0, 0.8, n)
    y = 2.25 * x + 0.8 * z + rng.normal(0, 1.5, n)
    return {"y": y, "z": z,
            "sensor_a": x + rng.normal(0, 1.06, n),
            "sensor_b": x + rng.normal(0, 1.06, n),
            "x_gold": np.where(rng.random(n) < gold_share, x, np.nan)}


def test_replicates_correct_the_attenuated_slope():
    res = mb.causal.regression_calibration(_sensors(), "y", ("sensor_a", "sensor_b"),
                                           covariates=("z",))
    assert res.design == "replicates"
    assert res.interval[0] < 2.25 < res.interval[1]
    assert abs(res.naive_estimate - 1.21) < 0.1
    assert 0.4 < res.reliability < 0.65
    assert "replicate" in res.describe()


def test_a_validation_subset_corrects_the_slope():
    res = mb.causal.regression_calibration(_sensors(), "y", "sensor_a", gold="x_gold",
                                           covariates=("z",))
    assert res.design == "validation"
    assert res.n_validation == pytest.approx(900, rel=0.1)
    assert res.interval[0] < 2.25 < res.interval[1]
    # The naive slope on one sensor is the issue's 0.84.
    assert abs(res.naive_estimate - 0.84) < 0.06


def test_one_measurement_alone_is_refused():
    with pytest.raises(ValueError, match="replicate"):
        mb.causal.regression_calibration(_sensors(), "y", "sensor_a")
    with pytest.raises(ValueError, match="only"):
        mb.causal.regression_calibration(_sensors(gold_share=0.001, n=1000), "y",
                                         "sensor_a", gold="x_gold")


def test_result_exports():
    res = mb.causal.regression_calibration(_sensors(n=1500), "y", ("sensor_a", "sensor_b"),
                                           n_boot=60)
    json.dumps(res.to_dict())


def _spec(treatment="sensor_a"):
    return mb.causal.CausalSpec(
        treatment=treatment, outcome="y", covariates=("z",),
        time_zero="measurement", follow_up="same visit",
        adjustment_rationale="z affects the exposure and the outcome")


def test_iv_effect_takes_a_continuous_treatment_with_a_replicate_instrument():
    data = {k: v for k, v in _sensors().items() if k != "x_gold"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        iv = mb.causal.iv_effect(data, _spec(), "sensor_b", continuous_treatment=True,
                                 tune=False, mstop=100)
    assert iv.interval[0] < 2.25 < iv.interval[1]
    assert iv.nuisance["continuous_treatment"] is True
    assert "one-unit increase" in iv.describe()
    assert not iv.weak_instrument


def test_iv_effect_names_the_option_for_a_numeric_treatment():
    data = {k: v for k, v in _sensors(n=500).items() if k != "x_gold"}
    with pytest.raises(ValueError, match="continuous_treatment=True"):
        mb.causal.iv_effect(data, _spec(), "sensor_b")
    binary = dict(data, d=(data["sensor_a"] > 0).astype(float))
    with pytest.raises(ValueError, match="fewer than three"):
        mb.causal.iv_effect(binary, _spec("d"), "sensor_b", continuous_treatment=True)
