"""Auditing an external probability score, and calibration_frame on raw scores (#90)."""

import json

import numpy as np
import polars as pl
import pytest

import mboostrs as mb


def _vendor(seed=7, n=24000):
    """The issue's data: a vendor score inflated about threefold in channel B."""
    rng = np.random.default_rng(seed)
    b = rng.random(n) < 0.35
    lat = rng.normal(0, 1, n) + np.where(b, 0.25, 0)
    p = 1 / (1 + np.exp(-(-4.6 + 1.5 * lat)))
    fraud = (rng.random(n) < p).astype(int)
    score = 1 / (1 + np.exp(-(-4.6 + 1.5 * lat + rng.normal(0, .55, n)
                                + np.where(b, 1.1, 0))))
    return pl.DataFrame({"channel": np.where(b, "B", "A"), "vendor_score": score,
                         "fraud": fraud})


@pytest.fixture(scope="module")
def audit():
    return mb.score_audit(_vendor(), "fraud", "vendor_score", by="channel",
                          fp_cost=10, fn_cost=400)


def test_the_inflated_channel_is_reported(audit):
    groups = {g["group"]: g for g in audit.groups}
    assert groups["B"]["score_to_prevalence"] > 2
    assert groups["A"]["score_to_prevalence"] < 1.3
    assert groups["B"]["brier_recalibrated"] < groups["B"]["brier"]
    assert "over-predicts" in audit.describe()


def test_the_cost_optimal_threshold_is_higher_in_the_inflated_channel(audit):
    assert audit.cutoff == pytest.approx(10 / 410)
    groups = {g["group"]: g for g in audit.groups}
    assert groups["B"]["raw_threshold"] > groups["A"]["raw_threshold"]


def test_recalibrated_policy_halves_the_cost_of_doing_nothing(audit):
    costs = [row["cost_per_1000"] for row in audit.costs]
    none, _, half, raw_best, recalibrated = costs
    assert [row["policy"] for row in audit.costs][-1].startswith("recalibrated")
    assert recalibrated < 0.6 * none
    assert recalibrated < 0.6 * half
    assert recalibrated < 1.1 * raw_best
    assert audit.best_policy()["policy"].startswith(("recalibrated", "raw score, cost"))


def test_audit_without_groups_or_costs():
    res = mb.score_audit(_vendor(n=4000), "fraud", "vendor_score")
    assert len(res.groups) == 1 and res.groups[0]["group"] == "all"
    assert res.costs == () and res.cutoff is None and res.best_policy() is None
    assert res.recalibrated.shape == (4000,)
    assert 0 <= res.recalibrated.min() and res.recalibrated.max() <= 1


def test_a_calibrated_score_has_intercept_near_0_and_slope_near_1():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.01, 0.6, 20000)
    df = {"y": (rng.random(20000) < p).astype(float), "p": p}
    g = mb.score_audit(df, "y", "p").groups[0]
    assert abs(g["calibration_intercept"]) < 0.15
    assert abs(g["calibration_slope"] - 1) < 0.1
    assert abs(g["score_to_prevalence"] - 1) < 0.05


def test_input_checks():
    df = _vendor(n=500)
    with pytest.raises(ValueError, match="both fp_cost and fn_cost"):
        mb.score_audit(df, "fraud", "vendor_score", fp_cost=1)
    with pytest.raises(ValueError, match="probability"):
        mb.score_audit(df.with_columns(pl.col("vendor_score") * 3), "fraud", "vendor_score")
    with pytest.raises(ValueError, match="0/1"):
        mb.score_audit(df, "vendor_score", "vendor_score")


def test_audit_exports(audit):
    json.dumps(audit.to_dict())
    assert "recalibrated" not in audit.to_dict()
    assert audit.to_frame("calibration").height == 20
    assert audit.to_frame("costs").height == 5
    with pytest.raises(ValueError, match="what must be"):
        audit.to_frame("bins")


def test_calibration_frame_takes_raw_scores():
    rng = np.random.default_rng(0)
    p = rng.random(1000)
    y = (rng.random(1000) < p).astype(float)
    frame = mb.calibration_frame(observed=y, predicted=p, bins=4, output="polars")
    assert frame.height == 4
    assert (frame["observed_mean"] - frame["fitted_mean"]).abs().max() < 0.08
    with pytest.raises(ValueError, match="observed= and predicted="):
        mb.calibration_frame(observed=y)
