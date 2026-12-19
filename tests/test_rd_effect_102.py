"""rd_effect (issue #102): sharp and fuzzy regression discontinuity, local to
the cutoff, with a robust interval and design checks."""

from __future__ import annotations

import numpy as np
import pytest

import mboostrs as mb


def _scholarship(seed=7, n=6000, sharp=False, sorting=False):
    rng = np.random.default_rng(seed)
    exam = np.clip(rng.normal(60, 15, n), 5, 100)
    if sorting:
        # Some just below the cutoff push themselves over it.
        near = (exam > 55) & (exam < 60) & (rng.random(n) < 0.6)
        exam[near] = rng.uniform(60, 62, near.sum())
    eligible = (exam >= 60).astype(int)
    enrolled = eligible if sharp else rng.binomial(1, np.where(eligible == 1, 0.75, 0.15))
    outcome = 40 + 0.30 * (exam - 60) + 6.0 * enrolled + rng.normal(0, 5, n)
    return {"exam_score": exam, "enrolled": enrolled, "outcome": outcome,
            "age": rng.normal(16, 1, n)}


def test_fuzzy_design_reports_both_jumps_and_a_local_effect():
    rd = mb.causal.rd_effect(_scholarship(), "outcome", "exam_score", 60,
                             treatment="enrolled", covariates=["age"])
    assert rd.design == "fuzzy"
    assert abs(rd.estimate - 6.0) < 2 * rd.standard_error
    assert rd.robust["lower"] < 6.0 < rd.robust["upper"]
    assert rd.first_stage["estimate"] == pytest.approx(0.6, abs=0.1)
    assert rd.first_stage["f_statistic"] > 100
    assert rd.reduced_form["estimate"] / rd.first_stage["estimate"] == pytest.approx(
        rd.estimate)
    assert rd.density["p_value"] > 0.05
    assert [r["name"] for r in rd.balance] == ["age"]
    sens = rd.to_frame("sensitivity", output="polars")
    assert sens.height == 3
    assert sens["bandwidth"][0] == pytest.approx(rd.bandwidth / 2)
    text = rd.describe()
    assert "compliers" in text and "cutoff only" in text


def test_sharp_design_and_a_given_bandwidth():
    rd = mb.causal.rd_effect(_scholarship(sharp=True), "outcome", "exam_score", 60,
                             bandwidth=8.0)
    assert rd.design == "sharp" and rd.first_stage is None
    assert rd.bandwidth == 8.0
    assert rd.lower < 6.0 < rd.upper


def test_sorting_across_the_cutoff_shows_in_the_density_test():
    rd = mb.causal.rd_effect(_scholarship(sorting=True), "outcome", "exam_score", 60,
                             treatment="enrolled")
    assert rd.density["estimate"] > 0
    assert rd.density["p_value"] < 0.01
    assert "sorted" in rd.describe()


def test_weak_first_stage_is_flagged():
    data = _scholarship(n=1500)
    rng = np.random.default_rng(1)
    data["enrolled"] = rng.binomial(1, np.where(data["exam_score"] >= 60, 0.33, 0.30))
    rd = mb.causal.rd_effect(data, "outcome", "exam_score", 60, treatment="enrolled")
    assert any("weak" in note for note in rd.notes)


def test_inputs_are_checked():
    data = _scholarship(n=500)
    with pytest.raises(ValueError, match="ten rows on each side"):
        mb.causal.rd_effect(data, "outcome", "exam_score", 200)
    with pytest.raises(ValueError, match="what must be"):
        mb.causal.rd_effect(data, "outcome", "exam_score", 60).to_frame("nope")
