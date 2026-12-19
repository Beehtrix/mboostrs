"""Panel reading, staggered difference-in-differences, and insights on panels (#95)."""

import json
import warnings

import numpy as np
import polars as pl
import pytest

import mboostrs as mb
from mboostrs._design import PanelDesignWarning, read_design


def _staggered(seed=20261219, pre_trend=0.0):
    """The issue's panel: 60 stores over 24 months, cohorts at 9 and 17."""
    rng = np.random.default_rng(seed)
    rows = []
    cohort = np.repeat([9, 17, 0], 20)
    unit_fe = rng.normal(50, 8, 60)
    month_fe = 0.15 * np.arange(24) + 2.0 * np.sin(2 * np.pi * np.arange(24) / 12)
    effects = []
    for i in range(60):
        for t in range(1, 25):
            a = cohort[i]
            eff = (min(1.5 * (t - 8), 9.0) if a == 9 and t >= 9
                   else (2.0 if a == 17 and t >= 17 else 0.0))
            if a and t >= a:
                effects.append(eff)
            drift = pre_trend * t if a == 9 else 0.0
            rows.append({"store": i + 1, "month": t, "adopt_month": int(a),
                         "treated": int(a > 0 and t >= a),
                         "sales": float(unit_fe[i] + month_fe[t - 1] + eff + drift
                                        + rng.normal(0, 1))})
    return pl.DataFrame(rows), float(np.mean(effects))


def test_read_design_finds_the_panel_and_the_staggered_switch():
    df, _ = _staggered()
    reading = read_design(df, "sales")
    assert reading.is_panel
    assert (reading.entity, reading.time) == ("store", "month")
    assert reading.n_entities == 60 and reading.n_periods == 24 and reading.balanced
    assert "adopt_month" in reading.entity_constant
    switch = reading.switch("treated")
    assert switch.pattern == "absorbing" and switch.staggered
    assert switch.adoption_periods == (9.0, 17.0)
    assert (switch.n_switching, switch.n_never, switch.n_always) == (40, 20, 0)


def test_read_design_leaves_a_cross_section_alone():
    rng = np.random.default_rng(1)
    df = pl.DataFrame({"x": rng.normal(size=200), "g": rng.integers(0, 5, 200),
                       "a": rng.integers(0, 2, 200), "y": rng.normal(size=200)})
    assert not read_design(df, "y").is_panel


def test_read_design_takes_a_label_column_as_the_entity():
    df, _ = _staggered()
    df = df.with_columns(pl.format("s{}", pl.col("store")).alias("store")).drop("adopt_month")
    reading = read_design(df, "sales")
    assert (reading.entity, reading.time) == ("store", "month")


def test_did_recovers_the_att_and_separates_the_cohorts():
    df, truth = _staggered()
    res = mb.causal.did(df, "sales", "store", "month", treatment="treated", seed=0)
    assert abs(truth - 5.73) < 0.01
    assert abs(res.estimate - truth) < 0.5
    assert res.interval[0] < truth < res.interval[1]
    cohorts = {row["cohort"]: row["estimate"] for row in res.by_cohort}
    assert cohorts[9.0] > 6.5 and abs(cohorts[17.0] - 2.0) < 0.8
    # The issue's two-way fixed-effects number, reported for comparison.
    assert abs(res.twfe["estimate"] - 4.07) < 0.05
    events = res.to_frame("event_study", output="records")
    late = [r["estimate"] for r in events if r["event_time"] >= 6]
    assert np.mean(late) > 8.0


def test_did_adoption_column_matches_the_treatment_column():
    df, _ = _staggered()
    a = mb.causal.did(df, "sales", "store", "month", treatment="treated", seed=3)
    b = mb.causal.did(df, "sales", "store", "month", adoption="adopt_month", seed=3)
    assert a.estimate == pytest.approx(b.estimate)
    assert a.standard_error == pytest.approx(b.standard_error)


def test_did_not_yet_treated_controls_work_without_never_treated():
    df, _ = _staggered()
    df = df.filter(pl.col("adopt_month") > 0)
    with pytest.raises(ValueError, match="not_yet"):
        mb.causal.did(df, "sales", "store", "month", treatment="treated")
    res = mb.causal.did(df, "sales", "store", "month", treatment="treated",
                        control="not_yet")
    # Only cohort 9 has a not-yet-treated comparison (cohort 17, before 17).
    assert [row["cohort"] for row in res.by_cohort] == [9.0]
    assert np.isfinite(res.estimate)


def test_did_refuses_a_treatment_that_turns_off():
    df, _ = _staggered()
    df = df.with_columns(
        pl.when((pl.col("store") == 1) & (pl.col("month") == 20)).then(0)
        .otherwise(pl.col("treated")).alias("treated"))
    with pytest.raises(ValueError, match="turns off again"):
        mb.causal.did(df, "sales", "store", "month", treatment="treated")


def test_did_refuses_repeated_entity_periods():
    df, _ = _staggered()
    with pytest.raises(ValueError, match="do not identify the rows"):
        mb.causal.did(pl.concat([df, df.head(1)]), "sales", "store", "month",
                      treatment="treated")


def test_did_needs_exactly_one_of_treatment_and_adoption():
    df, _ = _staggered()
    with pytest.raises(ValueError, match="exactly one"):
        mb.causal.did(df, "sales", "store", "month")


def test_pretrend_test_flags_diverging_trends_before_adoption():
    df, _ = _staggered(pre_trend=0.4)
    res = mb.causal.did(df, "sales", "store", "month", treatment="treated")
    assert res.pretrend["p_value"] < 0.01
    clean, _ = _staggered()
    assert mb.causal.did(clean, "sales", "store", "month",
                         treatment="treated").pretrend["p_value"] > 0.05


def test_did_result_exports():
    df, _ = _staggered()
    res = mb.causal.did(df, "sales", "store", "month", treatment="treated", n_boot=99)
    json.dumps(res.to_dict())
    assert "parallel trends" in res.describe()
    frame = res.to_frame("group_time")
    assert {"cohort", "period", "event_time", "estimate", "n_control"} <= set(frame.columns)
    with pytest.raises(ValueError, match="what must be"):
        res.to_frame("cells")


def test_insights_on_the_issue_panel_reports_the_did_effect_first():
    df, truth = _staggered()
    with pytest.warns(PanelDesignWarning, match="not a treatment effect"):
        out = mb.insights(df, "sales")
    first = out[0]
    assert first.basis == "design"
    assert abs(first.effect_size - truth) < 0.5
    assert "mb.causal.did(" in first.next_action
    terms = [f.evidence.get("term", "") for f in out]
    assert not any("store" in t for t in terms)
    treated = [f for f in out if f.evidence.get("term") == "bols(treated)"]
    for f in treated:
        assert "not the effect of treated" in f.next_action


def test_insights_without_a_panel_raises_no_design_warning():
    rng = np.random.default_rng(2)
    x = rng.normal(size=300)
    df = pl.DataFrame({"x": x, "z": rng.normal(size=300),
                       "y": np.sin(x) + rng.normal(0, 0.3, 300)})
    with warnings.catch_warnings():
        warnings.simplefilter("error", PanelDesignWarning)
        out = mb.insights(df, "y")
    assert all(f.basis != "design" for f in out)
