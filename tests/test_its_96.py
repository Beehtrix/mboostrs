"""Interrupted time series: the absorption warning and the its() route (#96)."""

import json
import warnings

import numpy as np
import polars as pl
import pytest

import mboostrs as mb
from mboostrs._its import InterventionAbsorptionWarning, intervention_terms

FORMULA = "visits ~ bbs(month, df=4) + bols(post) + bols(since) + bols(sin12) + bols(cos12)"


def _series(seed=11, level=0.0, slope=0.25, rho=0.6):
    """The issue's series: 72 months, seasonal amplitude 6, AR(1) errors,
    intervention from month 49."""
    rng = np.random.default_rng(seed)
    t = np.arange(1, 73)
    eps = np.zeros(72)
    for i in range(72):
        eps[i] = (rho * eps[i - 1] if i else 0) + rng.normal(0, 1.2)
    post = (t >= 49).astype(float)
    since = np.maximum(t - 48, 0) * post
    y = (50 + 0.10 * t + 6.0 * np.sin(2 * np.pi * (t - 46) / 12)
         + level * post + slope * since + eps)
    return pl.DataFrame({"month": t, "visits": y, "post": post, "since": since,
                         "sin12": np.sin(2 * np.pi * t / 12),
                         "cos12": np.cos(2 * np.pi * t / 12)})


def test_the_issue_formula_warns_in_gam_and_gamboost():
    df = _series()
    for fit in (mb.gam, mb.gamboost):
        with pytest.warns(InterventionAbsorptionWarning, match="absorb") as caught:
            fit(FORMULA, df)
        message = str(caught[0].message)
        assert "bols(post) (a step at month = 49)" in message
        assert "bols(since) (a ramp at month = 49)" in message
        assert "mb.causal.its" in message
        assert caught[0].filename == __file__


def test_a_linear_trend_with_the_same_terms_does_not_warn():
    df = _series()
    with warnings.catch_warnings():
        warnings.simplefilter("error", InterventionAbsorptionWarning)
        mb.gam("visits ~ bols(month) + bols(post) + bols(since) + bols(sin12) + bols(cos12)", df)


def test_detection_reads_the_data_not_the_names():
    df = _series().rename({"post": "a", "since": "b"})
    found = intervention_terms(["bbs(month)", "bols(a)", "bols(b)", "bols(sin12)"], df)
    assert found == [("bbs(month)", "month", [("bols(a)", "step", 49.0),
                                             ("bols(b)", "ramp", 49.0)])]
    # A column that is linear in month everywhere is not a ramp, and a
    # seasonal term is neither.
    df = df.with_columns((pl.col("month") * 2.0).alias("double"))
    assert intervention_terms(["bbs(month)", "bols(double)", "bols(cos12)"], df) == []


def test_its_recovers_the_issue_estimands():
    res = mb.causal.its(_series(), "visits", "month", start=49, period=12,
                        horizons=(12,))
    lc, sc = res.level_change, res.slope_change
    assert lc["lower"] < 0.0 < lc["upper"]
    assert sc["lower"] < 0.25 < sc["upper"]
    effect = res.effects[0]
    assert effect["horizon"] == 12 and effect["observed_after"]
    assert effect["lower"] < 3.0 < effect["upper"]
    assert res.diagnostics["n_pre"] == 48 and res.diagnostics["n_post"] == 24
    assert 0.3 < res.diagnostics["rho"] < 0.9


def test_its_intervals_cover_in_repeated_series():
    covered = 0
    for seed in range(60):
        res = mb.causal.its(_series(seed=seed), "visits", "month", start=49, period=12)
        covered += res.slope_change["lower"] < 0.25 < res.slope_change["upper"]
    assert covered >= 51


def test_hac_errors_say_they_undercover_in_a_short_series():
    res = mb.causal.its(_series(), "visits", "month", start=49, period=12, errors="hac")
    assert res.diagnostics["lags"] == 3
    assert any("too narrow" in note for note in res.notes)


def test_its_refuses_a_panel_and_too_short_a_segment():
    df = _series()
    with pytest.raises(ValueError, match="mb.causal.did"):
        mb.causal.its(pl.concat([df, df]), "visits", "month", start=49)
    with pytest.raises(ValueError, match="at least 3 periods before"):
        mb.causal.its(df, "visits", "month", start=2)
    with pytest.raises(ValueError, match="errors must be"):
        mb.causal.its(df, "visits", "month", start=49, errors="ols")


def test_its_takes_dates():
    df = _series()
    dates = np.arange("2020-01", "2026-01", dtype="datetime64[M]").astype("datetime64[D]")
    df = df.with_columns(pl.Series("date", dates))
    res = mb.causal.its(df, "visits", "date", start="2024-01-01", period=365.25,
                        horizons=(365,))
    assert res.diagnostics["n_pre"] == 48
    assert res.effects[0]["observed_after"]


def test_its_result_exports():
    res = mb.causal.its(_series(), "visits", "month", start=49, period=12,
                        horizons=(6, 12, 36))
    json.dumps(res.to_dict())
    frame = res.to_frame(output="polars")
    assert frame.height == 3
    assert frame["observed_after"].to_list() == [True, True, False]
    assert "beyond the observed data" in res.describe()
