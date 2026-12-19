"""shrink_effects (issue #98): many estimates with standard errors, shrunk
under a two-groups prior, with the count of real effects and the expected
gain of a selected top k."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

import mboostrs as mb


def _channels(seed=7):
    rng = np.random.default_rng(seed)
    m = 150
    true = np.zeros(m)
    true[[7, 23, 41, 58, 77, 96, 118, 139]] = 2.5
    se = rng.uniform(0.7, 1.4, m)
    est = true + rng.normal(0, 1, m) * se
    frame = pl.DataFrame({"channel": [f"ch{i:03d}" for i in range(m)],
                          "effect_estimate": est.round(3), "standard_error": se.round(3)})
    return frame, true


def test_issue_reproduction_corrects_the_winners_curse():
    frame, true = _channels()
    fx = mb.shrink_effects(frame, "effect_estimate", label="channel")
    gain = fx.expected_gain(10)
    assert gain["naive_total"] == pytest.approx(22.08, abs=0.01)
    # The true gain of these ten is 10; the raw sum doubles it.
    assert gain["expected_total"] < 12
    assert gain["expected_total"] + 2 * gain["standard_deviation"] > 10
    assert fx.count["lower"] <= 8 <= fx.count["upper"]
    table = fx.to_frame(output="polars")
    assert table.columns[:3] == ["label", "estimate", "standard_error"]
    assert table.filter(pl.col("label") == "ch096")["p_real"][0] > 0.95
    assert "weakly identified" in fx.describe()


def test_ranking_by_the_shrunk_estimate_and_bad_arguments():
    frame, _ = _channels()
    fx = mb.shrink_effects(frame, "effect_estimate", label="channel")
    by_post = fx.expected_gain(5, rank_by="shrunk")
    shrunk = sorted((r["shrunk"] for r in fx.table), reverse=True)[:5]
    assert by_post["expected_total"] == pytest.approx(sum(shrunk))
    with pytest.raises(ValueError, match="rank_by"):
        fx.expected_gain(5, rank_by="p_value")
    with pytest.raises(ValueError, match="k must be"):
        fx.expected_gain(0)


def test_no_real_effects_gives_a_small_count_and_full_shrinkage():
    rng = np.random.default_rng(3)
    data = {"estimate": rng.normal(0, 1, 200), "standard_error": np.ones(200)}
    fx = mb.shrink_effects(data)
    assert fx.count["lower"] == 0
    top = fx.expected_gain(10)
    assert abs(top["expected_total"]) < 0.25 * top["naive_total"]


def test_a_point_mass_quantile_is_the_null_itself():
    frame, _ = _channels()
    fx = mb.shrink_effects(frame, "effect_estimate", label="channel")
    nulls = [r for r in fx.table if r["p_real"] < 0.5]
    assert all(r["lower"] == 0.0 or r["upper"] == 0.0 for r in nulls)


def test_subgroup_tables_feed_it_directly():
    rng = np.random.default_rng(11)
    region = np.repeat(np.arange(12), 200)
    treated = rng.integers(0, 2, region.size)
    y = 1.0 + treated * np.where(region == 3, 2.0, 0.3) + rng.normal(0, 1, region.size)
    sub = mb.causal.subgroup_effects({"y": y, "a": treated, "g": region}, "y", "a", "g")
    fx = mb.shrink_effects(sub.to_frame(output="polars"), label="group", null=0.3)
    assert len(fx.table) == 12
    best = max(fx.table, key=lambda r: r["p_real"])
    assert best["label"] == 3


def test_inputs_are_checked():
    with pytest.raises(ValueError, match="ten"):
        mb.shrink_effects({"estimate": np.zeros(5), "standard_error": np.ones(5)})
    with pytest.raises(ValueError, match="positive"):
        mb.shrink_effects({"estimate": np.zeros(20), "standard_error": np.r_[0.0, np.ones(19)]})
