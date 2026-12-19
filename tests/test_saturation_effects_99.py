"""saturation_effects (issue #99): direct and spillover effects when groups
are randomized to treated shares."""

from __future__ import annotations

import warnings

import numpy as np
import polars as pl
import pytest

import mboostrs as mb
from mboostrs._extrapolation import ExtrapolationWarning


def _villages(seed=20261219, villages=120, per=40, levels=(0, 0.25, 0.5, 0.75)):
    rng = np.random.default_rng(seed)
    sats = np.repeat(levels, villages // len(levels))
    rng.shuffle(sats)
    rows = []
    for v, s in enumerate(sats):
        ve = rng.normal(0, 1.5)
        treated = (rng.random(per) < s).astype(int) if s > 0 else np.zeros(per, dtype=int)
        y = 50 + 4 * treated + 6 * s + ve + rng.normal(0, 5, per)
        rows += [(v, float(s), int(treated[i]), float(y[i])) for i in range(per)]
    return pl.DataFrame(rows, schema=["village", "share", "treated", "outcome"], orient="row")


def test_issue_reproduction_separates_direct_spillover_and_rollout():
    df = _villages()
    with pytest.warns(ExtrapolationWarning, match="largest share in the design is 0.75"):
        sat = mb.causal.saturation_effects(df, "outcome", "treated", "village", "share")
    assert sat.naive["estimate"] == pytest.approx(5.94, abs=0.01)
    for name, truth in (("direct", 4.0), ("spillover", 6.0), ("rollout", 10.0)):
        row = sat.effect(name)
        assert row["lower"] < truth < row["upper"], name
    assert not sat.effect("direct")["extrapolated"]
    assert sat.effect("rollout")["extrapolated"]
    by_share = sat.to_frame("by_share", output="polars")
    assert by_share["share"].to_list() == [0.0, 0.25, 0.5, 0.75]
    assert by_share["spillover"][0] is None or np.isnan(by_share["spillover"][0])
    spill = by_share["spillover"].to_list()[1:]
    assert spill == sorted(spill)
    assert "neither" in sat.describe()


def test_a_design_that_reaches_full_saturation_does_not_extrapolate():
    df = _villages(levels=(0, 0.5, 1.0), villages=90)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ExtrapolationWarning)
        sat = mb.causal.saturation_effects(df, "outcome", "treated", "village", "share")
    assert not sat.effect("rollout")["extrapolated"]
    full = sat.to_frame("by_share", output="polars").filter(pl.col("share") == 1.0)
    assert full["n_untreated"][0] == 0
    assert np.isfinite(full["total"][0])


def test_without_pure_controls_only_direct_effects_are_reported():
    df = _villages(levels=(0.25, 0.5, 0.75))
    sat = mb.causal.saturation_effects(df, "outcome", "treated", "village", "share")
    assert [r["effect"] for r in sat.effects] == ["direct"]
    assert any("no pure control" in note.lower() for note in sat.notes)
    with pytest.raises(KeyError, match="direct"):
        sat.effect("rollout")


def test_shares_are_checked():
    df = _villages()
    bad = df.with_columns(pl.when(pl.col("village") == 0).then(pl.Series(
        np.linspace(0, 1, df.height))).otherwise(pl.col("share")).alias("share"))
    with pytest.raises(ValueError, match="constant within each group"):
        mb.causal.saturation_effects(bad, "outcome", "treated", "village", "share")
    with pytest.raises(ValueError, match="share 0 has treated"):
        mb.causal.saturation_effects(df.with_columns(pl.lit(1).alias("treated")),
                                     "outcome", "treated", "village", "share")


def test_observed_share_is_used_when_none_is_given():
    df = _villages()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExtrapolationWarning)
        sat = mb.causal.saturation_effects(df, "outcome", "treated", "village")
    assert sat.share == "(observed share)"
    assert any("observed treated share" in note for note in sat.notes)


def test_aipw_assumptions_point_to_spillover():
    from mboostrs.causal import _IDENTIFICATION_ASSUMPTIONS

    assert any("saturation_effects" in a for a in _IDENTIFICATION_ASSUMPTIONS)
