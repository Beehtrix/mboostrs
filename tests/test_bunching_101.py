"""bunching (issue #101): excess mass below a notch or at a kink against a
polynomial counterfactual."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

import mboostrs as mb


def _incomes(seed=7, n=20000):
    rng = np.random.default_rng(seed)
    latent = rng.lognormal(mean=np.log(45000), sigma=0.5, size=n)
    shift = (latent >= 50000) & (latent <= 58000) & (rng.random(n) < 0.60)
    income = latent.copy()
    income[shift] = rng.uniform(48500, 49950, shift.sum())
    return pl.DataFrame({"income": income}), int(shift.sum())


def test_notch_excess_matches_the_units_that_moved():
    df, moved = _incomes()
    bunch = mb.causal.bunching(df, "income", 50000, bin_width=500, window=(25000, 85000))
    assert moved == 1344
    assert bunch.excess["estimate"] == pytest.approx(moved, rel=0.2)
    assert bunch.excess["lower"] < moved < bunch.excess["upper"]
    assert bunch.missing["estimate"] >= bunch.excess["estimate"]
    low, high = bunch.excluded
    assert low == 48500 and 56000 <= high <= 64000
    bins = bunch.to_frame(output="polars")
    assert bins.filter(pl.col("upper") == 50000)["count"][0] > 3 * bins.filter(
        pl.col("upper") == 50000)["counterfactual"][0]
    assert "notch at 50000" in bunch.describe()


def test_default_bins_and_window_also_recover_it():
    df, moved = _incomes(seed=3)
    bunch = mb.causal.bunching(df, "income", 50000)
    assert bunch.excess["estimate"] == pytest.approx(moved, rel=0.2)


def test_no_bunching_gives_no_excess():
    rng = np.random.default_rng(2)
    bunch = mb.causal.bunching({"x": rng.normal(0, 1, 20000)}, "x", 0.3, n_boot=50)
    assert bunch.excess["lower"] < 0 < bunch.excess["upper"] or abs(
        bunch.excess["estimate"]) < 150


def test_kink_has_excess_around_the_threshold_and_no_hole():
    rng = np.random.default_rng(4)
    x = rng.uniform(0, 100, 30000)
    x = np.r_[x, rng.normal(50, 0.6, 1500)]
    bunch = mb.causal.bunching({"x": x}, "x", 50, kind="kink", bin_width=1, window=(0, 100),
                               degree=3, n_boot=50)
    assert bunch.missing is None and bunch.shifted_share is None
    assert bunch.excess["estimate"] == pytest.approx(1500, rel=0.15)
    low, high = bunch.excluded
    assert low < 50 < high


def test_arguments_are_checked():
    df, _ = _incomes()
    with pytest.raises(ValueError, match="kind"):
        mb.causal.bunching(df, "income", 50000, kind="hole")
    with pytest.raises(ValueError, match="inside the window"):
        mb.causal.bunching(df, "income", 50000, window=(60000, 90000))
    with pytest.raises(ValueError, match="around the threshold"):
        mb.causal.bunching(df, "income", 50000, excluded=(51000, 52000))
