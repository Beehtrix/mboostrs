"""#136: with a weak instrument iv_effect printed a finite normal interval as
its only interval, while the Anderson-Rubin set, whose coverage does not
depend on the first stage, excluded no value of the effect."""

import warnings

import numpy as np
import polars as pl
import pytest

import mboostrs


def _lottery(seed, strength, n=1000):
    rng = np.random.default_rng(seed)
    z = rng.integers(0, 2, n)
    u = rng.normal(0, 1, n)
    d = (rng.random(n) < 1 / (1 + np.exp(-(-0.2 + strength * z + 1.1 * u)))).astype(int)
    y = 1.0 * d + 3.0 * u + rng.normal(0, 2, n)
    frame = pl.DataFrame({"lottery_win": z, "participated": d, "outcome": y,
                          "baseline_x": np.random.default_rng(0).normal(0, 1, n)})
    spec = mboostrs.CausalSpec(
        outcome="outcome", treatment="participated", covariates=("baseline_x",),
        time_zero="lottery", follow_up="outcome", estimand="late",
        adjustment_rationale="lottery randomized; baseline_x for precision only")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return mboostrs.iv_effect(frame, spec, instrument="lottery_win")


def _grid_set(result, grid, critical=1.959964):
    """The values a brute-force score test does not reject."""
    p = result.instrument_residual * result.outcome_residual
    r = result.instrument_residual * result.treatment_residual
    kept = []
    for b in grid:
        e = p - b * r
        kept.append(abs(e.sum()) <= critical * np.sqrt((e ** 2).sum()))
    return grid[np.array(kept)]


def test_a_weak_instrument_gets_an_unbounded_set_and_says_so():
    result = _lottery(20261221, 0.35)
    assert result.weak_instrument
    assert np.all(np.isfinite(result.interval))
    assert result.robust_set == ((-np.inf, np.inf),)
    assert not result.robust_set_bounded
    text = result.describe()
    assert "not valid here" in text
    assert "Anderson-Rubin 95% confidence set" in text
    assert "exclude no value" in text


@pytest.mark.parametrize("seed, strength", [(1, 3.0), (2, 1.0), (3, 0.6)])
def test_the_closed_form_matches_a_grid_inversion(seed, strength):
    result = _lottery(seed, strength)
    assert result.robust_set_bounded
    (low, high), = result.robust_set
    kept = _grid_set(result, np.linspace(-60, 60, 24001))
    assert kept.min() == pytest.approx(low, abs=0.01)
    assert kept.max() == pytest.approx(high, abs=0.01)
    assert low <= result.estimate <= high


def test_a_strong_instrument_keeps_its_description():
    result = _lottery(1, 3.0)
    assert not result.weak_instrument
    assert "Anderson-Rubin" not in result.describe()
