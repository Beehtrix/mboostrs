"""Issue #122: screen_discontinuities does not flag jumps on a relationship that
is continuous and only changes slope (a regression kink)."""

import numpy as np
import polars as pl

import mboostrs as mb


def _kink(seed, n=6000):
    rng = np.random.default_rng(seed)
    r = rng.uniform(25, 80, n)
    y = 20 + 0.8 * r - 0.5 * np.maximum(0, r - 50) + rng.normal(0, 4, n)
    return r, y


def test_kink_from_the_issue_flags_no_hit():
    r, y = _kink(0)
    hits = mb.screen_discontinuities(pl.DataFrame({"r": r, "y": y}), y)
    assert len(hits) == 25
    # Each of the 25 rows is its own test at about 5%, so one stray flag
    # among them is the expected multiplicity; on main 15 were flagged.
    assert sum(h.flagged for h in hits) <= 1, [repr(h) for h in hits if h.flagged]
    top = hits[0]
    assert not top.flagged
    assert abs(top.kink_x - 50) < 1
    assert abs(top.z) > 4 and abs(top.z_given_kink) < 2
    assert "not flagged" in repr(top)


def test_kink_winner_rarely_flags_across_seeds():
    flagged = 0
    for seed in range(10):
        r, y = _kink(seed, n=3000)
        flagged += mb.screen_discontinuities(pl.DataFrame({"r": r}), y, seed=seed)[0].flagged
    assert flagged <= 2


def test_a_real_step_on_a_slope_still_flags():
    rng = np.random.default_rng(0)
    r = rng.uniform(25, 80, 6000)
    y = 20 + 0.8 * r + 2.0 * (r > 50) + rng.normal(0, 4, 6000)
    top = mb.screen_discontinuities(pl.DataFrame({"r": r}), y)[0]
    assert top.flagged, repr(top)
    assert abs(top.threshold_x - 50) < 2
    assert top.jump_given_kink > 1.0


def test_kink_with_another_column_does_not_flag_a_diagonal_row():
    rng = np.random.default_rng(3)
    r = rng.uniform(25, 80, 3000)
    w = rng.uniform(0, 1, 3000)
    y = 20 + 0.8 * r - 0.5 * np.maximum(0, r - 50) + rng.normal(0, 4, 3000)
    top = mb.screen_discontinuities(pl.DataFrame({"r": r, "w": w}), y)[0]
    assert not top.flagged, repr(top)


def test_planted_diagonal_jump_still_flags():
    rng = np.random.default_rng(1)
    n = 800
    s0, s1 = rng.uniform(0, 1, n), rng.uniform(0, 1, n)
    y = 2.0 * (s1 > 0.45 + 0.35 * s0) + 1.5 * s0 + 0.5 * rng.normal(size=n)
    top = mb.screen_discontinuities(pl.DataFrame({"s0": s0, "s1": s1}), y, seed=0)[0]
    assert top.kind == "diagonal" and top.flagged and top.typed_jump, repr(top)
    assert np.isnan(top.kink_x) and abs(top.z_given_kink) >= 2


def test_the_slope_change_is_estimated_at_the_kink():
    r, y = _kink(0)
    top = mb.screen_discontinuities(pl.DataFrame({"r": r, "y": y}), y)[0]
    assert top.kink_test == "computed"
    assert abs(top.slope_change - (-0.5)) < 0.1
    assert abs(top.slope_change_z) > 4
    assert "slope change" in repr(top)


def test_a_few_valued_column_is_not_flagged_on_an_untested_step():
    # Four values cannot tell a step from a bend: the background that can
    # bend is not estimable there, and the row must not flag as if it passed.
    rng = np.random.default_rng(4)
    x = rng.integers(0, 4, 4000).astype(float)
    y = 1.5 * (x >= 2) + rng.normal(0, 1, 4000)
    hits = mb.screen_discontinuities(pl.DataFrame({"x": x}), y)
    assert hits
    for hit in hits:
        assert hit.kink_test == "not computable"
        assert not hit.flagged
    assert "cannot be told apart" in repr(hits[0])


def test_a_hand_built_hit_keeps_the_plain_rule():
    r, y = _kink(0)
    hit = mb.screen_discontinuities(pl.DataFrame({"r": r}), y)[0]
    import dataclasses
    plain = dataclasses.replace(hit, kink_test="not run")
    assert plain.flagged == (abs(hit.z) >= 2 and hit.gain > 0)
