"""Unit and integration tests for v0.2.7 roadmap features."""

from __future__ import annotations


import numpy as np
import polars as pl

import mboostrs as mb


def test_gam_refit_simultaneous_whole_curve_bands():
    """Simultaneous Bayesian bands are wider than pointwise bands and deterministic."""
    rng = np.random.default_rng(7)
    n = 600
    x = rng.uniform(-2.0, 2.0, n)
    y = np.sin(2.0 * x) + rng.normal(0.0, 0.4, n)
    df = pl.DataFrame({"x": x, "y": y})
    m = mb.gamboost("y ~ bbs(x)", data=df, control=mb.boost_control(100, 0.1))
    ref = mb.gam_refit(m)
    grid = pl.DataFrame({"x": np.linspace(-2.0, 2.0, 80)})

    pw = ref.effects(grid, level=0.90, simultaneous=False)["bbs(x)"]
    sim1 = ref.effects(grid, level=0.90, simultaneous=True, n_sim=1500, seed=123)["bbs(x)"]
    sim2 = ref.effects(grid, level=0.90, simultaneous=True, n_sim=1500, seed=123)["bbs(x)"]

    np.testing.assert_allclose(sim1[1], sim2[1], rtol=0, atol=1e-12)
    np.testing.assert_allclose(sim1[2], sim2[2], rtol=0, atol=1e-12)
    assert np.all(sim1[1] < pw[1])
    assert np.all(sim1[2] > pw[2])
