"""Joint geographic trees are discoverable, budgeted and replayable."""


import numpy as np

import mboostrs as mb


def _geography(n=600, seed=7, smooth=False):
    rng = np.random.default_rng(seed)
    lon, lat = rng.uniform(-1, 1, (2, n))
    signal = 2 * lon + lat if smooth else 3 * np.where(lon * lat > 0, 1, -1)
    return {"lon": lon, "lat": lat, "y": signal + rng.normal(0, 0.2, n)}


def test_joint_tree_formula_matches_explicit_learner_and_predicts_new_rows():
    data = _geography()
    control = mb.boost_control(80, nu=0.1)
    formula = mb.gamboost("y ~ btree(lon, lat, maxdepth=6, selection=sse)",
                          data, control=control)
    explicit = mb.gamboost("y ~ .", data,
                           learners=[mb.Btree(["lon", "lat"], maxdepth=6, selection="sse")],
                           control=control)
    dot = mb.gamboost("y ~ btree(., maxdepth=6, selection=sse)", data, control=control)
    newdata = {"lon": np.array([-0.8, -0.8, 0.8, 0.8]),
               "lat": np.array([-0.8, 0.8, -0.8, 0.8])}
    np.testing.assert_allclose(formula.predict(newdata), explicit.predict(newdata), atol=1e-12)
    np.testing.assert_allclose(formula.predict(newdata), dot.predict(newdata), atol=1e-12)
    assert np.mean((formula.predict(newdata) - [3, -3, -3, 3]) ** 2) < 0.1


def _geography_with_main_effect(n=600, seed=7):
    rng = np.random.default_rng(seed)
    lon, lat, z = rng.uniform(-1, 1, (3, n))
    signal = 3 * np.where(lon * lat > 0, 1, -1) + z
    return {"lon": lon, "lat": lat, "z": z, "y": signal + rng.normal(0, 0.2, n)}


def _geography_with_coded_latitude(n=600, seed=7):
    # Six latitude bands coded 10-15: autospec reads a whole-number column
    # with 3-12 distinct values as group labels and gives it a brandom term
    # (codes starting at 0 or 1 would read as a count and get a bbs term).
    rng = np.random.default_rng(seed)
    lon, z = rng.uniform(-1, 1, (2, n))
    lat = rng.integers(10, 16, n).astype(float)
    signal = 3 * np.where(lon * (lat - 12.5) > 0, 1, -1) + z
    return {"lon": lon, "lat": lat, "z": z, "y": signal + rng.normal(0, 0.2, n)}


