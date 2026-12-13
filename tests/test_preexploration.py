"""Preliminary exploration proposes comparisons and shares its fit across probes."""

import numpy as np



def line_data():
    x, noise = np.meshgrid(np.linspace(-1, 1, 20), np.linspace(-1, 1, 20))
    return {"x": x.ravel(), "noise": noise.ravel(), "y": 3 * x.ravel()}


def test_wide_exploration_caps_partial_dependence_without_discarding_shapes():
    import json

    from mboostrs._rust import preexplore_json

    x = np.random.default_rng(3).normal(size=(40, 34))
    result = json.loads(preexplore_json(x, np.ascontiguousarray(3 * x[:, 0]),
                                       [0] * 34, [0] * 34, rounds=5, pairs=False))
    untouched = [row for row in result["columns"] if row["partial"] is None]
    assert len(untouched) == 2
    assert all(row["shapes"] == ["bols", "bbs", "btree"] for row in untouched)
    assert result["pairs"] == []


