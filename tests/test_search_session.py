"""Agent-directed search must keep its fold, budget and test boundaries."""


import numpy as np

import mboostrs as mb


def sample(seed=13, groups=6, rows_per_group=18):
    rng = np.random.default_rng(seed)
    n = groups * rows_per_group
    x = rng.uniform(-1, 1, n)
    z = rng.normal(size=n)
    group = np.repeat([f"state_{i}" for i in range(groups)], rows_per_group)
    y = 4*x*x + .6*z + rng.normal(0, .12, n)
    return {"x": x, "z": z, "state": group, "y": y}


def test_coef_and_btree_splits_expose_the_fitted_tree():
    """Issue #46, narrowed: coef() crashed for every btree-containing model
    (tree coefficient vectors encode structure and do not add), and nothing
    public read a fitted tree's split points. Both now work: per-step
    decoded node records under the disambiguated learner name, and the
    cutpoints each tree actually used with their boosting-step counts."""
    rng = np.random.default_rng(2)
    n = 240
    x = rng.uniform(0, 3, n)
    z = rng.uniform(0, 1, n)
    y = x * (z >= .3) + rng.normal(0, .12, n)
    model = mb.gamboost("y ~ bols(x) + btree(x, z, maxdepth=1, preset='classic')",
                        data={"x": x, "z": z, "y": y}, family=mb.Gaussian(),
                        control=mb.boost_control(40, .3))

    coefficients = model.coef()
    # A bols(x) reports [intercept, slope], as mboost's coef does.
    linear = coefficients["x (bols)"]
    assert np.shape(linear) == (2,)
    records = coefficients["x (btree)"]
    assert records and all("nodes" in record for record in records)
    kinds = {node["kind"] for record in records for node in record["nodes"]}
    assert kinds <= {"split", "leaf", "level_split"} and "split" in kinds
    raw = model.coef(aggregate="none")["x (btree)"]
    assert isinstance(raw[0], list)  # decoded per step, not the flat encoding

    splits = model.btree_splits()["x (btree)"]
    assert splits["variables"] == ["x", "z"]
    on_z = [row for row in splits["splits"] if row["variable"] == "z"]
    assert on_z and min(abs(row["cutpoint"] - .3) for row in on_z) < .05
    assert all(row["steps"] >= 1 for row in splits["splits"])


def heteroscedastic_sample(seed=5, n=240):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, n)
    z = rng.uniform(-1, 1, n)
    y = 2 * x + rng.normal(0, np.exp(0.8 * z), n)
    return {"x": x, "z": z, "y": y}


