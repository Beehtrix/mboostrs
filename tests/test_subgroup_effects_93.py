"""Subgroup effects with multiplicity and sparse shrinkage (#93)."""

import json

import numpy as np
import polars as pl
import pytest

import mboostrs as mb


def _regions(seed=11, n_regions=40, effect=6.0, where=17):
    """The issue's trial: +6 in one region, 0 elsewhere."""
    rng = np.random.default_rng(seed)
    rows = []
    for reg in range(n_regions):
        nr = int(rng.integers(60, 400))
        t = rng.integers(0, 2, nr)
        y = 50 + (effect if reg == where else 0.0) * t + rng.normal(0, 10, nr)
        rows.append(pl.DataFrame({"region": [reg] * nr, "treated": t, "outcome": y.round(2)}))
    return pl.concat(rows)


@pytest.fixture(scope="module")
def sparse():
    return mb.causal.subgroup_effects(_regions(), "outcome", "treated", "region")


def test_the_real_region_departs_and_the_noise_does_not(sparse):
    rows = {r["group"]: r for r in sparse.table}
    assert rows[17]["departs"] > 0.95
    assert max(r["departs"] for g, r in rows.items() if g != 17) < 0.1
    assert rows[17]["p_holm"] < 0.01
    assert all(r["p_holm"] > 0.05 for g, r in rows.items() if g != 17)


def test_the_selected_effect_sits_between_raw_and_ridge_shrinkage(sparse):
    sel = sparse.selected
    assert sel["group"] == 17
    assert sel["expected_effect_normal"] < sel["expected_effect"] < sel["estimate"]
    assert sel["lower"] < 6.0 < sel["upper"]
    assert "Holm" in sparse.describe()


def test_noise_is_pulled_harder_than_by_the_normal_prior(sparse):
    frame = sparse.to_frame(output="polars").filter(pl.col("group") != 17)
    assert (frame["shrunk"].abs().mean()) < frame["shrunk_normal"].abs().mean()


def test_the_normal_prior_and_its_heterogeneity_test():
    res = mb.causal.subgroup_effects(_regions(), "outcome", "treated", "region",
                                     prior="normal")
    assert res.prior_fit["tau"] >= 0
    assert all(np.isnan(r["departs"]) for r in res.table)
    null = mb.causal.subgroup_effects(_regions(effect=0.0), "outcome", "treated", "region")
    assert null.heterogeneity["p_value"] > 0.01
    assert null.prior_fit["share_departing"] < 0.2


def test_small_subgroups_are_left_out_and_named():
    df = _regions(n_regions=6)
    df = pl.concat([df, pl.DataFrame({"region": [99] * 3, "treated": [1, 1, 0],
                                      "outcome": [50.0, 51.0, 49.0]})])
    res = mb.causal.subgroup_effects(df, "outcome", "treated", "region")
    assert 99 not in {r["group"] for r in res.table}
    assert any("99" in note for note in res.notes)


def test_input_checks_and_exports(sparse):
    df = _regions(n_regions=5)
    with pytest.raises(ValueError, match="prior"):
        mb.causal.subgroup_effects(df, "outcome", "treated", "region", prior="horseshoe")
    with pytest.raises(ValueError, match="0/1"):
        mb.causal.subgroup_effects(df, "outcome", "outcome", "region")
    json.dumps(sparse.to_dict())
    assert sparse.to_frame(output="polars").height == 40
