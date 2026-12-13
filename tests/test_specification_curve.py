"""specification_curve scores the candidates a search touched on one fold partition."""


import numpy as np
import pytest

import mboostrs as mb


def panel(seed=3, n=120):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, n)
    z = rng.normal(size=n)
    w = rng.lognormal(0, 1, n)
    y = np.sin(3 * x) + 0.5 * z + 0.2 * np.log1p(w) + rng.normal(0, 0.3, n)
    return {"x": x, "z": z, "w": w, "y": y}


def by_rhs(curve):
    return {row["rhs"]: row for row in curve.records}


def test_unknown_sources_are_refused():
    with pytest.raises(TypeError, match="source must be"):
        mb.specification_curve({"not": "a transcript"}, panel(), "y")


def test_a_discover_result_is_a_source_and_its_draft_is_declared():
    rng = np.random.default_rng(0)
    x = rng.uniform(-2, 2, 200)
    junk = rng.normal(size=200)
    y = np.sin(x) + rng.normal(0, 0.3, 200)
    data = {"x": x, "junk": junk, "y": y}
    result = mb.discover(data, "y", seed=0, interactions=False, spread=False)
    curve = mb.specification_curve(result, data, "y")
    draft = next(entry["candidate"] for entry in result.log if entry["stage"] == "draft")
    rows = by_rhs(curve)
    assert draft in rows and rows[draft]["origin"] == "declared"
    selected = next(row for row in curve.records if row["role"] == "selected")
    assert selected["rhs"] == result.formula
    assert curve.post_hoc is (len(curve.records) > 1)


def test_a_discover_result_with_a_log_scale_driver_is_scored_on_the_joint_score():
    # Heteroscedastic noise: discover adopts a log-scale term, so the curve mixes
    # the Gaussian mean candidates with GaussianLSS candidates.
    rng = np.random.default_rng(0)
    n = 300
    x = rng.uniform(-2, 2, n)
    z = rng.uniform(-2, 2, n)
    g = rng.integers(0, 2, n).astype(float)
    junk = rng.normal(size=n)
    y = np.sin(x) + 1.5 * z * g + rng.normal(0, 0.5, n) * np.exp(0.5 * x)
    data = {"x": x, "z": z, "g": g, "junk": junk, "y": y}
    result = mb.discover(data, "y", seed=0)
    assert result.spread_formula is not None
    curve = mb.specification_curve(result, data, "y")
    assert curve.score == "family"
    assert any("joint score of GaussianLSS" in note for note in curve.notes)
    assert {row["family"] for row in curve.records} == {"GaussianLSS"}
    selected = next(row for row in curve.records if row["role"] == "selected")
    assert selected["rhs"] == f"mu: {result.formula}; sigma: {result.spread_formula}"
    assert len(curve.records) > 2
