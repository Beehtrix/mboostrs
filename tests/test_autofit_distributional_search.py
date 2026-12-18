"""Distributional autofit's training-only comparisons and executable recipes."""
from __future__ import annotations

import json
import pickle
import subprocess
import sys
from dataclasses import replace
from statistics import NormalDist

import numpy as np
import polars as pl
import pytest

import mboostrs as mb
from mboostrs._double_search import _fit_joint

FAST = dict(folds=3, max_mstop=80, max_pairs=0, include_tree=False, include_radial=False)
pytestmark = pytest.mark.filterwarnings("ignore::mboostrs._extrapolation.ExtrapolationWarning")


def _frame(n=180):
    rng = np.random.default_rng(34)
    x = rng.uniform(-1, 1, n)
    z = rng.uniform(-1, 1, n)
    y = np.exp(2 + x + (0.16 + 0.2 * x**2) * rng.normal(size=n))
    return pl.DataFrame(dict(x=x, z=z, y=y))


@pytest.mark.parametrize("method", ["reml", "boosting"])
def test_joint_comparison_refits_both_candidates_without_the_scored_rows(method, monkeypatch):
    import mboostrs._double_search as search

    data = _frame()
    fits, assessments = [], []
    original = search.fit_double_model
    scorer = search.row_nll

    def fit(df, *args, **kwargs):
        fits.append(set(df["y"]))
        return original(df, *args, **kwargs)

    def score(family, y, params):
        assessments.append(set(y))
        return scorer(family, y, params)

    monkeypatch.setattr(search, "fit_double_model", fit)
    monkeypatch.setattr(search, "row_nll", score)
    model = mb.autofit(data, "y", family=mb.GaussianLSS(), joint_refit=method, **FAST)
    assert len(fits) == 4
    assert len(assessments) == 6
    for train, base, joint in zip(fits[:3], assessments[::2], assessments[1::2], strict=True):
        assert base == joint
        assert not train & base
        assert len(train) + len(base) == len(data)
    report = model.joint_refit
    assert report["joint_score"] < report["double_score"]
    assert report["selected"] == method
    assert model.joint_model is not None
    if method == "reml":
        assert model.joint_model.conditional_on_selection
    else:
        assert "bols(x)" in model.joint_formulas["mu"] and "df=1" in model.joint_formulas["mu"]


def test_joint_comparison_keeps_the_double_model_when_the_candidate_loses(monkeypatch):
    import mboostrs._double_search as search

    data = _frame()
    scorer = search.row_nll
    calls = 0

    def score(family, y, params):
        nonlocal calls
        calls += 1
        return scorer(family, y, params) + (100 if calls % 2 == 0 else 0)

    monkeypatch.setattr(search, "row_nll", score)
    model = mb.autofit(data, "y", family=mb.GaussianLSS(), **FAST)
    baseline = mb.autofit(data, "y", family=mb.GaussianLSS(), joint_refit="none", **FAST)
    assert model.joint_refit["selected"] == "none"
    assert model.joint_model is None
    np.testing.assert_allclose(model.predict(data), baseline.predict(data))


def test_reml_fallback_preserves_the_tree_and_both_ard_weights():
    data = _frame()
    base = mb.autofit(data, "y", family=mb.GaussianLSS(), joint_refit="none", **FAST)
    base.mean_model = base.mean_model.boost("btree(x, z, maxdepth=2)", mstop=5, gate=None)
    term = "brad(x, z, knots=20, df=3, weights=ard)"
    mean_ard, spread_ard = {"x": 1., "z": 2.}, {"x": 2., "z": 1.}
    base.mean_model = base.mean_model.boost(term, mstop=5, gate=None, env={"ard": mean_ard})
    base.spread_model = base.spread_model.boost(term, mstop=5, gate=None, env={"ard": spread_ard})
    joint = _fit_joint(base, data, None, "reml", folds=3, seed=0, nu=0.1, max_mstop=20)
    assert joint.spec.kind == "gamboostLSS"
    assert "btree" in joint.fallback and "btree" in joint.spec.formula["mu"]
    assert set(tuple(w.items()) for w in joint.spec.arguments["env"].values()) == {
        tuple(mean_ard.items()), tuple(spread_ard.items())}
    assert np.isfinite(joint.predict(base, data)["sigma"]).all()


def test_distributional_family_search_uses_comparable_held_out_scores():
    data = _frame(260)
    result = mb.autofit(data, "y", family="auto_lss", joint_refit="none", **FAST)
    scores = result.family_selection
    assert {"GaussianLSS", "GammaLSS", "LogNormalLSS"} <= scores.keys()
    assert result.family_name == min(scores, key=lambda name: scores[name]["nll"])
    lognormal = mb.autofit(data, "y", family="lognormallss", joint_refit="none", **FAST)
    np.testing.assert_allclose(lognormal.log_density(data),
                               np.log(lognormal.family.pdf(data["y"], lognormal.params(data))))
    counts = data.with_columns(pl.col("y").round())
    result = mb.autofit(counts, "y", family="auto_lss", joint_refit="none", **FAST)
    scores = result.family_selection
    assert np.isfinite(scores["NBinomialLSS"]["crps"])
    assert result.family_name == min(scores, key=lambda name: scores[name]["crps"])


class _Spec:
    target = "y"
    selected_features = ["x", "z"]
    ard_weights = {"x": 1.0, "z": 1.0}
    fidelity = {}

    def apply_transforms(self, frame, **kwargs):
        return frame

    def to_mboostrs_formula(self, **kwargs):
        return "y ~ bbs(x) + bbs(z)"

    def to_mboostrs_stages(self, **kwargs):
        return {"main": "bbs(x) + bbs(z)"}


class _Kumo:
    def __init__(self, calibrated):
        self.calibrated = calibrated
        self.held = []

    def discover_dgp_spec(self, frame, target, seed):
        return _Spec()

    def predict(self, context, query, *, target, features, num_estimators, quantiles, seed):
        assert target not in query.columns
        assert not set(context["x"]) & set(query["x"])
        self.held.extend(query["x"])
        x = query["x"].to_numpy()
        center = np.exp(2 + x)
        band = (1.5 + x*x) * (1 if self.calibrated else 0.0001)
        return pl.DataFrame({f"q{p}": center + NormalDist().inv_cdf(p) * band for p in quantiles})


def test_kumo_cross_fits_five_folds_and_falls_back_when_miscalibrated():
    data = _frame(480)
    # Use the expert's own stated location-scale surface to test coverage.
    rng = np.random.default_rng(91)
    x = data["x"].to_numpy()
    data = data.with_columns(y=pl.Series(np.exp(2 + x) + (1.5 + x*x) * rng.normal(size=x.size)))
    for calibrated in (True, False):
        kumo = _Kumo(calibrated)
        model = mb.autofit(data, "y", family=mb.GaussianLSS(), surrogate=kumo, joint_refit="none", **FAST)
        assert sorted(kumo.held) == sorted(data["x"])
        assert model.spread_evidence["folds"] == 5
        assert model.spread_evidence["source"] == ("kumo" if calibrated else "residuals")


def test_exported_joint_recipe_replays_in_a_clean_process(tmp_path):
    data = _frame().rename({"y": "x_1", "x": "x 1"}).select("x_1", "x 1", "z")
    model = mb.autofit(data, "x_1", family="lognormallss", **FAST)
    assert model.joint_model is not None
    recipe = model.recipe()
    save, frame = tmp_path / "recipe.pkl", tmp_path / "train.arrow"
    save.write_bytes(pickle.dumps(recipe))
    data.write_ipc(frame)
    result = subprocess.run(
        [sys.executable, "-c",
         "import json,pickle,polars as pl,sys;"
         "recipe=pickle.load(open(sys.argv[1],'rb')); data=pl.read_ipc(sys.argv[2]);"
         "model=recipe.build(data); print(json.dumps({k:v.tolist() for k,v in model.params(data.head(5)).items()}))",
         str(save), str(frame)], check=True, capture_output=True, text=True)
    for key, values in json.loads(result.stdout).items():
        np.testing.assert_allclose(values, model.predict(data.head(5), parameter=key))

    base = replace(recipe, joint=None)
    edited = replace(base, mean=replace(base.mean, formula=tuple(
        replace(stage, rhs="bols(z)") for stage in base.mean.formula)))
    np.testing.assert_array_equal(base.build(data).predict(data, parameter="sigma"),
                                  edited.build(data).predict(data, parameter="sigma"))
    with pytest.raises(ValueError, match="original order"):
        recipe.build(data.reverse())
