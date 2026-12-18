"""Contracts for expert evidence, graph specifications and a target-free audit."""
from __future__ import annotations

import json

import numpy as np
import polars as pl

import mboostrs as mb
from mboostrs._constraints import forbidden_hits, main_columns, rhs_terms


def _frame(seed=1):
    rng = np.random.default_rng(seed)
    x, z = rng.uniform(-1, 1, (2, 240))
    noise = rng.normal(size=len(x))
    return pl.DataFrame({"x": x, "z": z, "ignored": rng.normal(size=len(x)),
                         "y": x*z + .4*x + .12*noise})


class _Dgp:
    target = "y"
    selected_features = ["x", "z"]
    ard_weights = {"x": 1.0, "z": 1.0}
    fidelity = {"r2_additive": .65, "r2_ga2m": .95}

    def apply_transforms(self, frame, **kwargs):
        return frame

    def to_mboostrs_formula(self, **kwargs):
        return "y ~ bbs(x) + bbs(z)"

    def to_mboostrs_stages(self, **kwargs):
        return {"main": "bbs(x)", "pairs": "bbs(x) %X% bbs(z)", "tree": "btree(x, z, maxdepth=2)"}

    def to_dict(self):
        return dict(features=[{"feature": "x", "shape": "increasing", "monotonicity": .9, "importance": .5}],
                    selected_features=self.selected_features, fidelity=self.fidelity,
                    interactions=[{"var1": "x", "var2": "z", "variance_share": .3}],
                    distribution={"recommended_family": "Gaussian", "heteroscedastic": False})


def test_discover_reports_kumo_evidence_on_selection_rows_only():
    data = _frame()
    class Kumo:
        def discover_dgp_spec(self, data, target, **kwargs):
            self.context = set(data["y"])
            return _Dgp()

    model = Kumo()
    result = mb.discover(data[:160], "y", newdata=data[220:].drop("y"),
                         calibration=data[160:220], surrogate=model, max_mstop=45)
    assert model.context == set(data[:160]["y"])
    assert not set(data[160:]["y"]) & model.context
    report = result.surrogate_evidence
    assert report["fidelity"] == _Dgp.fidelity
    assert report["pair_comparison"][0]["kumo"]["variance_share"] == .3
    assert "mboostrs" in report["main_comparison"][0]
    assert result.recipe().metadata["surrogate"] == "kumo"
    json.dumps(result.to_dict())


def test_autofit_constraints_are_applied_before_either_search_and_replayed():
    data = _frame()
    args = dict(family="gaussian", folds=3, max_mstop=60, candidates=["x"], mandatory_terms=["z"],
                forbidden_pairs=[("x", "z")], heredity="strong")
    for source in ("none", _Dgp()):
        fit = mb.autofit(data, "y", surrogate=source, **args)
        terms = [t for stage in fit.active_stages for t in rhs_terms(stage.spec.rhs)]
        assert main_columns(terms) == {"x", "z"}
        assert not forbidden_hits(terms, [frozenset(("x", "z"))])
        assert not any("ignored" in term for term in terms)
        recipe = fit.refit_recipe()
        assert recipe.metadata["constraints"]["heredity"] == "strong"
        rebuilt = recipe.build(data=data)
        np.testing.assert_allclose(rebuilt.predict(data), fit.predict(data), atol=1e-10)
        assert fit.fidelity()["source"] == ("staged" if source == "none" else "kumo")
        shares = fit.stage_shares()
        assert np.isclose(sum(shares.values()), 1.)
        assert "main" in shares


def test_graph_search_labels_mediators_and_reports_graph_omissions():
    data = _frame().with_columns(m=pl.col("x") + pl.col("ignored"),
                                 g=pl.col("z") + pl.col("ignored"))
    graph = {"directed": [("g", "x"), ("g", "y"), ("x", "m"), ("m", "y"), ("x", "y")]}
    result = mb.graph_search(data, "y", graph=graph, exposure="x", folds=3, mstop=25)
    for fold in result["folds"]:
        assert fold["graph"]["adjustment_sets"] == [["g"]]
        assert {"column": "m", "roles": ["parent", "mediator"]} in fold["graph"]["variables"]
        assert set(fold["assessment_rows"]).isdisjoint(fold["training_rows"])
        assert "ignored" in {x["variable"] for x in fold["links"]}
        assert fold["candidates"][0]["columns"] == ["g", "x"]
    json.dumps(result)


def test_discover_attaches_graph_assessment_and_keeps_the_calibration_partition():
    data = _frame()
    result = mb.discover(data[:160], "y", calibration=data[160:220], newdata=data[220:].drop("y"),
                         graph={"directed": [("x", "y"), ("z", "y")]},
                         graph_options={"folds": 3, "mstop": 20}, max_mstop=40)
    assessment = [i for fold in result.graph_evidence["folds"] for i in fold["assessment_rows"]]
    assert sorted(assessment) == list(range(160))
    assert result.recipe().metadata["graph"]["target"] == "y"


def test_target_free_audit_records_keys_redundancy_and_alternative_group_structure():
    rng = np.random.default_rng(5)
    n = 240
    groups = np.repeat(np.arange(12), 20)
    x = groups + rng.normal(scale=.5, size=n)
    y = groups + rng.normal(scale=.5, size=n)
    data = pl.DataFrame({"id": np.arange(n), "group": groups, "x": x, "y": y, "derived": x*2})
    result = mb.explore_table(data, seed=19)
    assert "id" in result["one_column_keys"]
    assert "group" in result["group_codes"]
    assert "id" in result["time_indexes"]
    pair = next(row for row in result["replicated_associations"] if row["columns"] == ["x", "y"])
    assert min(pair["split_correlations"]) > .9
    assert any(row["column"] == "group" for row in pair["alternative_explanations"])
    assert next(row for row in result["predictability"] if row["column"] == "derived")["skill"] > .9
    json.dumps(result)
