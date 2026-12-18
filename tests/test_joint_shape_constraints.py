"""Joint named shapes use exactly the stacked constraint matrix."""
from __future__ import annotations

import numpy as np
import polars as pl

import mboostrs as mb


def _inputs():
    rng = np.random.default_rng(5)
    x = np.linspace(0., 3., 170)
    z = rng.normal(size=len(x))
    y = np.log1p(x) + z * .05 + (.1 + .04*x) * rng.normal(size=len(x))
    d = np.diff(np.eye(12), axis=0)
    return pl.DataFrame(dict(x=x,z=z,y=y)), np.vstack([d, -np.diff(d,axis=0)])


def test_joint_constraint_matches_explicit_matrix_scalar_lss_and_save_load(tmp_path):
    data, matrix = _inputs()
    named = 'y ~ bmono(x, knots=8, constraint="increasing_concave")'
    manual = "y ~ bconstrained(x, knots=8, C=shape)"
    control = mb.boost_control(45,.12)
    a = mb.gamboost(named, data, control=control)
    b = mb.gamboost(manual, data, control=control, env=dict(shape=matrix))
    np.testing.assert_allclose(a.predict(data), b.predict(data), atol=1e-10)
    np.testing.assert_allclose(a[:20].predict(data), b[:20].predict(data), atol=1e-10)
    path = tmp_path / "named.json"
    mb.save_model(a, path)
    np.testing.assert_allclose(mb.load_model(path).predict(data), a.predict(data), atol=1e-10)
    roots = []
    for formula, env in ((named, {}), (manual, dict(shape=matrix))):
        model = mb.gamboostLSS({"mu":formula,"sigma":"y ~ bols(z)"}, data,
                               family=mb.GaussianLSS(), control=control, env=env)
        roots.append(model)
    for steps in (20, 45):
        for parameter in ("mu","sigma"):
            np.testing.assert_allclose(
                roots[0].update(mstop=steps).predict(data,parameter=parameter,type="response"),
                roots[1].update(mstop=steps).predict(data,parameter=parameter,type="response"), atol=1e-10)
    distribution = tmp_path / "named_lss.json"
    mb.save_model(roots[0], distribution)
    recovered = mb.load_model(distribution)
    np.testing.assert_allclose(recovered.predict(data, parameter="mu", type="response"),
                               roots[0].predict(data, parameter="mu", type="response"))


def test_distributional_declaration_scores_both_fits_and_same_ale_support():
    data, _ = _inputs()
    fit = mb.gamboostLSS({"mu":'y ~ bmono(x, knots=8, constraint="increasing_concave")',
                         "sigma":"y ~ bols(z)"}, data, family=mb.GaussianLSS(), mstop=55)
    check, = mb.check_declarations(fit, data, folds=3, bins=6, contrast=(.5,2.))
    assert check.evidence["parameter"] == "mu"
    assert check.evidence["enforcement"] == "exact"
    assert check.evidence["endpoints"] == [.5,2.]
    assert len(check.evidence["fold_scores"]) == 3
    assert all(row["restricted"]["coverage"] is not None for row in check.evidence["fold_scores"])
    assert check.evidence["prediction_tradeoff"] in {"costly","inexpensive","unresolved"}
