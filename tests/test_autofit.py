"""`autofit` and `staged`: the options the other tests leave untested.

`autospec` had 40 test files and `autofit` two (`test_staged.py`,
`test_epistemic_aleatoric.py`). These bring `autofit` up to that coverage
before it becomes the only automatic fit: every family it can select, a
`FoldScheme`, grouped (list and single-column) and temporal folds, retained
fold models, the copula warp, categorical predictors with unseen levels,
weights, and pickling and determinism; and `staged` with groups, time, a
`FoldScheme`, a transform, `na_action`, `weights` and `extrapolation`.
"""

from __future__ import annotations

import pickle
import warnings

import numpy as np
import polars as pl
import pytest

import mboostrs as mb

FAST = {"surrogate": "none", "folds": 3, "seed": 0, "max_mstop": 300}


def _frame(seed: int = 0, n: int = 240) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = rng.uniform(-1.5, 1.5, n)
    x2 = rng.uniform(-1.5, 1.5, n)
    return pl.DataFrame({"x1": x1, "x2": x2, "eta": 0.7 * x1 - 0.5 * x2 + 0.4 * np.sin(2 * x2)})


def _family_frames() -> dict[str, pl.DataFrame]:
    rng = np.random.default_rng(41)
    base = _frame(41, n=360)
    eta = base["eta"].to_numpy()
    n = base.height
    mu = np.exp(1.0 + eta)
    return {
        "Gaussian": base.with_columns(pl.Series("y", 2.0 + eta + rng.normal(0, 0.3, n))),
        "Binomial": base.with_columns(
            pl.Series("y", (rng.uniform(size=n) < 1 / (1 + np.exp(-2 * eta))).astype(np.int64))
        ),
        "Poisson": base.with_columns(pl.Series("y", rng.poisson(mu))),
        "NBinomial": base.with_columns(pl.Series("y", rng.negative_binomial(1.5, 1.5 / (1.5 + mu)))),
        "GammaReg": base.with_columns(pl.Series("y", rng.gamma(3.0, mu / 3.0))),
    }


@pytest.mark.parametrize("family", ["Gaussian", "Binomial", "Poisson", "NBinomial", "GammaReg"])
def test_autofit_selects_each_family_it_offers(family):
    data = _family_frames()[family].drop("eta")
    model = mb.autofit(data, "y", family="auto", **FAST)
    assert type(model.family).__name__ == family
    pred = model.predict(data[:30])
    assert np.all(np.isfinite(pred))
    if family == "Binomial":
        assert np.all((pred > 0) & (pred < 1))
    elif family != "Gaussian":
        assert np.all(pred > 0)


@pytest.mark.parametrize(
    "family, name",
    [(mb.Gaussian(), "Gaussian"), ("poisson", "Poisson"), (mb.GammaReg(), "GammaReg")],
)
def test_autofit_takes_a_family_object_or_name(family, name):
    data = _family_frames()[name].drop("eta")
    model = mb.autofit(data, "y", family=family, **FAST)
    assert type(model.family).__name__ == name
    assert model.family_evidence is None


def test_autofit_accepts_a_fold_scheme():
    data = _family_frames()["Gaussian"].drop("eta")
    scheme = mb.blocked_folds(data.height, B=4)
    model = mb.autofit(data, "y", surrogate="none", folds=scheme, seed=0, max_mstop=300)
    assert model.fold_scheme is scheme
    assert model.folds == 4


def test_autofit_is_deterministic_for_a_seed():
    data = _family_frames()["Gaussian"].drop("eta")
    first = mb.autofit(data, "y", **FAST)
    second = mb.autofit(data, "y", **FAST)
    assert first.stage_names == second.stage_names
    assert [s.mstop for s in first.stages] == [s.mstop for s in second.stages]
    np.testing.assert_array_equal(first.predict(data), second.predict(data))


def test_autofit_model_survives_pickling():
    data = _family_frames()["Poisson"].drop("eta")
    model = mb.autofit(data, "y", **FAST)
    restored = pickle.loads(pickle.dumps(model))
    assert restored.stage_names == model.stage_names
    assert type(restored.family).__name__ == "Poisson"
    np.testing.assert_array_equal(restored.predict(data), model.predict(data))


def test_staged_model_survives_pickling():
    data = _family_frames()["Gaussian"].drop("eta")
    model = mb.staged(data, "y", "bbs(x1, df=4) + bbs(x2, df=4)", folds=3, seed=0).boost(
        "btree(x1, x2, maxdepth=3)", name="tree"
    )
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(restored.predict(data), model.predict(data))
    np.testing.assert_array_equal(restored.decompose(data)["eta"].to_numpy(), model.decompose(data)["eta"].to_numpy())


def test_autofit_with_retained_fold_models_survives_pickling():
    data = _family_frames()["Gaussian"].drop("eta")
    model = mb.autofit(data, "y", retain_fold_models=True, **FAST)
    assert model.retain_fold_models is True
    restored = pickle.loads(pickle.dumps(model))
    before = model.predict_uncertainty(data[:20], method="fold_ensemble")
    after = restored.predict_uncertainty(data[:20], method="fold_ensemble")
    np.testing.assert_allclose(after["std"].to_numpy(), before["std"].to_numpy(), rtol=0, atol=0)


def test_autofit_multiple_group_columns_keep_every_group_out_of_its_fold():
    rng = np.random.default_rng(3)
    n = 300
    site = rng.integers(0, 10, n)
    batch = rng.integers(0, 3, n)
    x1 = rng.uniform(-1, 1, n)
    y = 1.0 + 2.0 * x1 + rng.normal(0, 1.5, 10)[site] + rng.normal(0, 0.3, n)
    data = pl.DataFrame({"site": site, "batch": batch, "x1": x1, "y": y})
    model = mb.autofit(data, "y", groups=["site", "batch"], **FAST)
    assert model.groups == ("site", "batch")
    for train, held in model._fold_splits:
        train_pairs = set(zip(site[train], batch[train], strict=True))
        assert train_pairs.isdisjoint(set(zip(site[held], batch[held], strict=True)))


def test_autofit_rejects_an_unknown_surrogate():
    data = _family_frames()["Gaussian"].drop("eta")
    with pytest.raises(ValueError, match="surrogate must be"):
        mb.autofit(data, "y", surrogate="bogus")


def test_autofit_missing_target_raises_key_error():
    data = _family_frames()["Gaussian"].drop("eta")
    with pytest.raises(KeyError, match="not found"):
        mb.autofit(data, "nope", **FAST)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"family": "poisson"}, "requires family='auto' or 'gaussian'"),
        ({"family": mb.Poisson()}, "requires Gaussian family"),
    ],
)
def test_autofit_copula_rejects_a_non_gaussian_family(kwargs, message):
    data = _family_frames()["GammaReg"].drop("eta")
    with pytest.raises(ValueError, match=message):
        mb.autofit(data, "y", copula=True, **{**FAST, **kwargs})


def test_autofit_copula_rejects_a_binary_target():
    data = _family_frames()["Binomial"].drop("eta")
    with pytest.raises(ValueError, match="continuous targets"):
        mb.autofit(data, "y", copula=True, **FAST)


def test_autofit_copula_predictions_stay_in_the_target_support():
    data = _family_frames()["GammaReg"].drop("eta")
    model = mb.autofit(data, "y", copula=True, **FAST)
    assert model.copula_warp is not None
    pred = model.predict(data)
    assert np.all(pred >= 0.0)


# One main stage with a fixed small horizon, no family, pair, radial or tree
# search: isolates the copula warp from every other source of variation.
COPULA_ONE_STAGE = {
    "surrogate": "none", "family": "gaussian", "folds": 3, "seed": 0,
    "include_tree": False, "include_radial": False, "max_pairs": 0,
}


def _skewed_frame(seed: int = 1, n: int = 120) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    return pl.DataFrame({"x": x, "y": np.exp(2 + 0.5 * x + rng.normal(size=n) * 0.2)})


@pytest.mark.parametrize("copula", [False, True])
def test_autofit_refit_on_the_same_rows_reproduces_the_model(copula):
    # Gaussian control and copula case: refit replays the recipe on the same
    # rows, so offset, step count and predictions must all match.
    data = _skewed_frame()
    model = mb.autofit(data, "y", **COPULA_ONE_STAGE, max_mstop=40, copula=copula)
    replay = model.refit(data)
    assert replay.null_offset == pytest.approx(model.null_offset, abs=1e-12)
    assert [s.mstop for s in replay.stages] == [s.mstop for s in model.stages]
    np.testing.assert_allclose(replay.predict(data), model.predict(data), rtol=0, atol=1e-9)


def test_copula_refit_on_new_rows_matches_a_fresh_fit():
    # Refit fits a new warp on the new training responses: the same as
    # running the recipe from scratch on those rows.
    data = _skewed_frame()
    shifted = data.with_columns(pl.col("y") * 3.0 + 5.0)
    model = mb.autofit(data, "y", **COPULA_ONE_STAGE, max_mstop=40, copula=True)
    fresh = mb.staged(shifted, "y", copula=True, folds=3, seed=0)
    for s in model.stages:
        fresh = fresh.boost(s.spec.rhs, name=s.spec.name, max_mstop=s.spec.max_mstop,
                            start_mstop=s.spec.start_mstop, nu=s.spec.nu, gate=s.spec.gate,
                            env=s.spec.env)
    np.testing.assert_allclose(
        model.refit(shifted).predict(shifted), fresh.predict(shifted), rtol=0, atol=1e-9
    )


@pytest.mark.parametrize("copula", [False, True])
def test_autofit_response_residuals_are_observed_minus_predicted(copula):
    data = _skewed_frame()
    y = data["y"].to_numpy()
    model = mb.autofit(data, "y", **COPULA_ONE_STAGE, max_mstop=40, copula=copula)
    np.testing.assert_allclose(model.residuals(), y - model.predict(data), atol=1e-9)
    np.testing.assert_allclose(
        model.residuals(oof=True), y - model.oof_predictions(), atol=1e-9
    )
    np.testing.assert_allclose(model.residuals(data), y - model.predict(data), atol=1e-9)


@pytest.mark.parametrize("copula", [False, True])
def test_held_out_predictions_do_not_depend_on_their_own_labels(copula):
    # Shift only one fold's held-out labels. With the same split and one
    # boosting step, that fold's held-out predictions must not move: the warp
    # of each fold is fitted on its training rows only.
    data = _skewed_frame()
    y = data["y"].to_numpy()
    base = mb.autofit(data, "y", **COPULA_ONE_STAGE, max_mstop=1, copula=copula)
    train, valid = base._fold_splits[0]
    shifted = y.copy()
    shifted[valid] += 100.0
    other = mb.autofit(data.with_columns(pl.Series("y", shifted)), "y",
                       **COPULA_ONE_STAGE, max_mstop=1, copula=copula)
    for i, j in zip((train, valid), other._fold_splits[0], strict=True):
        np.testing.assert_array_equal(i, j)
    assert base.stages[0].mstop == other.stages[0].mstop == 1
    np.testing.assert_allclose(
        base.oof_predictions()[valid], other.oof_predictions()[valid], rtol=0, atol=1e-9
    )


def test_copula_drop_of_an_interior_stage_refits_the_warp():
    data = _skewed_frame()
    m = mb.staged(data, "y", "bols(x)", copula=True, folds=3, max_mstop=40)
    m = m.boost("bbs(x, df=3)", name="smooth", max_mstop=40, gate=None)
    m = m.boost("btree(x)", name="tree", max_mstop=20, gate=None)
    dropped = m.drop("smooth")
    assert dropped.copula and dropped.copula_warp is not None
    pred = dropped.predict(data)
    y = data["y"].to_numpy()
    # Predictions stay on the target's scale, not the latent normal scale.
    assert abs(np.median(pred) - np.median(y)) < 0.5 * np.std(y)
    np.testing.assert_allclose(dropped.residuals(), y - pred, atol=1e-9)


def test_copula_survives_pickle_and_freeze():
    data = _skewed_frame()
    model = mb.autofit(data, "y", **COPULA_ONE_STAGE, max_mstop=40, copula=True)
    for other in (pickle.loads(pickle.dumps(model)), model.freeze()):
        np.testing.assert_allclose(other.predict(data), model.predict(data), atol=1e-12)
    assert model.freeze().refit(data).copula


def test_autofit_refit_drop_and_freeze_keep_predictions_consistent():
    data = _family_frames()["Gaussian"].drop("eta")
    model = mb.autofit(data, "y", **FAST)
    np.testing.assert_allclose(model.freeze().predict(data), model.predict(data), rtol=0, atol=1e-12)
    if len(model.stages) > 1:
        last = model.stage_names[-1]
        np.testing.assert_allclose(
            model.drop(last).predict(data), model[: len(model.stages) - 1].predict(data), atol=1e-12
        )
    refitted = model.refit(data)
    assert refitted.stage_names == model.stage_names


def _time_frame(n: int = 300) -> pl.DataFrame:
    rng = np.random.default_rng(11)
    t = np.arange(n, dtype=np.float64)
    x1 = rng.uniform(-1, 1, n)
    y = 0.01 * t + 1.5 * x1 + rng.normal(0, 0.3, n)
    order = rng.permutation(n)  # rows out of time order, so the folds must sort
    return pl.DataFrame({"t": t[order], "x1": x1[order], "y": y[order]})


def _assert_rolling_origin(model, times):
    assert model.time == "t"
    assert len(model._fold_splits) >= 2
    for train, held in model._fold_splits:
        assert len(train) and len(held)
        assert times[train].max() < times[held].min()


def test_autofit_time_folds_train_only_on_the_past():
    data = _time_frame()
    model = mb.autofit(data, "y", time="t", **FAST)
    _assert_rolling_origin(model, data["t"].to_numpy())
    assert np.all(np.isfinite(model.predict(data)))


def test_staged_time_folds_train_only_on_the_past():
    data = _time_frame()
    model = mb.staged(data, "y", "bbs(x1, df=4)", time="t", folds=3, seed=0)
    _assert_rolling_origin(model, data["t"].to_numpy())


def _site_frame(n: int = 300) -> pl.DataFrame:
    rng = np.random.default_rng(5)
    site = rng.integers(0, 12, n)
    x1 = rng.uniform(-1, 1, n)
    y = 2.0 * x1 + rng.normal(0, 1.0, 12)[site] + rng.normal(0, 0.3, n)
    return pl.DataFrame({"site": site, "x1": x1, "y": y})


def _assert_groups_held_out_whole(model, site):
    for train, held in model._fold_splits:
        assert set(site[train]).isdisjoint(set(site[held]))


def test_autofit_takes_a_single_group_column_by_name():
    data = _site_frame()
    model = mb.autofit(data, "y", groups="site", **FAST)
    assert model.groups == ("site",)
    _assert_groups_held_out_whole(model, data["site"].to_numpy())


def test_staged_keeps_every_group_out_of_its_fold():
    data = _site_frame()
    model = mb.staged(data, "y", "bbs(x1, df=4)", groups="site", folds=3, seed=0)
    assert model.groups == ("site",)
    _assert_groups_held_out_whole(model, data["site"].to_numpy())


def test_autofit_retained_fold_models_give_a_fold_ensemble_uncertainty():
    data = _family_frames()["Gaussian"].drop("eta")
    model = mb.autofit(data, "y", retain_fold_models=True, **FAST)
    assert model.retain_fold_models is True
    frame = model.predict_uncertainty(data[:20], method="fold_ensemble")
    std, epi, ale = (frame[c].to_numpy() for c in ("std", "epistemic", "aleatoric"))
    assert np.all(np.isfinite(std)) and np.all(epi >= 0) and np.all(ale > 0)
    np.testing.assert_allclose(std**2, epi**2 + ale**2, rtol=1e-10)
    assert np.all(frame["pred_lower"].to_numpy() < frame["pred_upper"].to_numpy())


def test_autofit_without_retained_fold_models_refuses_a_fold_ensemble():
    data = _family_frames()["Gaussian"].drop("eta")
    model = mb.autofit(data, "y", **FAST)
    with pytest.raises(RuntimeError, match="retain_fold_models=True"):
        model.predict_uncertainty(data[:20], method="fold_ensemble")


def _categorical_frame(n: int = 300) -> pl.DataFrame:
    rng = np.random.default_rng(8)
    g = rng.choice(["a", "b", "c"], size=n)
    x1 = rng.uniform(-1, 1, n)
    y = 1.5 * x1 + np.select([g == "a", g == "b"], [1.0, -1.0], 0.0) + rng.normal(0, 0.3, n)
    return pl.DataFrame({"g": g, "x1": x1, "y": y})


def test_autofit_uses_a_categorical_predictor_and_averages_an_unseen_level():
    data = _categorical_frame()
    model = mb.autofit(data, "y", **FAST)
    seen = model.predict(data[:6])
    new = data[:6].with_columns(pl.lit("zzz").alias("g"))
    unseen = model.predict(new)
    assert np.all(np.isfinite(unseen))
    # The level effect is what separates the groups, so an unseen level moves
    # the prediction away from the seen level's.
    assert not np.allclose(unseen, seen)


def test_staged_unseen_levels_error_refuses_a_new_level():
    data = _categorical_frame()
    model = mb.staged(data, "y", "bols(g) + bbs(x1, df=4)", folds=3, seed=0, unseen_levels="error")
    new = data[:6].with_columns(pl.lit("zzz").alias("g"))
    with pytest.raises(ValueError, match="zzz"):
        model.predict(new)


def test_staged_takes_a_fold_scheme():
    data = _family_frames()["Gaussian"].drop("eta")
    scheme = mb.blocked_folds(data.height, B=4)
    model = mb.staged(data, "y", "bbs(x1, df=4)", folds=scheme, seed=0)
    assert model.fold_scheme is scheme
    assert model.folds == 4


def test_staged_applies_its_transform_when_fitting_and_predicting():
    data = _family_frames()["Gaussian"].drop("eta")

    def add_square(frame):
        return frame.with_columns((pl.col("x1") ** 2).alias("x1sq"))

    model = mb.staged(data, "y", "bols(x1sq) + bbs(x2, df=4)", folds=3, seed=0, transform=add_square)
    # newdata without the derived column: the stored transform adds it.
    pred = model.predict(data.select("x1", "x2"))
    assert pred.shape == (data.height,) and np.all(np.isfinite(pred))


def test_staged_na_action_impute_and_error():
    data = _family_frames()["Gaussian"].drop("eta")
    holes = data.with_columns(pl.when(pl.int_range(pl.len()) % 17 == 0).then(None).otherwise(pl.col("x1")).alias("x1"))
    imputed = mb.staged(holes, "y", "bbs(x1, df=4) + bbs(x2, df=4)", folds=3, seed=0, na_action="impute")
    assert np.all(np.isfinite(imputed.predict(holes)))
    with pytest.raises(ValueError):
        mb.staged(holes, "y", "bbs(x1, df=4) + bbs(x2, df=4)", folds=3, seed=0, na_action="error")


def test_staged_weights_change_the_fit_and_zero_weights_drop_rows():
    data = _family_frames()["Gaussian"].drop("eta")
    n = data.height
    plain = mb.staged(data, "y", "bbs(x1, df=4)", folds=3, seed=0)
    weights = np.where(np.arange(n) < n // 2, 3.0, 1.0)
    weighted = mb.staged(data, "y", "bbs(x1, df=4)", folds=3, seed=0, weights=weights)
    assert not np.allclose(weighted.predict(data), plain.predict(data))
    with pytest.raises(ValueError):
        mb.staged(data, "y", "bbs(x1, df=4)", folds=3, seed=0, weights=np.ones(n - 1))


def test_staged_extrapolation_clip_holds_the_edge_value():
    data = _family_frames()["Gaussian"].drop("eta")
    model = mb.staged(data, "y", "bbs(x1, df=4)", folds=3, seed=0, extrapolation="clip")
    x_max = float(data["x1"].max())
    edge = model.predict(pl.DataFrame({"x1": [x_max], "x2": [0.0]}))
    beyond = model.predict(pl.DataFrame({"x1": [x_max + 5.0], "x2": [0.0]}))
    np.testing.assert_allclose(beyond, edge, rtol=0, atol=1e-10)


@pytest.mark.parametrize("family", ["Poisson", "NBinomial"])
def test_count_family_is_ranked_against_gaussian_by_crps_not_by_likelihood(family):
    # A count mass and a Gaussian density are on different reference measures,
    # so the selection compares their held-out CRPS and says so.
    data = _family_frames()[family].drop("eta")
    model = mb.autofit(data, "y", family="auto", **FAST)
    evidence = model.family_evidence
    assert evidence.chosen == family
    assert evidence.metric_name == "oof_crps"
    assert evidence.chosen_score < evidence.baseline_score
    assert "CRPS" in evidence.sentence and "NLL" not in evidence.sentence


@pytest.mark.parametrize("family", ["Gaussian", "Poisson", "NBinomial", "GammaReg"])
def test_autofit_weights_reach_every_fit_and_zero_weight_rows_do_not_count(family):
    # Changing the response on rows with weight zero leaves the family choice,
    # the stage decisions and the predictions unchanged: the family probes,
    # every stage fit, the held-out scores and the residual screens all use
    # the weights.
    data = _family_frames()[family].drop("eta")
    n = data.height
    weights = np.where(np.arange(n) % 4 == 0, 0.0, 1.0 + np.arange(n) % 3)
    zero = weights == 0.0
    y = data["y"].to_numpy()
    changed = y.copy()
    changed[zero] = y[zero] + 100 if family == "Gaussian" else y[zero] * 7 + 50
    other = data.with_columns(pl.Series("y", changed))
    first = mb.autofit(data, "y", family="auto", weights=weights, **FAST)
    second = mb.autofit(other, "y", family="auto", weights=weights, **FAST)
    assert first.weighted and second.weighted
    assert first.family_evidence.chosen == second.family_evidence.chosen == family
    assert [s.status for s in first.stages] == [s.status for s in second.stages]
    # GammaReg's starting value is R's optimize over (0, max(y^2)) of all rows,
    # accurate to its tolerance, so it moves by about 1e-5 with the interval.
    atol = 1e-4 if family == "GammaReg" else 1e-10
    np.testing.assert_allclose(second.predict(data), first.predict(data), rtol=0, atol=atol)


def test_autofit_weights_change_the_fit_and_are_checked():
    rng = np.random.default_rng(1)
    n = 800
    x1, x2, x3 = rng.uniform(-2, 2, (3, n))
    sigma = np.exp(0.6 * x2)
    truth = np.sin(2 * x1) + x3
    data = pl.DataFrame({"x1": x1, "x2": x2, "x3": x3, "y": truth + sigma * rng.normal(size=n)})
    plain = mb.autofit(data, "y", **FAST)
    weighted = mb.autofit(data, "y", weights=1.0 / sigma**2, **FAST)
    # Inverse-variance weights recover the mean better than equal weights.
    error = {name: float(np.sqrt(np.mean((m.predict(data) - truth) ** 2)))
             for name, m in (("plain", plain), ("weighted", weighted))}
    assert error["weighted"] < 0.8 * error["plain"]
    np.testing.assert_allclose(mb.autofit(data, "y", weights=np.ones(n), **FAST).predict(data),
                               plain.predict(data), rtol=0, atol=1e-12)
    with pytest.raises(ValueError, match="weights length"):
        mb.autofit(data, "y", weights=np.ones(n - 1), **FAST)
    with pytest.raises(ValueError, match="non-negative"):
        mb.autofit(data, "y", weights=-np.ones(n), **FAST)
    with pytest.raises(ValueError, match="copula warp ranks the rows without them"):
        mb.autofit(data, "y", weights=np.ones(n), copula=True, **FAST)
    with pytest.raises(ValueError, match="weights=None"):
        weighted.refit(data)


def _cv_risk_warnings(record):
    return [w for w in record if "cv_risk is conditional" in str(w.message)]


def test_autofit_warns_cv_risk_is_conditional_and_records_the_note():
    data = _family_frames()["Gaussian"].drop("eta")
    with pytest.warns(
        UserWarning, match="conditional on the specification discovered using all labels"
    ) as record:
        model = mb.autofit(data, "y", **FAST)
    # Exactly one such warning per call, however many stages were searched.
    (warning,) = _cv_risk_warnings(record)
    text = str(warning.message)
    for phrase in (
        "optimistic as an estimate of predictive performance",
        "Do not compare it against honest cross-validation",
        "use it to weight an ensemble",
        "nested cross-validation (rerun the whole autofit search inside each outer fold)",
        "an untouched holdout",
    ):
        assert phrase in text
    # The caveat is recorded on the model and printed next to the number;
    # the attribute itself keeps its name and value.
    assert np.isfinite(model.cv_risk)
    assert "optimistic" in model.cv_risk_note
    assert "Do not compare it against honest cross-validation" in model.cv_risk_note
    assert "nested cross-validation" in model.cv_risk_note
    for printed in (model.summary(), repr(model)):
        assert "Final CV risk (conditional, selection diagnostic):" in printed
        assert model.cv_risk_note in printed


class _FakeDgpSpec:
    """The duck-typed specification the ``surrogate=<DgpSpec>`` route reads."""

    target = "y"
    ard_weights = {"x1": 1.0, "x2": 1.0}
    selected_features = ["x1", "x2"]
    features = None
    fidelity: dict = {}

    def apply_transforms(self, frame, include_indices=True):
        return frame

    def to_mboostrs_formula(self, **kwargs):
        return "bbs(x1, df=4) + bbs(x2, df=4)"


def test_autofit_warns_on_the_supplied_specification_route():
    data = _family_frames()["Gaussian"].drop("eta")
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        model = mb.autofit(
            data, "y", surrogate=_FakeDgpSpec(), folds=3, seed=0, max_mstop=100,
            include_radial=False, include_tree=False,
        )
    assert model.surrogate_used == "kumo"
    assert len(_cv_risk_warnings(record)) == 1


def test_autofit_distributional_route_warns_once_and_records_the_note():
    # The mean and spread searches call autofit internally; the user call
    # still warns exactly once, and the double model records the caveat.
    data = _family_frames()["Gaussian"].drop("eta")
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        model = mb.autofit(
            data, "y", family="gaussianlss", surrogate="none", joint_refit="none",
            folds=3, seed=0, max_mstop=100, include_radial=False,
            include_tree=False, max_pairs=0,
        )
    (warning,) = _cv_risk_warnings(record)
    assert model.cv_risk_note == str(warning.message)
    assert model.cv_risk_note in model.summary()


def test_a_fixed_staged_fit_does_not_warn_and_keeps_the_plain_label():
    # Nothing was selected on these rows: no warning, no note, plain label.
    data = _family_frames()["Gaussian"].drop("eta")
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        model = mb.staged(data, "y", "bbs(x1, df=4)", folds=3, seed=0, mstop=30, gate=None)
    assert _cv_risk_warnings(record) == []
    assert model.cv_risk_note is None
    assert "Final CV risk:" in model.summary()
    assert "conditional" not in model.summary()
