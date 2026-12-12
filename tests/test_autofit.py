"""`autofit` and `staged`: the options the other tests leave untested.

`autospec` had 40 test files and `autofit` two (`test_staged.py`,
`test_epistemic_aleatoric.py`). The refactoring plan (REFACTORING.md, Phase
0) brings `autofit` up to that coverage before it becomes the only automatic
fit: every family it can select, a `FoldScheme`, grouped and temporal folds,
retained fold models, the copula warp, pickling and determinism.
"""

from __future__ import annotations

import pickle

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


# autofit keeps its column-renaming transform as a closure, which pickle cannot
# store. Fixed in its own pull request, which removes this mark.
AUTOFIT_PICKLE_BUG = pytest.mark.xfail(
    raises=AttributeError, strict=True, reason="autofit's transform is a local closure"
)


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


@AUTOFIT_PICKLE_BUG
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


@AUTOFIT_PICKLE_BUG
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
