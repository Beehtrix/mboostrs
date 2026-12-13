"""An `autofit` model survives `pickle`.

`autofit` used to keep the transform it replays on new data (column renaming,
string time parsing, categorical levels) as functions defined inside itself,
which pickle cannot store, so ``pickle.dumps(model)`` raised AttributeError.
The transforms are now module-level classes. Each test fits, round-trips the
model and checks the restored one predicts the same on the raw frame.
"""

import pickle

import numpy as np
import polars as pl
import pytest

import mboostrs as mb

FAST = {"surrogate": "none", "folds": 3, "seed": 0, "max_mstop": 300}


def _frame(seed=0, n=240):
    rng = np.random.default_rng(seed)
    x1 = rng.uniform(-1.5, 1.5, n)
    x2 = rng.uniform(-1.5, 1.5, n)
    eta = 0.7 * x1 - 0.5 * x2 + 0.4 * np.sin(2 * x2)
    return pl.DataFrame({"x1": x1, "x2": x2, "y": eta + rng.normal(0, 0.4, n)}), rng, eta


def _round_trip(model, data):
    restored = pickle.loads(pickle.dumps(model))
    assert restored.stage_names == model.stage_names
    np.testing.assert_array_equal(restored.predict(data), model.predict(data))
    return restored


def test_a_gaussian_autofit_round_trips():
    data, _, _ = _frame()
    _round_trip(mb.autofit(data, "y", **FAST), data)


def test_a_poisson_autofit_round_trips():
    data, rng, eta = _frame()
    data = data.with_columns(pl.Series("y", rng.poisson(np.exp(0.3 + 0.5 * eta))))
    model = mb.autofit(data, "y", family="auto", **FAST)
    restored = _round_trip(model, data)
    assert type(restored.family).__name__ == type(model.family).__name__


def test_renamed_columns_are_renamed_again_after_loading():
    data, _, _ = _frame()
    raw = data.rename({"x1": "first x", "x2": "x-2"})
    model = mb.autofit(raw, "y", **FAST)
    _round_trip(model, raw)


def test_a_string_time_column_is_parsed_again_after_loading():
    data, _, _ = _frame()
    days = np.datetime64("2024-01-01") + np.arange(data.height)
    raw = data.with_columns(pl.Series("when", days.astype(str)))
    model = mb.autofit(raw, "y", time="when", **FAST)
    _round_trip(model, raw)


def test_categorical_levels_are_cast_again_after_loading():
    data, rng, _ = _frame()
    grade = rng.choice(["a", "b", "c"], data.height)
    raw = data.with_columns(
        pl.Series("grade", grade),
        (pl.col("y") + pl.Series(np.where(grade == "b", 0.8, 0.0))).alias("y"),
    )
    model = mb.autofit(raw, "y", **FAST)
    _round_trip(model, raw)
    unseen = raw[:5].with_columns(pl.lit(None, dtype=pl.Utf8).alias("grade"))
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(restored.predict(unseen), model.predict(unseen))


@pytest.mark.parametrize("method", ["fold_ensemble"])
def test_retained_fold_models_round_trip(method):
    data, _, _ = _frame()
    model = mb.autofit(data, "y", retain_fold_models=True, **FAST)
    restored = pickle.loads(pickle.dumps(model))
    before = model.predict_uncertainty(data[:20], method=method)
    after = restored.predict_uncertainty(data[:20], method=method)
    np.testing.assert_array_equal(after["std"].to_numpy(), before["std"].to_numpy())
