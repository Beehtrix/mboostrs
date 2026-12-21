"""Regression tests for early target validation in autofit() and staged() (#230)."""

import numpy as np
import pandas as pd
import polars as pl
import pytest

import mboostrs as mb


def test_autofit_rejects_nan_target_with_actionable_message():
    rng = np.random.default_rng(7)
    x = rng.normal(size=200)
    mask = rng.random(200) < 0.08
    x[mask] = np.nan
    y = np.exp(4.5 + 0.3 * x + rng.normal(0, 0.25, size=200))
    n_bad = int(mask.sum())
    df = pd.DataFrame({"x": x, "y": y})

    with pytest.raises(ValueError, match=rf"target column 'y' contains {n_bad} missing/non-finite.*200 rows"):
        mb.autofit(df, "y", surrogate="none", seed=0)


def test_autofit_rejects_inf_target():
    df = pl.DataFrame({
        "x": np.linspace(0.0, 1.0, 40),
        "y": [float("inf") if i == 3 else (float("-inf") if i == 11 else float(i)) for i in range(40)],
    })
    with pytest.raises(ValueError, match=r"target column 'y' contains 2 missing/non-finite.*40 rows"):
        mb.autofit(df, "y", surrogate="none", seed=0)


def test_autofit_rejects_null_int_and_string_targets():
    df_int = pl.DataFrame({
        "x": list(range(30)),
        "y": [None if i in (0, 5) else i % 2 for i in range(30)],
    })
    with pytest.raises(ValueError, match=r"target column 'y' contains 2 missing/non-finite.*30 rows"):
        mb.autofit(df_int, "y", surrogate="none", seed=0)

    df_str = pl.DataFrame({
        "x": list(range(30)),
        "y": [None if i == 4 else ("pos" if i % 2 else "neg") for i in range(30)],
    })
    with pytest.raises(ValueError, match=r"target column 'y' contains 1 missing/non-finite.*30 rows"):
        mb.autofit(df_str, "y", surrogate="none", seed=0)


def test_staged_rejects_nan_target():
    df = pl.DataFrame({
        "x": np.linspace(0.0, 1.0, 30),
        "y": [float("nan") if i == 2 else float(i) for i in range(30)],
    })
    with pytest.raises(ValueError, match=r"staged\(\): target column 'y' contains 1 missing/non-finite.*30 rows"):
        mb.staged(df, "y", "y ~ bols(x)")


def test_autofit_allows_nan_feature_with_finite_target():
    rng = np.random.default_rng(7)
    x_true = rng.normal(size=120)
    x = x_true.copy()
    x[rng.random(120) < 0.08] = np.nan
    y = 2.0 + 1.5 * x_true + rng.normal(0, 0.2, size=120)
    df = pd.DataFrame({"x": x, "y": y})
    model = mb.autofit(df, "y", surrogate="none", seed=0, folds=3, max_mstop=100)
    assert np.all(np.isfinite(model.predict(df)))
