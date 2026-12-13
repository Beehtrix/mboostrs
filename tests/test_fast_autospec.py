"""Tests for the unified fast `autospec(..., search='fast')` pipeline."""

from __future__ import annotations

import numpy as np
import polars as pl

import mboostrs as mb


def _make_additive(n: int = 800, p: int = 15, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    y = 2.0 * X[:, 0] + np.sin(2.0 * X[:, 1]) + 0.5 * X[:, 2] ** 2 + rng.normal(scale=0.5, size=n)
    return pl.DataFrame({f"x{i}": X[:, i] for i in range(p)} | {"y": y})


def _make_xor(n: int = 1000, p: int = 12, seed: int = 1) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    y = 2.0 * X[:, 0] * X[:, 1] + rng.normal(scale=0.5, size=n)
    return pl.DataFrame({f"x{i}": X[:, i] for i in range(p)} | {"y": y})


def _make_null(n: int = 600, p: int = 12, seed: int = 2) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    y = rng.normal(size=n)
    return pl.DataFrame({f"x{i}": X[:, i] for i in range(p)} | {"y": y})


def _make_heteroscedastic(n: int = 1000, p: int = 12, *, product: bool = False, seed: int = 3) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    scale = np.exp(0.65 * X[:, 2] * X[:, 3]) if product else np.exp(0.65 * X[:, 2])
    y = 1.5 * X[:, 0] + np.sin(X[:, 1]) + rng.normal(scale=scale, size=n)
    return pl.DataFrame({f"x{i}": X[:, i] for i in range(p)} | {"y": y})


def test_predict_offset_multicolumn_btree():
    rng = np.random.default_rng(12)
    n = 300
    X = rng.normal(size=(n, 5))
    off = 0.5 * X[:, 0]
    y = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-(off + X[:, 1] * X[:, 2])))).astype(float)
    df = pl.DataFrame({f"x{i}": X[:, i] for i in range(5)} | {"y": y})
    tr, te = df[:240], df[240:]
    m = mb.gamboost(
        "y ~ btree(x0, x1, x2, x3, x4, maxdepth=3, split_method='histogram', newton_leaf=True)",
        data=tr, family=mb.Binomial(), offset=off[:240], control=mb.boost_control(20, 0.1),
    )
    probs = np.asarray(m.predict(newdata=te.drop("y"), type="response", offset=off[240:]), dtype=float)
    assert probs.shape == (60,)
    assert np.all((probs > 0.0) & (probs < 1.0))


def _make_separable_binary(n: int = 800, seed: int = 21) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    y = (2.0 * X[:, 0] - X[:, 1] > 0).astype(float)
    return pl.DataFrame({f"x{i}": X[:, i] for i in range(4)} | {"y": y})


