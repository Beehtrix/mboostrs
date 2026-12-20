"""Issue #141: a Poisson gam reports its Pearson dispersion and says when the
model-based uncertainty is too small."""

import warnings

import numpy as np
import polars as pl
import pytest

import mboostrs as mb


def _gravity(seed=3, n=1560, overdispersed=True):
    rng = np.random.default_rng(seed)
    ldist = rng.normal(7.5, 1.0, n)
    lang = (rng.random(n) < 0.25).astype(float)
    mu = np.exp(1.4 - 1.0 * (ldist - 7.5) + 0.5 * lang)
    if overdispersed:
        sigma = 0.25 + 1.0 / (1 + np.exp(-(ldist - 7.5)))
        mu = mu * np.exp(sigma * rng.normal(size=n) - sigma ** 2 / 2)
    y = rng.poisson(mu)
    return pl.DataFrame({"y": y, "ldist_c": ldist - 7.5, "lang": lang})


def _fit(data, **kw):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = mb.gam("y ~ bols(ldist_c) + bols(lang)", data, family=mb.Poisson(), **kw)
    return fit, [str(w.message) for w in caught if "Pearson dispersion" in str(w.message)]


def test_overdispersed_counts_are_reported_and_warned():
    data = _gravity()
    fit, messages = _fit(data)
    y = data["y"].to_numpy()
    mu = np.asarray(fit.predict(data, type="response"), dtype=float)
    expected = np.sum((y - mu) ** 2 / mu) / (y.size - 3)
    assert fit.dispersion == pytest.approx(expected, rel=1e-6)
    assert fit.dispersion > 3
    assert len(messages) == 1 and "too small" in messages[0]
    text = str(fit.summary())
    assert "Pearson dispersion" in text and "too small" in text


def test_poisson_counts_stay_quiet():
    fit, messages = _fit(_gravity(overdispersed=False))
    assert fit.dispersion == pytest.approx(1.0, abs=0.15)
    assert messages == []
    assert "too small" not in str(fit.summary())


def test_offset_enters_the_dispersion():
    data = _gravity(overdispersed=False)
    exposure = np.random.default_rng(1).uniform(1, 10, data.height)
    data = data.with_columns(pl.Series("y", np.random.default_rng(2).poisson(
        exposure * np.exp(0.2 - data["ldist_c"].to_numpy()))))
    fit, messages = _fit(data, offset=np.log(exposure))
    assert fit.dispersion == pytest.approx(1.0, abs=0.15)
    assert messages == []


def test_other_families_have_no_dispersion():
    rng = np.random.default_rng(0)
    data = pl.DataFrame({"x": rng.normal(size=300), "y": rng.normal(size=300)})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = mb.gam("y ~ bols(x)", data)
    assert fit.dispersion is None
