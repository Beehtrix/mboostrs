"""Issue #111: digest() takes what gam() and gamlss() return, and a bare
two-valued column in a gam formula is a linear term, not a smooth."""

import warnings

import numpy as np
import polars as pl
import pytest

import mboostrs as mb


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(4)
    n = 400
    return pl.DataFrame({
        "y": rng.normal(size=n), "x": rng.normal(size=n), "z": rng.normal(size=n),
        "flag": rng.binomial(1, 0.4, n), "level": rng.choice([1.0, 2.0, 3.0], n),
    })


def _quiet(fn):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn()


FITS = {
    "glmboost": lambda d: mb.glmboost("y ~ x + z", d),
    "gamboost": lambda d: mb.gamboost("y ~ bbs(x) + bols(z)", d),
    "gam": lambda d: mb.gam("y ~ bbs(x) + bols(z)", d),
    "gam_refit": lambda d: mb.gam_refit(mb.gamboost("y ~ bbs(x) + bols(z)", d)),
    "gamlss": lambda d: mb.gamlss({"mu": "y ~ bbs(x)", "sigma": "y ~ bols(z)"}, d,
                                  family=mb.GaussianLSS()),
    "autofit": lambda d: mb.autofit(d, "y"),
}


@pytest.mark.parametrize("verb", sorted(FITS))
def test_digest_accepts_what_each_fitting_verb_returns(verb, data):
    fit = _quiet(lambda: FITS[verb](data))
    card = mb.digest(fit)
    assert isinstance(card, str) and card.strip()
    assert card == mb.digest(fit)


def test_gam_digest_names_terms_with_edf_and_p(data):
    fit = _quiet(lambda: mb.gam("y ~ bbs(x) + bols(z)", data))
    card = mb.digest(fit)
    assert "[mboostrs GamRefit] family=Gaussian" in card
    assert "bbs(x)(edf=" in card and "bols(z)(edf=" in card and "p=" in card


def test_bare_two_valued_column_is_linear(data):
    fit = _quiet(lambda: mb.gam("y ~ flag + bbs(x)", data))
    assert fit.terms == ("bols(flag)", "bbs(x)")


def test_bare_binary_binomial_treatment_is_linear():
    rng = np.random.default_rng(2)
    n = 2000
    arm = rng.integers(0, 2, n)
    day = rng.integers(0, 30, n).astype(float)
    converted = rng.binomial(1, 1 / (1 + np.exp(-(-1 + 0.3 * arm))))
    frame = pl.DataFrame({"converted": converted, "arm": arm, "day": day})
    fit = _quiet(lambda: mb.gam("converted ~ arm + day", frame, family="binomial"))
    assert fit.terms == ("bols(arm)", "bbs(day)")
    assert fit.edf["bols(arm)"] == pytest.approx(1.0, abs=1e-6)


def test_bare_numeric_with_more_values_stays_a_smooth(data):
    fit = _quiet(lambda: mb.gam("y ~ level + x", data))
    assert fit.terms == ("bbs(level)", "bbs(x)")
