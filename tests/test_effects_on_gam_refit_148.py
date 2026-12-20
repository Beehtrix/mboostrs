"""Issue #148: the prediction-effect functions accept the GamRefit that gam()
returns instead of failing on an mstop= argument it does not take."""

import warnings

import numpy as np
import polars as pl
import pytest

import mboostrs as mb


@pytest.fixture(scope="module")
def trial():
    # Conditional odds ratio 2 in both strata; the marginal risk difference is
    # about +0.108.
    rng = np.random.default_rng(2402)
    n = 20000
    high = rng.integers(0, 2, n)
    treat = rng.integers(0, 2, n)
    base = np.where(high, 0.40, 0.05)
    odds = base / (1 - base) * np.where(treat, 2.0, 1.0)
    event = (rng.random(n) < odds / (1 + odds)).astype(int)
    data = pl.DataFrame({"treat": treat, "high": high, "event": event,
                         "dose": rng.uniform(1, 5, n)})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = mb.gam("event ~ bols(treat) + bols(high) + bbs(dose)", data=data,
                     family=mb.Binomial())
    return fit, data


def test_prediction_contrast_gives_the_marginal_risk_difference(trial):
    fit, data = trial
    result = mb.prediction_contrast(fit, data, "treat", 0, 1)
    assert result.estimate == pytest.approx(0.108, abs=0.02)


def test_average_marginal_effect_runs_on_a_refit(trial):
    fit, data = trial
    result = mb.average_marginal_effect(fit, data, "dose")
    assert np.isfinite(result.estimate)


@pytest.mark.parametrize("fn, args", [
    ("average_elasticity", ("dose",)),
    ("prediction_profile", ("dose",)),
    ("accumulated_local_effect", ("dose",)),
])
def test_other_effect_functions_run_on_a_refit(trial, fn, args):
    fit, data = trial
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = getattr(mb, fn)(fit, data, *args)
    assert result is not None


def test_mstop_on_a_refit_is_refused_by_name(trial):
    fit, data = trial
    with pytest.raises(ValueError, match="mstop is only valid for a boosted model"):
        mb.prediction_contrast(fit, data, "treat", 0, 1, mstop=50)


def test_a_logit_summary_says_the_odds_ratio_is_conditional(trial):
    fit, _ = trial
    text = str(fit.summary())
    assert "conditional odds ratio" in text and "prediction_contrast" in text


def test_a_gaussian_summary_has_no_odds_ratio_note():
    rng = np.random.default_rng(0)
    data = pl.DataFrame({"x": rng.normal(size=300), "y": rng.normal(size=300)})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = mb.gam("y ~ bols(x)", data)
    assert "odds ratio" not in str(fit.summary())
