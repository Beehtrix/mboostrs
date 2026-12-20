"""Issue #120: CausalSpec states an IV design honestly (no covariates, estimand
'late'), iv_effect estimates it, and its result reports the complier strata."""

import warnings

import numpy as np
import polars as pl
import pytest

from mboostrs import causal

BASE = dict(treatment="took_place", outcome="score", target_population="applicants",
            unit="applicant", time_zero="offer", follow_up="score measurement",
            adjustment_rationale="randomized offer as instrument")


@pytest.fixture(scope="module")
def applicants():
    # Randomized offer, two-sided noncompliance: 20% always-takers, 40%
    # compliers, 40% never-takers; the complier effect is 6.
    rng = np.random.default_rng(2)
    n = 6000
    offer = rng.integers(0, 2, n)
    u = rng.uniform(size=n)
    always, never = u < 0.2, u > 0.6
    took = np.where(always, 1, np.where(never, 0, offer))
    score = 50 + 6.0 * took + 3 * always - 2 * never + rng.normal(0, 5, n)
    return pl.DataFrame({"offer": offer, "took_place": took, "score": score,
                         "age": rng.normal(size=n)})


def _iv(data, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return causal.iv_effect(data, causal.CausalSpec(**BASE, **kw), "offer")


def test_spec_accepts_no_covariates_and_late():
    spec = causal.CausalSpec(**BASE, covariates=(), estimand="late")
    assert spec.covariates == () and spec.estimand == "late"
    with pytest.raises(ValueError, match="'late'"):
        causal.CausalSpec(**BASE, covariates=(), estimand="itt")


def test_iv_without_covariates_is_the_wald_ratio(applicants):
    result = _iv(applicants, covariates=(), estimand="late")
    z = applicants["offer"].to_numpy()
    d = applicants["took_place"].to_numpy()
    y = applicants["score"].to_numpy()
    wald = (y[z == 1].mean() - y[z == 0].mean()) / (d[z == 1].mean() - d[z == 0].mean())
    assert result.estimate == pytest.approx(wald, abs=0.05)
    assert result.estimate == pytest.approx(6.0, abs=0.6)
    assert "with no adjustment set" in result.describe()
    assert "complier effect; state" not in result.describe()


def test_complier_strata_are_reported(applicants):
    c = _iv(applicants, covariates=("age",), estimand="late").compliers
    assert c["share_compliers"] == pytest.approx(0.4, abs=0.03)
    assert c["share_always_takers"] == pytest.approx(0.2, abs=0.03)
    assert c["share_never_takers"] == pytest.approx(0.4, abs=0.03)
    assert c["complier_mean_treated"] - c["complier_mean_control"] == pytest.approx(6.0, abs=0.7)
    assert c["itt"] == pytest.approx(c["first_stage"] * 6.0, abs=0.5)


def test_mislabelled_estimand_is_named_in_describe(applicants):
    text = _iv(applicants, covariates=("age",)).describe()
    assert "estimand='ate'" in text and "complier effect" in text


@pytest.mark.parametrize("verb", ["aipw", "effect_model"])
def test_adjusting_estimators_refuse_late_and_empty_covariates(applicants, verb):
    fn = getattr(causal, verb)
    with pytest.raises(ValueError, match="only iv_effect estimates"):
        fn(applicants, causal.CausalSpec(**BASE, covariates=("age",), estimand="late"))
    with pytest.raises(ValueError, match="needs at least one"):
        fn(applicants, causal.CausalSpec(**BASE, covariates=()))
