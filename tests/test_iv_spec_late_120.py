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


def _with_missing_outcomes(data, seed=5):
    # Outcomes go missing more often for those who took the place, so a
    # complete-case Wald ratio is biased; missingness depends only on the
    # treatment and the instrument.
    rng = np.random.default_rng(seed)
    took = data["took_place"].to_numpy()
    offer = data["offer"].to_numpy()
    p_obs = 1 / (1 + np.exp(-(2.5 - 2.0 * took - 0.8 * offer)))
    observed = rng.random(data.height) < p_obs
    score = np.where(observed, data["score"].to_numpy(), np.nan)
    return data.with_columns(pl.Series("score", score))


def test_ipw_without_covariates_is_supported(applicants):
    data = _with_missing_outcomes(applicants)
    result = _iv(data, covariates=(), estimand="late", outcome_missing="ipw")
    assert result.estimate == pytest.approx(6.0, abs=0.8)
    assert result.nuisance["response_model"] == "fitted"
    c = result.compliers
    assert c["complier_mean_treated"] - c["complier_mean_control"] == pytest.approx(
        result.estimate, abs=0.5)
    assert "inverse response probabilities" in result.describe()


def test_strata_are_given_when_the_first_stage_is_not_positive(applicants):
    flipped = applicants.with_columns((1 - pl.col("offer")).alias("offer"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = causal.iv_effect(flipped, causal.CausalSpec(
            **BASE, covariates=(), estimand="late"), "offer")
    c = result.compliers
    assert c is not None and c["first_stage"] < 0
    assert c["complier_mean_treated"] is None and c["complier_mean_control"] is None
    assert "not positive" in result.describe()


def test_strata_next_to_an_adjusted_estimate_are_caveated(applicants):
    text = _iv(applicants, covariates=("age",), estimand="late").describe()
    assert "ignoring the covariates" in text and "these strata do not" in text


def test_assumptions_name_covariates_only_when_there_are_some(applicants):
    plain = _iv(applicants, covariates=(), estimand="late")
    adjusted = _iv(applicants, covariates=("age",), estimand="late")
    assert not any("covariates" in a for a in plain.assumptions)
    assert any("given the covariates" in a for a in adjusted.assumptions)


def test_docstring_no_longer_says_the_estimand_is_ignored():
    assert "is not used" not in causal.iv_effect.__doc__
