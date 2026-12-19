"""Issue #105: CoxPH on counting-process Surv(start, stop, status) rows.

A treatment that starts after time zero is entered as a time-varying
covariate: each subject gets one row per interval, and a row is at risk at an
event time t only when start < t <= stop.
"""

import warnings

import numpy as np
import polars as pl
import pytest

import mboostrs as mb
from mboostrs.formula import parse_formula

CONTROL = mb.boost_control(mstop=1000, nu=0.3)
COUNTING = "Surv(start, stop, died) ~ bols(treated_now) + bols(severity_high)"
NAIVE = "Surv(stop, died) ~ bols(treated_now) + bols(severity_high)"


def _start_stop_rows(seed, n):
    """The issue's design: no drug effect, treatment on day 3-10 if alive."""
    rng = np.random.default_rng(seed)
    sev = (rng.random(n) < 0.4).astype(float)
    death = rng.exponential(1.0 / (0.006 * np.where(sev == 1, 2.0, 1.0)))
    start = rng.uniform(3, 10, n)
    treated = (rng.random(n) < 0.55) & (start < np.minimum(death, 60))
    follow_up, died = np.minimum(death, 60), (death <= 60).astype(float)
    return pl.DataFrame({
        "start": np.concatenate([np.zeros(n), start[treated]]),
        "stop": np.concatenate([np.where(treated, start, follow_up), follow_up[treated]]),
        "died": np.concatenate([np.where(treated, 0.0, died), died[treated]]),
        "treated_now": np.concatenate([np.zeros(n), np.ones(int(treated.sum()))]),
        "severity_high": np.concatenate([sev, sev[treated]]),
    })


def _newton_counting_cox(x, start, stop, event, iterations=30):
    """Breslow partial-likelihood maximum by Newton's method, for reference."""
    beta = np.zeros(x.shape[1])
    times = np.unique(stop[event == 1])
    for _ in range(iterations):
        risk_score = np.exp(x @ beta)
        gradient = np.zeros_like(beta)
        hessian = np.zeros((beta.size, beta.size))
        for t in times:
            at_risk = (start < t) & (stop >= t)
            deaths = (stop == t) & (event == 1)
            r, xr = risk_score[at_risk], x[at_risk]
            s0, s1 = r.sum(), r @ xr
            s2 = (xr * r[:, None]).T @ xr
            d = deaths.sum()
            gradient += x[deaths].sum(axis=0) - d * s1 / s0
            hessian -= d * (s2 / s0 - np.outer(s1, s1) / s0**2)
        beta = beta - np.linalg.solve(hessian, gradient)
    return beta


def test_surv_with_three_names_parses_as_start_stop_status():
    response, _ = parse_formula("Surv(t0, t1, dead) ~ x")
    assert response == ("t0", "t1", "dead")
    response, _ = parse_formula("Surv(t1, dead) ~ x")
    assert response == ("t1", "dead")


def test_the_issue_formula_fits_instead_of_raising():
    rows = _start_stop_rows(seed=7, n=2000)
    assert rows.height == 3000
    model = mb.glmboost(COUNTING, rows, family=mb.CoxPH(), control=CONTROL)
    assert np.isfinite(model.coef()["treated_now"])


def test_the_counting_fit_reaches_the_partial_likelihood_maximum():
    rows = _start_stop_rows(seed=7, n=2000)
    model = mb.glmboost(COUNTING, rows, family=mb.CoxPH(), control=CONTROL)
    reference = _newton_counting_cox(
        rows.select("treated_now", "severity_high").to_numpy(),
        rows["start"].to_numpy(), rows["stop"].to_numpy(), rows["died"].to_numpy())
    coef = model.coef()
    np.testing.assert_allclose([coef["treated_now"], coef["severity_high"]],
                               reference, atol=1e-4)


def test_entry_times_remove_the_bias_that_ignoring_them_leaves():
    counting, naive = [], []
    for seed in range(6):
        rows = _start_stop_rows(seed=seed, n=4000)
        counting.append(mb.glmboost(COUNTING, rows, family=mb.CoxPH(),
                                    control=CONTROL).coef()["treated_now"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            naive.append(mb.glmboost(NAIVE, rows, family=mb.CoxPH(),
                                     control=CONTROL).coef()["treated_now"])
    # True log hazard ratio 0.
    assert abs(np.mean(counting)) < 0.1
    assert np.mean(naive) < -0.15


def test_entry_at_zero_reproduces_the_ordinary_cox_fit():
    rng = np.random.default_rng(1)
    n = 400
    x = rng.normal(size=n)
    time = rng.exponential(np.exp(-0.5 * x))
    data = {"time": time, "status": (rng.random(n) < 0.7).astype(float),
            "entry": np.zeros(n), "x": x}
    ordinary = mb.glmboost("Surv(time, status) ~ bols(x)", data, family=mb.CoxPH())
    counting = mb.glmboost("Surv(entry, time, status) ~ bols(x)", data, family=mb.CoxPH())
    assert counting.coef()["x"] == pytest.approx(ordinary.coef()["x"], abs=1e-10)


def test_gamboost_fits_the_same_counting_model():
    rows = _start_stop_rows(seed=7, n=2000)
    glm = mb.glmboost(COUNTING, rows, family=mb.CoxPH(), control=CONTROL)
    gam = mb.gamboost(COUNTING, rows, family=mb.CoxPH(), control=CONTROL)
    np.testing.assert_allclose(gam.predict(type="link"), glm.predict(type="link"),
                               atol=1e-8)


def test_martingale_residuals_respect_entry_times():
    rows = _start_stop_rows(seed=7, n=2000)
    model = mb.glmboost(COUNTING, rows, family=mb.CoxPH(), control=CONTROL)
    martingale = model.residuals(type="martingale")
    # At the partial-likelihood maximum the Breslow martingale residuals are
    # the score's per-row terms: they match the gradient and sum to zero.
    np.testing.assert_allclose(martingale, model.residuals(type="working"), atol=1e-10)
    assert abs(martingale.sum()) < 1e-8


def test_cross_validation_runs_on_counting_rows():
    rows = _start_stop_rows(seed=7, n=600)
    model = mb.glmboost(COUNTING, rows, family=mb.CoxPH(),
                        control=mb.boost_control(mstop=300, nu=0.3))
    result = model.cvrisk(B=3, type="kfold")
    assert result.risk_matrix.shape[0] == 3
    assert np.all(np.isfinite(result.aggregate))
    assert 0 < result.optimal_mstop < 300


def test_survival_curves_are_refused_with_the_reason():
    rows = _start_stop_rows(seed=7, n=600)
    model = mb.glmboost(COUNTING, rows, family=mb.CoxPH(),
                        control=mb.boost_control(mstop=50))
    with pytest.raises(NotImplementedError, match="one row per subject"):
        model.survfit()


def test_ignoring_entry_times_on_start_stop_rows_warns():
    rows = _start_stop_rows(seed=7, n=600)
    with pytest.warns(UserWarning, match=r"'start' looks like an entry time.*Surv\(start, stop, died\)"):
        mb.glmboost(NAIVE, rows, family=mb.CoxPH(), control=mb.boost_control(mstop=20))


def test_ordinary_survival_data_with_integer_covariates_does_not_warn():
    rng = np.random.default_rng(2)
    n = 300
    data = {"time": rng.integers(1, 30, n).astype(float),
            "status": (rng.random(n) < 0.6).astype(float),
            "visits": rng.integers(0, 5, n).astype(float)}
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        mb.glmboost("Surv(time, status) ~ bols(visits)", data, family=mb.CoxPH(),
                    control=mb.boost_control(mstop=20))


def test_other_survival_families_refuse_start_stop_rows():
    rows = _start_stop_rows(seed=7, n=300)
    with pytest.raises(ValueError, match="only CoxPH"):
        mb.glmboost("Surv(start, stop, died) ~ bols(treated_now)", rows,
                    family=mb.Weibull())


def test_an_empty_interval_is_refused():
    data = {"start": np.array([0.0, 2.0, 1.0, 0.0]),
            "stop": np.array([1.0, 2.0, 3.0, 4.0]),
            "status": np.array([1.0, 0.0, 1.0, 0.0]),
            "x": np.array([0.1, 0.4, -0.3, 0.8])}
    with pytest.raises(Exception, match="stop > start"):
        mb.glmboost("Surv(start, stop, status) ~ bols(x)", data, family=mb.CoxPH())
