"""`gamboost` with the rank-based survival families, `Gehan` and `Cindex`.

Until 0.2.15 `gamboost` listed the survival families by hand and left these
two out, so a `Surv(time, event)` response reached the single-column path
and failed with ``AttributeError: 'tuple' object has no attribute 'lower'``.
`glmboost` already took them. These tests pin the three places `gamboost`
reads the survival list: the response, `aic`, and warm continuation.
"""

import numpy as np
import pytest

import mboostrs as mb
from mboostrs.families import SURVIVAL_FAMILIES, Cindex, Gehan

FAMILIES = {"Gehan": Gehan, "Cindex": Cindex}


def _survival_data(n=150, seed=0):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    time = rng.exponential(scale=np.exp(0.4 * x1 - 0.25 * x2))
    event = (rng.uniform(size=n) < 0.7).astype(np.float64)
    return {"time": time, "event": event, "x1": x1, "x2": x2}


def _fit(family, mstop=40, formula="Surv(time, event) ~ bbs(x1) + bols(x2)"):
    return mb.gamboost(
        formula,
        data=_survival_data(),
        family=FAMILIES[family](),
        control=mb.boost_control(mstop, 0.1),
    )


def test_every_survival_family_is_listed_once():
    names = {cls.__name__ for cls in SURVIVAL_FAMILIES}
    assert names == {"CoxPH", "Weibull", "Loglog", "Lognormal", "Gehan", "Cindex"}
    assert len(SURVIVAL_FAMILIES) == len(names)


@pytest.mark.parametrize("family", FAMILIES)
def test_gamboost_fits_a_surv_response(family):
    model = _fit(family)
    assert np.all(np.isfinite(model.fitted_))
    assert np.all(np.isfinite(model.risk_))
    assert model.risk_[-1] <= model.risk_[0] + 1e-8
    assert set(model.selected) <= {"x1", "x2"}
    new = {"x1": np.array([-1.0, 0.0, 1.0]), "x2": np.zeros(3)}
    assert np.all(np.isfinite(model.predict(newdata=new, type="link")))


@pytest.mark.parametrize("family", FAMILIES)
def test_gamboost_refuses_a_single_column_response(family):
    with pytest.raises(ValueError, match=r"requires a Surv\(time, event\) response"):
        _fit(family, formula="time ~ bbs(x1)")


@pytest.mark.parametrize("family", FAMILIES)
def test_gamboost_aic_is_refused(family):
    with pytest.raises(NotImplementedError, match="aic"):
        _fit(family).aic()


@pytest.mark.parametrize("family", FAMILIES)
def test_continuing_matches_a_fresh_fit(family):
    # The residual of a survival fit is indexed over [time, event], so
    # continuation refits from zero; the grown model must equal a fresh fit.
    grown = _fit(family, mstop=20).continue_to(40)
    fresh = _fit(family, mstop=40)
    np.testing.assert_allclose(grown.fitted_, fresh.fitted_, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(grown.risk_, fresh.risk_, rtol=1e-12, atol=1e-12)
