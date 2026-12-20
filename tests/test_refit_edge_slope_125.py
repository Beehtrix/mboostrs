"""Issue #125: GamRefit.predict warns when a spline's edge slope moves a
prediction materially at rows just past the training range."""

import warnings

import numpy as np
import polars as pl

import mboostrs as mb
from mboostrs._extrapolation import ExtrapolationWarning


def _frame(t, y):
    return pl.DataFrame({"sales": y, "t_yr": t / 365.25,
                         "sin1": np.sin(2 * np.pi * t / 365.25),
                         "cos1": np.cos(2 * np.pi * t / 365.25)})


def _series(ramp):
    rng = np.random.default_rng(0)
    t = np.arange(730, dtype=float)
    y = 100 + 0.02 * t + 8 * np.sin(2 * np.pi * t / 365.25) + rng.normal(scale=6, size=730)
    if ramp:
        y[-30:] += np.linspace(0, 25, 30)
    future = np.arange(730, 758, dtype=float)
    return _frame(t, y), _frame(future, np.zeros(future.size))


def _predict(term, ramp, **kw):
    train, future = _series(ramp)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = mb.gam(f"sales ~ {term} + bols(sin1) + bols(cos1)", train)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pred = np.asarray(fit.predict(future, **kw), dtype=float)
    return pred, [w for w in caught if issubclass(w.category, ExtrapolationWarning)]


def test_spline_edge_slope_warns_at_short_horizon():
    pred, caught = _predict("bbs(t_yr)", ramp=True)
    assert len(caught) == 1
    message = str(caught[0].message)
    assert "t_yr in bbs(t_yr)" in message and "edge value" in message
    assert "extrapolation='clip'" in message
    assert caught[0].message.rows and caught[0].message.rows[0].variable == "t_yr"
    assert pred.mean() > 145


def test_linear_trend_does_not_warn():
    _, caught = _predict("bols(t_yr)", ramp=True)
    assert caught == []


def test_flat_spline_end_does_not_warn():
    _, caught = _predict("bbs(t_yr)", ramp=False)
    assert caught == []


def test_allow_and_clip_policies_are_silent_about_the_slope():
    _, allowed = _predict("bbs(t_yr)", ramp=True, extrapolation="allow")
    assert allowed == []
    clipped, caught = _predict("bbs(t_yr)", ramp=True, extrapolation="clip")
    assert all("edge value" not in str(w.message) for w in caught)
    raw, _ = _predict("bbs(t_yr)", ramp=True)
    assert clipped.mean() < raw.mean() - 5


def _edge_warnings(caught):
    return [w for w in caught if issubclass(w.category, ExtrapolationWarning)
            and "edge value" in str(w.message)]


def _call(predict):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = predict()
    return out, caught


def test_mixed_horizons_check_the_near_rows():
    train, future = _series(ramp=True)
    far = _frame(np.arange(900, 905, dtype=float), np.zeros(5))
    both = pl.concat([future, far])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = mb.gam("sales ~ bbs(t_yr) + bols(sin1) + bols(cos1)", train)
    _, caught = _call(lambda: fit.predict(both))
    edge = _edge_warnings(caught)
    assert len(edge) == 1
    assert f"at {future.height} row(s)" in str(edge[0].message)
    assert any("edge value" not in str(w.message) for w in caught
               if issubclass(w.category, ExtrapolationWarning))


def test_collecting_silences_the_check():
    from mboostrs._extrapolation import collecting

    train, future = _series(ramp=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = mb.gam("sales ~ bbs(t_yr) + bols(sin1) + bols(cos1)", train)

    def inside():
        with collecting():
            return fit.predict(future)

    _, caught = _call(inside)
    assert _edge_warnings(caught) == []


def test_boosted_gamboost_predict_warns():
    train, future = _series(ramp=True)
    model = mb.gamboost("sales ~ bbs(t_yr) + bols(sin1) + bols(cos1)", train,
                        control=mb.boost_control(mstop=1000, nu=0.3))
    _, caught = _call(lambda: model.predict(newdata=future, type="link"))
    edge = _edge_warnings(caught)
    assert len(edge) == 1
    assert "t_yr in bbs(t_yr)" in str(edge[0].message)
    assert edge[0].filename == __file__
    _, quiet = _call(lambda: model.predict(newdata=future, type="link",
                                           extrapolation="allow"))
    assert _edge_warnings(quiet) == []


def test_gamboostlss_predict_warns_for_the_parameter():
    train, future = _series(ramp=True)
    model = mb.gamboostLSS({"mu": "sales ~ bbs(t_yr) + bols(sin1) + bols(cos1)",
                            "sigma": "sales ~ 1"}, data=train, families=mb.GaussianLSS(),
                           control=mb.boost_control(mstop=1000, nu=0.3))
    _, caught = _call(lambda: model.predict(newdata=future, parameter="mu", type="link"))
    edge = _edge_warnings(caught)
    assert len(edge) == 1
    assert "[mu]" in str(edge[0].message)
    assert edge[0].filename == __file__


def test_gamlss_refit_predict_warns_for_the_parameter():
    train, future = _series(ramp=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = mb.gamlss({"mu": "sales ~ bbs(t_yr) + bols(sin1) + bols(cos1)",
                         "sigma": "sales ~ 1"}, train, family=mb.GaussianLSS())
    _, caught = _call(lambda: fit.predict(future, type="link"))
    edge = _edge_warnings(caught)
    assert len(edge) == 1
    assert "prediction of mu" in str(edge[0].message)
    assert edge[0].filename == __file__


def test_bootstrap_predict_warns():
    train, future = _series(ramp=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = mb.gam("sales ~ bbs(t_yr) + bols(sin1) + bols(cos1)", train)
    response = train["sales"].to_numpy()
    rng = np.random.default_rng(1)
    counts = rng.multinomial(response.size, np.full(response.size, 1 / response.size),
                             size=3).astype(float)
    boot = fit.bootstrap(counts, response)
    draws, caught = _call(lambda: boot.predict(future))
    assert draws.shape == (3, future.height)
    edge = _edge_warnings(caught)
    assert len(edge) == 1
    assert edge[0].filename == __file__


def test_refit_warning_points_at_the_caller():
    _, caught = _predict("bbs(t_yr)", ramp=True)
    assert caught[0].filename == __file__


def test_fitted_spread_includes_the_offset():
    rng = np.random.default_rng(3)
    n = 400
    x = rng.uniform(0, 1, n)
    exposure = rng.uniform(1, 50, n)
    y = rng.poisson(exposure * np.exp(0.3 * np.sin(4 * x)))
    data = pl.DataFrame({"y": y.astype(float), "x": x})
    model = mb.gamboost("y ~ bbs(x)", data, family=mb.Poisson(),
                        offset=np.log(exposure),
                        control=mb.boost_control(500, 0.1, step="line_search"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        refit = mb.gam_refit(model)
        expected = np.std(refit.predict(data, type="link", offset=np.log(exposure),
                                        extrapolation="allow"))
    assert np.isclose(refit._fitted_link_sd(), expected)
    assert expected > 5 * np.std(sum(e[0] for e in refit.effects(data).values()))
