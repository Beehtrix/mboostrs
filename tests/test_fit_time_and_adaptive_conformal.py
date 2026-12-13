"""Tests for Milestone 1 (C5 bounded-integer measurement typing + C8 time/uncertainty/adaptive conformal)."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import mboostrs as mb


# ─── C5: Bounded-integer measurement vs sparse grouping codes ────────────────


# ─── C8: mb.fit(time=..., uncertainty=...) + adaptive conformal ──────────────


def test_c8_adaptive_conformal_and_stream_improve_winter_coverage_under_scale_shift():
    """Low-noise summer -> 3x-noise winter regime shift (Beijing PM2.5 style)."""
    rng = np.random.default_rng(77)
    n_summer = 400
    n_winter_cal = 60
    n_winter_test = 400
    n_total = n_summer + n_winter_cal + n_winter_test

    t = np.arange(n_total, dtype=float)
    x = rng.normal(size=n_total)
    noise_sd = np.concatenate([
        np.full(n_summer, 0.5),
        np.full(n_winter_cal + n_winter_test, 1.5),
    ])
    y = 2.0 * x + np.sin(x) + rng.normal(0.0, noise_sd)

    n_train_cal = n_summer + n_winter_cal
    train_data = {"t": t[:n_train_cal], "x": x[:n_train_cal], "y": y[:n_train_cal]}
    test_data = {"t": t[n_train_cal:], "x": x[n_train_cal:], "y": y[n_train_cal:]}

    model = mb.gamboost(
        "y ~ bbs(x, df=4)",
        data=train_data,
        family=mb.Gaussian(),
        control=mb.boost_control(mstop=120, nu=0.1),
    )

    level = 0.80
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ci_split = mb.conformal_interval(model, test_data, level=level, method="split", seed=0)

    with pytest.warns(mb.ConformalReliabilityWarning, match="temporal_scale_shift"):
        ci_adaptive = mb.conformal_interval(
            model, test_data, level=level, method="adaptive", calib_fraction=0.25, seed=0
        )

    assert ci_adaptive.reliability is not None
    assert ci_adaptive.reliability["status"] == "caution"
    assert any("temporal_scale_shift" in w for w in ci_adaptive.reliability["warnings"])

    cov_split = ci_split.empirical_coverage(test_data["y"])
    cov_adaptive = ci_adaptive.empirical_coverage(test_data["y"])

    stream_cold = mb.adaptive_conformal_stream(
        ci_split.predicted,
        test_data["y"],
        ci_split.width / 2.0,
        level=level,
        lr=0.05,
    )
    stream_warm = mb.adaptive_conformal_stream(
        ci_adaptive.predicted,
        test_data["y"],
        ci_adaptive.width / 2.0,
        level=level,
        lr=0.02,
    )
    assert stream_cold.lower.shape == (n_winter_test,)
    assert stream_cold.upper.shape == (n_winter_test,)
    assert stream_cold.alpha_path.shape == (n_winter_test,)
    assert stream_cold.multipliers.shape == (n_winter_test,)

    # Both Barber et al. weighted adaptive conformal and Gibbs & Candes ACI stream
    # substantially recover nominal 0.80 winter coverage compared to exchangeable split.
    assert cov_split < 0.50
    assert cov_adaptive > cov_split + 0.30
    assert stream_cold.coverage > cov_split + 0.25
    assert 0.72 <= stream_warm.coverage <= 0.88


def test_c8_adaptive_conformal_local_score_and_lss_and_held_out_calibration():
    rng = np.random.default_rng(88)
    n = 260
    x = rng.normal(size=n)
    sigma_true = 0.3 + 0.6 * np.abs(x)
    y = 1.5 * x + rng.normal(0.0, sigma_true)
    train = {"x": x[:200], "y": y[:200]}
    cal = {"x": x[200:230], "y": y[200:230]}
    test = {"x": x[230:], "y": y[230:]}

    m_gam = mb.gamboost("y ~ bbs(x, df=4)", data=train, control=mb.boost_control(60, 0.1))
    ci_local = mb.conformal_interval(m_gam, test, level=0.8, method="adaptive", score="local")
    assert ci_local.method == "adaptive"
    assert ci_local.score == "local"
    assert ci_local.lower.shape == (30,)

    ci_cal = mb.conformal_interval(m_gam, test, level=0.8, method="adaptive", calibration=cal)
    assert ci_cal.method == "adaptive"
    assert ci_cal.n_calibration == 30

    m_lss = mb.gamboostLSS(
        {"mu": "y ~ bbs(x, df=4)", "sigma": "y ~ bbs(x, df=4)"},
        data=train,
        family=mb.GaussianLSS(),
        control=mb.boost_control(40, 0.1),
    )
    ci_lss = mb.conformal_interval(m_lss, test, level=0.8, method="adaptive")
    assert ci_lss.method == "adaptive"
    assert ci_lss.score == "lss_standardized"
    assert np.all(np.isfinite(ci_lss.lower)) and np.all(np.isfinite(ci_lss.upper))
