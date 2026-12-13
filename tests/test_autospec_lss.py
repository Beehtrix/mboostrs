"""The family probe's distributional candidates (#228).

The probe's mean-family candidates cannot express a precision or a shape
that moves with the covariates, so a budgeted search now offers BetaLSS
inside (0, 1) and GammaLSS for a spread that grows with the level, scores
each against the surviving mean family on held-out log score, and adopts
the distributional family only when it clearly wins. These tests pin the
three outcomes: adoption when the second parameter carries signal, refusal
when it does not, and a recipe whose fit() builds the distributional model.
"""

import numpy as np

import mboostrs as mb

N = 400
BUDGET = 50


def _bell_in_interval(seed):
    """A Gaussian bell away from the interval's ends: beta gains nothing."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-2, 2, N)
    y = np.clip(0.5 + 0.1 * x + rng.normal(0, 0.1, N), 0.02, 0.98)
    return {"y": y, "x": x}


def _beta_moving_precision(seed):
    """Beta data whose precision moves with x: the second predictor pays."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-2, 2, N)
    mu = 1 / (1 + np.exp(-(0.3 + 0.6 * x)))
    phi = np.exp(2.2 + 0.8 * x)
    return {"y": rng.beta(mu * phi, (1 - mu) * phi), "x": x}


def _gamma_moving_shape(seed):
    """Gamma data whose coefficient of variation moves with x."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1.5, 1.5, N)
    mu = np.exp(0.4 + 0.5 * x)
    cv = np.exp(0.1 + 0.45 * x)
    shape = 1.0 / cv ** 2
    return {"y": rng.gamma(shape, mu / shape), "x": x}


def test_lss_family_reprs_read_like_the_mean_families():
    """A recommendation's recorded family name is rendered in reports and
    benchmark artifacts, so an LSS family prints as `BetaLSS()` the way
    `GammaReg()` does, not as a memory address; a set stabilization is
    printed and the default is not."""
    assert repr(mb.BetaLSS()) == "BetaLSS()"
    assert repr(mb.GammaLSS()) == "GammaLSS()"
    assert repr(mb.GaussianLSS(stabilization="MAD")) == \
        "GaussianLSS(stabilization='MAD')"


# ── stabilized candidate, extended grid and the mean check ─────────────────


def test_the_mean_rule_is_the_squared_error_rule():
    from mboostrs._probe import _mse_worse

    assert _mse_worse(1.05, 1.0, 0.01)
    assert not _mse_worse(1.05, 1.0, 0.05)      # inside two standard errors
    assert not _mse_worse(1.01, 1.0, 0.001)     # inside the 2% margin
    assert _mse_worse(1.6, 1.0, 10.0)           # a runaway fit


def test_the_lss_step_grid_is_extended_while_the_optimum_is_at_its_top():
    """A grid whose top is 4 steps ends at its edge on this data; the grid is
    doubled until the optimum is inside it."""
    import warnings

    from mboostrs._probe import _lss_candidate, _lss_fold_logscores

    data = _gamma_moving_shape(11)
    folds = mb.cv_weights(N, "kfold", 5, seed=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = _lss_fold_logscores(
            data, "y", "y ~ bbs(x)", _lss_candidate("GammaLSS"), folds,
            None, 4, 0.3, None)
    *_, at_boundary, largest = result

    assert largest > 4
    assert not at_boundary


# ── probes on the mu predictor ─────────────────────────────────────────────


def _gamma_step_in_mean(seed):
    """Gamma data whose mean has a step in x and whose shape moves with x."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1.5, 1.5, N)
    z = rng.normal(size=N)
    mu = np.exp(0.4 + 1.2 * (x > 0.3) + 0.2 * z)
    shape = np.exp(0.8 + 0.7 * x)
    return {"y": rng.gamma(shape, mu / shape), "x": x, "z": z}


