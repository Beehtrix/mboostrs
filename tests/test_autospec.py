"""``autospec`` returns a spec that names each column and fits as-is.

The whole contract of "I'm feeling lucky" is that ``autospec(data, y)`` hands
back ``(formula, learners, family, mstop)`` and ``gamboost`` accepts all four
without another argument. These tests pin that: every returned term must be one
the fit path can actually build (``classify_columns`` alone is not enough —
it suggests ``bols`` for an ordered categorical, which ``encode_factors``
refuses), and family inference must pick the loss the response calls for.
"""

import datetime as dt

import numpy as np
import pandas as pd
import polars as pl
import pytest

import mboostrs as mb

N = 200


@pytest.fixture(scope="module")
def mixed():
    """One frame with every column type autospec has to name a learner for."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=N)
    return {
        "y": 2.0 * x + rng.normal(size=N),
        "x": x,
        "z": rng.normal(size=N),
        "city": rng.choice(list("abcdefgh"), size=N),
        "arm": rng.choice(["ctrl", "treat"], size=N),
        "flag": rng.choice([True, False], size=N),
        "when": [dt.date(2020, 1, 1) + dt.timedelta(days=int(i))
                 for i in range(N)],
        "rooms": rng.integers(1, 6, size=N),
    }


@pytest.fixture(scope="module")
def backends(mixed):
    return {"mapping": mixed, "polars": pl.DataFrame(mixed),
            "pandas": pd.DataFrame(mixed)}


# ─── round trip: every returned spec fits with no edits ────────────


# ─── learner choices per column type ───────────────────────────────


# ─── family inference from the response ────────────────────────────


# --------------------------------------------------------------------------
# the recommendation object
# --------------------------------------------------------------------------


# W07, correctness priority 0: the replay used to rebuild the control with
# the default step length, so a caller's nu=0.03 silently became nu=0.1 and
# the fitted values differed from the explicit rate-0.03 fit (by up to 0.94
# on the 80-row probe that found this). The recommendation now carries the
# control it was asked for.


# --------------------------------------------------------------------------
# the family probe: what the held-out spread says
# --------------------------------------------------------------------------


def _count_data(seed, overdispersed):
    rng = np.random.default_rng(seed)
    n = 400
    x = rng.normal(size=n)
    mu = np.exp(0.6 + 0.5 * x)
    if overdispersed:
        y = rng.negative_binomial(1.5, 1.5 / (1.5 + mu)).astype(float)
    else:
        y = rng.poisson(mu).astype(float)
    return {"x": x, "y": y}


# --------------------------------------------------------------------------
# the shape probe: does the learner match the column
# --------------------------------------------------------------------------


def _shaped_data(kind, seed=5, n=400):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-3, 3, size=n)
    signal = {
        "threshold": np.where(x > 0, 2.0, -2.0),
        "linear": 1.5 * x,
        "curve": np.sin(1.5 * x) * 2,
    }[kind]
    return {"x": x, "y": signal + rng.normal(scale=0.4, size=n)}


# --------------------------------------------------------------------------
# the mstop sweep
# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
# the interaction screen
# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
# the modeller's prior, and the report
# --------------------------------------------------------------------------


def _threshold_with_second_column(seed=6, n=400):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-3, 3, size=n)
    z = rng.normal(size=n)
    y = np.where(x > 0, 2.0, -2.0) + 0.5 * z + rng.normal(scale=0.4, size=n)
    return {"x": x, "z": z, "y": y}


# ─── declaration keywords: mechanism knowledge enters as arguments ──────


# --------------------------------------------------------------------------
# the family probe declines when the measurement is inside its own noise
# --------------------------------------------------------------------------


def _mild_heteroskedasticity(seed=11, n=400, b=0.05):
    """A positive response whose spread grows with the level only slightly:
    the correlation lands between the constant-variance and Gamma lines."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    mu = 4.0 + 1.5 * x
    scale = 0.4 + b * (mu - mu.min())
    return {"x": x, "y": mu + scale * rng.normal(size=n)}


# --------------------------------------------------------------------------
# the folds follow the frame's own structure
# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
# fits two probes need in common are made once
# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
# a declared treatment is a different question
# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
# declared measurements, judged step counts, duplicate-axis leads
# --------------------------------------------------------------------------


def test_btree_splits_a_factor_into_level_sets():
    """A tree term takes a categorical column: it splits the levels into two
    sets, and an unseen level follows the heavier child."""
    rng = np.random.default_rng(0)
    n = 1200
    g = rng.choice(["a", "b", "c", "d", "e"], n)
    x = rng.uniform(-1, 1, n)
    y = np.where(np.isin(g, ["a", "c"]), 2 * x, -x) + rng.normal(0, .2, n)
    data = {"g": g, "x": x, "y": y}
    model = mb.tune_mstop("y ~ btree(g, x, maxdepth=3, preset='classic')", data, seed=0, max_mstop=5000).model
    new = {"g": np.array(["a", "b", "z"]), "x": np.array([0.8, 0.8, 0.8])}
    pred = np.asarray(model.predict(newdata=new, unseen_levels="zero_effect"))
    assert pred[0] > 1.2 and pred[1] < -0.5
    # b, d, e hold three fifths of the rows, so the unseen label goes with
    # them (deeper splits among the three may route it to one or another).
    assert pred[2] < -0.5
    with pytest.raises(ValueError, match="not present"):
        model.predict(newdata=new)


def test_ctree_pvalue_selection_does_not_favour_many_level_factors():
    """Among noise columns, ctree's statistic favours a factor with many
    levels at the first split (its statistic has L - 1 degrees of freedom);
    the p-value rule does not."""
    rng = np.random.default_rng(0)
    n = 600
    picks = {"ctree": 0, "ctree_pvalue": 0}
    for seed in range(20):
        rng = np.random.default_rng(seed)
        data = {"g": rng.choice([f"l{i}" for i in range(30)], n),
                "x": rng.uniform(-1, 1, n), "y": rng.normal(size=n)}
        for rule in picks:
            model = mb.gamboost(f"y ~ btree(g, x, selection={rule}, preset='classic')", data,
                                control=mb.boost_control(1))
            tree = np.asarray(model.predict(newdata={"g": np.array(["l0"] * 3),
                                                     "x": np.array([-0.9, 0.0, 0.9])}))
            # A split on x changes the prediction across x; a split on g does not.
            picks[rule] += int(np.ptp(tree) == 0)
    assert picks["ctree"] > picks["ctree_pvalue"]


def test_column_screen_names_each_columns_marginal_shape():
    rng = np.random.default_rng(0)
    n = 1000
    data = {name: rng.uniform(-1, 1, n) for name in ("line", "curve", "step", "noise")}
    data["g"] = rng.choice(list("abcd"), n)
    data["y"] = (data["line"] + 2 * data["curve"] ** 2 + (data["step"] > 0.3)
                 + (data["g"] == "a") + rng.normal(0, .3, n))
    hints = {row["column"]: row["hint"] for row in mb.column_screen(data, "y", output="records")}
    assert hints == {"line": "line", "curve": "curve", "step": "step",
                     "g": "levels", "noise": "none"}


