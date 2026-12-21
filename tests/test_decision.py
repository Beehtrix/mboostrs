"""Tests for decision_from_distribution (#204)."""

import math

import numpy as np
import polars as pl
import pytest
from scipy.stats import lognorm, norm

import mboostrs as mb


def test_lognormal_newsvendor_matches_exact_analytical_optimum():
    # Matches issue #204: median 111.8, log-SD 0.75, underage 18, overage 6 -> q* = 0.75
    sigma = 0.75
    mu_log = math.log(111.8)
    rng = np.random.default_rng(0)
    probs = np.linspace(0.001, 0.999, 199)
    qmap = {float(p): np.array([lognorm.ppf(p, s=sigma, scale=math.exp(mu_log))]) for p in probs}

    rep = mb.decision_from_distribution(qmap, underage_cost=18.0, overage_cost=6.0, unit="units", n_quad=499)
    expected_q = lognorm.ppf(0.75, s=sigma, scale=math.exp(mu_log))
    assert rep.critical_fractile == pytest.approx(0.75)
    assert rep.quantity[0] == pytest.approx(expected_q, rel=0.01)
    assert rep.expected_loss[0] < rep.expected_loss_at_mean[0]
    assert rep.expected_loss[0] < rep.expected_loss_at_median[0]
    # Check exact analytical critical fractile formula is printed in digest
    digest = rep.digest()
    assert "18 / (18 + 6) = 0.7500" in digest
    assert "do not substitute mean" in digest
    # Independent MC check
    draws = rng.lognormal(mu_log, sigma, size=200_000)
    mc_loss = float(np.mean(np.where(draws > expected_q, 18.0 * (draws - expected_q), 6.0 * (expected_q - draws))))
    assert rep.expected_loss[0] == pytest.approx(mc_loss, rel=0.05)

    # Narrow quantile maps warn about omitted tail mass.
    narrow = mb.decision_from_distribution({0.1: [1.0], 0.5: [2.0], 0.9: [4.0]}, underage_cost=18.0, overage_cost=6.0)
    assert any("omits tail mass" in w for w in narrow.warnings)


def test_gaussian_tuple_and_subgroup_miscalibration_warning():
    rng = np.random.default_rng(42)
    n = 600
    grp = np.array(["tight"] * 300 + ["wild"] * 300)
    mean = np.full(n, 100.0)
    std_const = np.full(n, 15.0)
    actual = np.concatenate([
        rng.normal(100.0, 5.0, size=300),
        rng.normal(100.0, 35.0, size=300),
    ])
    rep = mb.decision_from_distribution(
        (mean, std_const),
        underage_cost=0.66,
        overage_cost=0.14,
        actual=actual,
        groups=grp,
        unit="kWh",
    )
    assert rep.critical_fractile == pytest.approx(0.825)
    assert rep.quantity[0] == pytest.approx(100.0 + 15.0 * norm.ppf(0.825))
    assert rep.subgroup_summary is not None
    flagged = set(rep.subgroup_summary.filter(pl.col("miscalibrated"))["group"].to_list())
    assert flagged == {"tight", "wild"}
    assert any("tight" in w for w in rep.warnings)
    assert any("wild" in w for w in rep.warnings)


def test_double_model_end_to_end_and_frame_output():
    rng = np.random.default_rng(11)
    n = 400
    x = rng.normal(size=n)
    z = rng.normal(size=n)
    sigma = np.exp(-1.7 + 0.45 * z)
    y = np.exp(4.8 + 0.25 * x + sigma * rng.normal(size=n))
    df = pl.DataFrame({"x": x, "z": z, "y": y})

    model = mb.autofit(df, "y", family="lognormallss", surrogate="none", folds=3, max_mstop=120, seed=0)
    rep = mb.decision_from_distribution(
        model,
        df.head(50),
        underage_cost=0.66,
        overage_cost=0.14,
        actual=y[:50],
        unit="kWh",
    )
    frame = rep.to_frame()
    assert frame.height == 50
    assert {"mean", "median", "optimal_quantity", "expected_loss", "savings_vs_mean", "realized_loss"}.issubset(frame.columns)
    assert np.all(rep.quantity > rep.median)
    assert float(np.mean(rep.expected_loss)) < float(np.mean(rep.expected_loss_at_mean))


def test_lss_model_end_to_end():
    rng = np.random.default_rng(5)
    n = 250
    x = rng.normal(size=n)
    y = np.exp(4.0 + 0.3 * x + 0.25 * rng.normal(size=n))
    df = pl.DataFrame({"x": x, "y": y})
    lss = mb.gamboostLSS(
        {"mu": "y ~ bols(x)", "sigma": "y ~ bols(x)"},
        data=df,
        families=mb.LogNormalLSS(),
        mstop={"mu": 80, "sigma": 40},
    )
    rep = mb.decision_from_distribution(lss, df.head(40), underage_cost=0.66, overage_cost=0.14, unit="kWh")
    assert rep.source_kind == "LSSModel"
    assert rep.quantity.shape == (40,)
    assert np.all(rep.quantity > rep.median)
    assert float(np.mean(rep.expected_loss)) < float(np.mean(rep.expected_loss_at_mean))


def test_input_validation_errors():
    with pytest.raises(ValueError, match="underage_cost"):
        mb.decision_from_distribution((np.array([10.0]), np.array([1.0])), underage_cost=0.0, overage_cost=1.0)
    with pytest.raises(ValueError, match="overage_cost"):
        mb.decision_from_distribution((np.array([10.0]), np.array([1.0])), underage_cost=1.0, overage_cost=-0.1)
    with pytest.raises(ValueError, match="outside supplied quantile range"):
        mb.decision_from_distribution({0.2: [1.0], 0.5: [2.0]}, underage_cost=0.66, overage_cost=0.14)
    with pytest.raises(ValueError, match="newdata is required"):
        mb.decision_from_distribution(object(), underage_cost=0.66, overage_cost=0.14)


def test_quantile_map_must_cover_median():
    # Regression: a map starting above 0.5 used to report the clamped
    # 0.6-quantile (10.0) as the median and price expected_loss_at_median
    # at it. q* = 0.75 is inside the map, so only the median is uncovered.
    with pytest.raises(ValueError, match="does not cover the median"):
        mb.decision_from_distribution(
            {0.6: [10.0], 0.75: [12.0], 0.9: [20.0]},
            underage_cost=3.0,
            overage_cost=1.0,
        )
    # Symmetric case: a map ending below 0.5 clamped the median to its
    # highest supplied quantile. q* = 0.25 is inside the map.
    with pytest.raises(ValueError, match="does not cover the median"):
        mb.decision_from_distribution(
            {0.1: [1.0], 0.25: [2.0], 0.4: [3.0]},
            underage_cost=1.0,
            overage_cost=3.0,
        )
    # A map bracketing 0.5 without supplying it exactly interpolates.
    rep = mb.decision_from_distribution(
        {0.25: [8.0], 0.75: [12.0]},
        underage_cost=3.0,
        overage_cost=1.0,
    )
    assert rep.median[0] == pytest.approx(10.0)
    assert rep.quantity[0] == pytest.approx(12.0)


def test_groups_without_actual_raises():
    # Regression: groups= without actual= used to be silently ignored,
    # returning subgroup_summary=None with no warning.
    with pytest.raises(ValueError, match=r"groups= requires actual="):
        mb.decision_from_distribution(
            (np.array([10.0, 11.0]), np.array([1.0, 1.0])),
            underage_cost=3.0,
            overage_cost=1.0,
            groups=["a", "b"],
        )
    # The same call with actual= produces the subgroup summary.
    rep = mb.decision_from_distribution(
        (np.array([10.0, 11.0]), np.array([1.0, 1.0])),
        underage_cost=3.0,
        overage_cost=1.0,
        actual=np.array([10.5, 9.0]),
        groups=["a", "b"],
    )
    assert rep.subgroup_summary is not None
    assert rep.subgroup_summary.height == 2


def test_to_frame_accepts_auto_output():
    rep = mb.decision_from_distribution(
        (np.array([10.0, 11.0]), np.array([1.0, 2.0])),
        underage_cost=3.0,
        overage_cost=1.0,
    )
    # "auto" is the sibling result classes' default; polars is available.
    auto = rep.to_frame(output="auto")
    assert isinstance(auto, pl.DataFrame)
    assert auto.height == 2
    assert rep.to_frame().height == 2
    records = rep.to_frame(output="records")
    assert records[0]["median"] == pytest.approx(10.0)
    with pytest.raises(ValueError, match="output must be"):
        rep.to_frame(output="bogus")
