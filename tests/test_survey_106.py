"""Issue #106: design-based estimates for weighted, stratified, clustered samples."""

import numpy as np
import polars as pl
import pytest

import mboostrs as mb


def _issue_sample(seed=7):
    """Four strata of very different size, 20 PSUs each, equal sample shares."""
    rng = np.random.default_rng(seed)
    rows = []
    for s, mu, w in zip("ABCD", [40, 55, 70, 90], [2.0, 1.2, 0.6, 0.2], strict=True):
        for psu in range(20):
            effect = rng.normal(0, 8)
            for _ in range(25):
                rows.append({"sampling_stratum": s, "psu_id": f"{s}{psu:02d}",
                             "sample_weight": w,
                             "income_k": mu + effect + rng.normal(0, 12)})
    return pl.DataFrame(rows)


DESIGN = {"weights": "sample_weight", "strata": "sampling_stratum", "psu": "psu_id"}


def test_the_weighted_mean_targets_the_population_with_a_design_standard_error():
    df = _issue_sample()
    est = mb.survey_mean(df, "income_k", **DESIGN)
    w, y = df["sample_weight"].to_numpy(), df["income_k"].to_numpy()
    assert est.estimate == pytest.approx(np.sum(w * y) / np.sum(w))
    assert est.estimate == pytest.approx(51.29, abs=0.01)
    assert est.unweighted == pytest.approx(y.mean())
    row = est.rows[0]
    # Clustering makes the design standard error much larger than the
    # standard error of rows sampled one by one.
    assert row["se"] > 1.5 * row["iid_se"]
    assert row["design_effect"] == pytest.approx((row["se"] / row["iid_se"]) ** 2)
    assert est.design == {"n_strata": 4, "n_psu": 80, "df": 76,
                          "lonely_psu": "error", "n_lonely_strata": 0}
    lo, hi = est.interval
    assert lo < est.estimate < hi
    assert "unweighted" in est.describe()


def test_with_equal_weights_and_no_design_the_se_is_the_textbook_one():
    rng = np.random.default_rng(0)
    y = rng.normal(size=50)
    est = mb.survey_mean({"y": y, "w": np.ones(50)}, "y", weights="w")
    assert est.se == pytest.approx(y.std(ddof=1) / np.sqrt(50))
    assert est.rows[0]["design_effect"] == pytest.approx(1.0)


def test_the_design_standard_error_covers_in_repeated_samples():
    rng = np.random.default_rng(1)
    sizes = (40, 30, 20)
    population = []
    for h, n_psu in enumerate(sizes):
        for j in range(n_psu):
            effect = rng.normal(0, 6)
            population += [(h, j, 50 + 10 * h + effect + rng.normal(0, 10))
                           for _ in range(30)]
    population = np.array(population)
    truth = population[:, 2].mean()
    covered, estimates, ses = 0, [], []
    for _ in range(200):
        stratum, cluster, weight, y = [], [], [], []
        for h, n_psu in enumerate(sizes):
            for c, j in enumerate(rng.choice(n_psu, 6, replace=True)):
                rows = population[(population[:, 0] == h) & (population[:, 1] == j)]
                pick = rows[rng.choice(len(rows), 8, replace=False)]
                stratum += [h] * 8
                cluster += [c] * 8
                weight += [n_psu / 6 * len(rows) / 8] * 8
                y += list(pick[:, 2])
        est = mb.survey_mean({"y": y, "w": weight, "s": stratum, "p": cluster}, "y",
                             weights="w", strata="s", psu="p")
        lo, hi = est.interval
        covered += lo <= truth <= hi
        estimates.append(est.estimate)
        ses.append(est.se)
    assert 0.88 <= covered / 200 <= 0.99
    assert np.mean(ses) == pytest.approx(np.std(estimates), rel=0.2)


def test_domains_get_their_own_mean_over_the_whole_design():
    df = _issue_sample()
    est = mb.survey_mean(df, "income_k", **DESIGN, by="sampling_stratum")
    assert [row["domain"] for row in est.rows] == ["A", "B", "C", "D"]
    a = df.filter(pl.col("sampling_stratum") == "A")
    assert est.rows[0]["estimate"] == pytest.approx(a["income_k"].mean())
    assert all(row["se"] > 0 for row in est.rows)
    frame = est.to_frame(output="polars")
    assert frame.height == 4 and "design_effect" in frame.columns


def test_a_psu_label_is_read_within_its_stratum():
    df = _issue_sample().with_columns(pl.col("psu_id").str.slice(1).alias("psu_in_stratum"))
    nested = mb.survey_mean(df, "income_k", weights="sample_weight",
                            strata="sampling_stratum", psu="psu_in_stratum")
    full = mb.survey_mean(df, "income_k", **DESIGN)
    assert nested.design["n_psu"] == 80
    assert nested.se == pytest.approx(full.se)


def test_a_stratum_with_one_psu_is_refused_unless_told_how_to_treat_it():
    df = _issue_sample().with_columns(
        pl.when(pl.col("sampling_stratum") == "D").then(pl.lit("D00"))
        .otherwise(pl.col("psu_id")).alias("psu_id"))
    with pytest.raises(ValueError, match="single PSU"):
        mb.survey_mean(df, "income_k", **DESIGN)
    removed = mb.survey_mean(df, "income_k", **DESIGN, lonely_psu="remove")
    adjusted = mb.survey_mean(df, "income_k", **DESIGN, lonely_psu="adjust")
    assert removed.design["n_lonely_strata"] == 1
    assert adjusted.se > removed.se


def test_bad_weights_are_refused():
    with pytest.raises(ValueError, match="non-negative"):
        mb.survey_mean({"y": [1.0, 2.0], "w": [1.0, -1.0]}, "y", weights="w")
    with pytest.raises(ValueError, match="non-finite"):
        mb.survey_mean({"y": [1.0, np.nan], "w": [1.0, 1.0]}, "y", weights="w")


def test_survey_regression_gives_weighted_coefficients_and_sandwich_errors():
    rng = np.random.default_rng(3)
    df = _issue_sample().with_columns(pl.Series("x", rng.normal(size=2000)))
    df = df.with_columns((pl.col("income_k") + 3 * pl.col("x")).alias("income_k"))
    fit = mb.survey_regression(df, "income_k", ["x"], **DESIGN)
    w = df["sample_weight"].to_numpy()
    x = np.column_stack([np.ones(df.height), df["x"].to_numpy()])
    y = df["income_k"].to_numpy()
    beta = np.linalg.solve(x.T @ (x * w[:, None]), x.T @ (w * y))
    assert [fit.coef["(Intercept)"], fit.coef["x"]] == pytest.approx(beta.tolist())
    intercept = fit.coefficients[0]
    # The intercept carries the cluster effects; the slope varies within
    # clusters, so clustering costs it little.
    assert intercept["design_effect"] > 3
    assert fit.coefficients[1]["design_effect"] < 2
    assert fit.to_frame(output="polars").height == 2


def test_survey_regression_without_a_design_is_the_weighted_sandwich():
    rng = np.random.default_rng(4)
    n = 200
    x = rng.normal(size=n)
    y = 1 + 2 * x + rng.normal(size=n) * (1 + np.abs(x))
    w = rng.uniform(0.5, 2, n)
    fit = mb.survey_regression({"y": y, "x": x, "w": w}, "y", ["x"], weights="w")
    design = np.column_stack([np.ones(n), x])
    a = design.T @ (design * w[:, None])
    beta = np.linalg.solve(a, design.T @ (w * y))
    u = design * (w * (y - design @ beta))[:, None]
    meat = n / (n - 1) * (u - u.mean(axis=0)).T @ (u - u.mean(axis=0))
    cov = np.linalg.inv(a) @ meat @ np.linalg.inv(a)
    assert fit.coefficients[1]["se"] == pytest.approx(np.sqrt(cov[1, 1]))


def test_autofit_takes_sampling_weights():
    df = _issue_sample().with_columns(
        pl.Series("x", np.random.default_rng(5).normal(size=2000)))
    model = mb.autofit(df.select("income_k", "x"), "income_k",
                       weights=df["sample_weight"].to_numpy(), include_tree=False,
                       include_radial=False, max_mstop=200)
    assert model is not None


def test_the_guide_routes_survey_designs():
    guide = mb.agent.agent_guide("survey")
    for word in ("survey_mean", "survey_regression", "strata", "PSU", "weights"):
        assert word in guide
    assert '"survey"' in mb.agent.agent_guide()
