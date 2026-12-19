"""Competing risks: cumulative incidence and cause-specific Cox (#91)."""

import json

import numpy as np
import polars as pl
import pytest

import mboostrs as mb


def _ward(seed=7, n=6000):
    """The issue's ward: discharge doubled by treatment, death hazard unchanged,
    administrative censoring at day 30."""
    rng = np.random.default_rng(seed)
    trt = rng.integers(0, 2, n)
    t_death = rng.exponential(50, n)
    t_dis = rng.exponential(1 / np.where(trt == 1, 0.10, 0.05))
    t = np.minimum(np.minimum(t_death, t_dis), 30.0)
    ev = np.where(t == 30.0, 0, np.where(t_death < t_dis, 1, 2))
    return pl.DataFrame({"treated": trt.astype(float), "days": t, "event": ev})


def _true_death_cif(discharge_rate, horizon=30.0, death_rate=1 / 50):
    total = death_rate + discharge_rate
    return death_rate / total * (1 - np.exp(-total * horizon))


@pytest.fixture(scope="module")
def cif():
    return mb.cumulative_incidence(_ward(), "days", "event", by="treated", times=(7, 30))


def test_cumulative_incidence_recovers_the_truth_and_not_one_minus_km(cif):
    rows = {(r["group"], r["cause"], r["time"]): r for r in cif.table}
    for group, rate in ((0.0, 0.05), (1.0, 0.10)):
        row = rows[(group, 1, 30.0)]
        truth = _true_death_cif(rate)
        assert row["lower"] < truth < row["upper"]
        assert row["one_minus_km"] > 0.4
    assert set(cif.causes) == {1, 2}
    assert "one minus Kaplan-Meier" in cif.describe()


def test_the_difference_between_arms_has_an_interval(cif):
    death = [d for d in cif.differences if d["cause"] == 1 and d["time"] == 30.0][0]
    truth = _true_death_cif(0.10) - _true_death_cif(0.05)
    assert death["lower"] < truth < death["upper"] < 0


def test_incidences_and_survival_add_up():
    res = mb.cumulative_incidence(_ward(n=2000), "days", "event", n_boot=20,
                                  times=(5, 10, 29.9))
    by_time = {}
    for row in res.table:
        by_time.setdefault(row["time"], 0.0)
        by_time[row["time"]] += row["incidence"]
    assert all(0 < v < 1 for v in by_time.values())
    assert list(by_time.values()) == sorted(by_time.values())


def test_cause_specific_cox_gives_hazard_ratios_with_standard_errors():
    df = _ward()
    death = mb.cause_specific_cox(df, "days", "event", ["treated"], cause=1)
    row = death.table[0]
    assert row["lower"] < 1.0 < row["upper"]
    assert 0.03 < row["standard_error"] < 0.1
    discharge = mb.cause_specific_cox(df, "days", "event", "treated", cause=2).table[0]
    assert discharge["lower"] < 2.0 < discharge["upper"]
    # Close to the standard error of a log rate ratio from the event counts.
    events = df.group_by("treated").agg((pl.col("event") == 2).sum()).to_numpy()[:, 1]
    assert discharge["standard_error"] == pytest.approx(np.sqrt(np.sum(1 / events)), rel=0.1)
    assert "cumulative_incidence" in death.describe()


def test_cox_coverage_over_repeated_samples():
    covered = 0
    for seed in range(40):
        row = mb.cause_specific_cox(_ward(seed=seed, n=1500), "days", "event",
                                    ["treated"], cause=2).table[0]
        covered += row["lower"] < 2.0 < row["upper"]
    assert covered >= 35


def test_input_checks_and_exports(cif):
    df = _ward(n=300)
    with pytest.raises(ValueError, match="no event"):
        mb.cumulative_incidence(df.with_columns(pl.lit(0).alias("event")), "days", "event")
    with pytest.raises(ValueError, match="cause"):
        mb.cause_specific_cox(df, "days", "event", ["treated"], cause=3)
    json.dumps(cif.to_dict())
    assert cif.to_frame(output="polars").height == 8
    json.dumps(mb.cause_specific_cox(df, "days", "event", ["treated"]).to_dict())
