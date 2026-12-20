"""#146: column_screen measured no curve for a two-valued column whose larger
value holds most rows, so insights() dropped binary and two-level columns and
could return an empty list for a table with large group differences."""

import warnings

import numpy as np
import polars as pl
import pytest

import mboostrs
from mboostrs.terms import column_screen


def _trial(seed=2402, n=20000):
    rng = np.random.default_rng(seed)
    high = rng.integers(0, 2, n)
    treated = rng.integers(0, 2, n)
    base = np.where(high, 0.40, 0.05)
    odds = base / (1 - base) * np.where(treated, 2.0, 1.0)
    event = (rng.random(n) < odds / (1 + odds)).astype(int)
    return pl.DataFrame({"arm": np.where(treated, "treatment", "control"),
                         "stratum": np.where(high, "high", "low"),
                         "event": event})


@pytest.mark.parametrize("share", [0.3, 0.5, 0.7, 0.9])
def test_a_two_valued_column_gets_its_curve(share):
    rng = np.random.default_rng(1)
    n = 5000
    x = (rng.random(n) < share).astype(float)
    frame = pl.DataFrame({"x": x, "y": 0.5 * x + rng.normal(size=n)})
    row = column_screen(frame, "y").row(0, named=True)
    assert row["curve_r2"] > 0.9 * row["linear_r2"]
    assert row["hint"] != "none"


def test_a_categorical_column_is_read_by_level():
    rng = np.random.default_rng(3)
    n = 3000
    level = rng.integers(0, 3, n)
    frame = pl.DataFrame({"g": np.array(["a", "b", "c"])[level],
                          "y": np.array([0.0, 2.0, 0.5])[level] + rng.normal(size=n)})
    row = column_screen(frame, "y").row(0, named=True)
    assert row["curve_r2"] >= row["linear_r2"] - 1e-3
    assert row["hint"] == "levels"


def test_insights_reports_both_columns_of_a_binary_trial():
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        found = mboostrs.insights(_trial(), "event")
    terms = {f.evidence.get("term") for f in found if f.basis == "measured"}
    assert {"bols(arm)", "bols(stratum)"} <= terms
