"""screen_discontinuities takes the target by column name (issue #103)."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

import mboostrs as mb


def _exam():
    rng = np.random.default_rng(7)
    x = rng.normal(60, 15, 2000)
    return pl.DataFrame({"exam_score": x,
                         "outcome": 40 + 0.3 * (x - 60) + 3.6 * (x >= 60)
                         + rng.normal(0, 5, 2000)})


def test_a_column_name_reads_the_column_and_drops_it_from_the_predictors():
    df = _exam()
    by_name = mb.screen_discontinuities(df, "outcome")
    by_array = mb.screen_discontinuities(df, df["outcome"].to_numpy(), response="outcome")
    assert by_name[0].columns == ("exam_score",)
    assert by_name[0].z == pytest.approx(by_array[0].z)
    assert all("outcome" not in hit.columns for hit in by_name)


def test_errors_say_what_the_target_should_be():
    df = _exam()
    with pytest.raises(ValueError, match="'nope' is not a column of data"):
        mb.screen_discontinuities(df, "nope")
    with pytest.raises(TypeError, match="column name or numeric values"):
        mb.screen_discontinuities(df, ["a"] * df.height)
    with pytest.raises(ValueError, match="different columns"):
        mb.screen_discontinuities(df, "outcome", response="exam_score")
