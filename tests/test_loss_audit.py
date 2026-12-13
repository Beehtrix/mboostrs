"""Resampling boundaries of the development-only loss audit."""

import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benches"))
import audit_realdata_losses as audit
from audit_refit_conditioning import duplicate_predictors


@pytest.mark.parametrize("n", [100, 8192, 11934])
def test_outer_test_rows_never_enter_audit(n):
    order = np.random.default_rng(0).permutation(n)
    indices = audit.training_indices(n, 0)
    np.testing.assert_array_equal(indices, order[:int(0.8 * n)][:5000])
    outer_test = order[int(0.8 * n):]
    assert not np.intersect1d(indices, outer_test).size
    parts = list(audit.audit_partitions(len(indices), 3, 0))
    np.testing.assert_array_equal(np.sort(np.concatenate([h for _, h in parts])),
                                  np.arange(len(indices)))
    for fitting, held in parts:
        assert not np.intersect1d(fitting, held).size
        assert len(fitting) + len(held) == len(indices)


def test_invalid_predictions_are_not_successes():
    with pytest.raises(ValueError, match="finite"):
        audit.score_predictions(np.array([1., 2.]), np.array([1., np.nan]))


def test_spline_ablation_preserves_other_arguments():
    formula = "y ~ bbs(x, df=4) + bbs(z, knots=10, df=3) + bols(a)"
    assert audit.with_knots(formula, 40) == (
        "y ~ bbs(x, df=4, knots=40) + bbs(z, df=3, knots=40) + bols(a)")


def test_deduplication_uses_predictors_only_and_requires_exact_equality():
    frame = pl.DataFrame({"a": [1., 2., 3.], "b": [1., 2., 3.],
                          "c": [1., 2., 3.00000001], "y": [1., 2., 3.]})
    assert duplicate_predictors(frame, "y") == {"b": "a"}
