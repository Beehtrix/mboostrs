"""Models saved by the released 0.2.15 package keep loading and predicting.

The fixtures in `tests/data/pickles_0_2_15/` were written once by
`tools/make_pickle_fixtures.py` with mboostrs 0.2.15, before Phase 4 of the
refactoring plan merges the two boosted-model classes. They are never
regenerated: a pickle or a `save_model` file from the release is what users
already have on disk.
"""

from __future__ import annotations

import json
import pickle
import warnings
from pathlib import Path

import numpy as np
import pytest

import mboostrs as mb

DATA = Path(__file__).parent / "data" / "pickles_0_2_15"
EXPECTED = json.loads((DATA / "expected.json").read_text())
NAMES = sorted(EXPECTED)


def _frame():
    raw = json.loads((DATA / "data.json").read_text())
    return {k: np.asarray(v) for k, v in raw.items()}


def _load(name, how):
    if how == "pickle":
        return pickle.loads((DATA / f"{name}.pkl").read_bytes())
    return mb.load_model(DATA / f"{name}.mbm")


@pytest.mark.parametrize("how", ["pickle", "save_model"])
@pytest.mark.parametrize("name", NAMES)
def test_a_0_2_15_model_loads_and_predicts_the_same(name, how):
    want = EXPECTED[name]
    model = _load(name, how)
    assert model.mstop == want["mstop"]
    np.testing.assert_allclose(np.ravel(model.fitted_), want["fitted"], rtol=1e-12, atol=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        got = np.ravel(model.predict(_frame()))
    np.testing.assert_allclose(got, want["predict"], rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("name", NAMES)
def test_a_0_2_15_model_keeps_its_coefficients_and_selection(name):
    model = _load(name, "pickle")
    assert len(model.selected) == EXPECTED[name]["mstop"]
    assert model.coef()
