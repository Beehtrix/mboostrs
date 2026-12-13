"""Every model in `tests/golden/` still gives the outputs recorded there.

They are the safety net for refactoring: a refactoring pull request must
reproduce them (strings and integers exactly, floats to the tolerance
`golden_cases` explains). Only a pull request that changes outputs on purpose
rewrites them, with `python tools/generate_golden.py`, and says so in its
description.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import golden_cases

GOLDEN = Path(__file__).resolve().parent / "golden"
CASES = golden_cases.all_cases()


def _recorded(key: str):
    path = GOLDEN / f"{key.split('/', 1)[0]}.json"
    return json.loads(path.read_text()).get(key) if path.exists() else None


def test_every_case_has_a_snapshot_and_every_snapshot_a_case():
    recorded = set()
    for path in GOLDEN.glob("*.json"):
        recorded |= set(json.loads(path.read_text()))
    assert recorded == set(CASES)


def test_every_known_error_is_a_case_recorded_as_an_error():
    for key in golden_cases.KNOWN_ERRORS:
        assert key in CASES
        recorded = _recorded(key)
        assert recorded is not None and recorded["status"] == "error", (
            f"{key} is listed as a known bug but its snapshot is not an error; remove it from KNOWN_ERRORS"
        )


def test_compare_recurses_into_mappings_and_uses_the_tolerance():
    compare = golden_cases.compare
    want = {"status": "ok", "predict": {"mu": [146.07445398222166], "sigma": [1.0]}}
    near = {"status": "ok", "predict": {"mu": [146.07445398222512], "sigma": [1.0]}}
    far = {"status": "ok", "predict": {"mu": [146.0745], "sigma": [1.0]}}
    assert compare(want, near) is None
    assert compare(want, far).startswith("predict.mu[0]:")
    assert compare({"selected": ["bbs(x)"]}, {"selected": ["bbs(z)"]}) is not None
    assert compare({"mstop": [40]}, {"mstop": [41]}) is not None


def test_only_the_reml_interval_has_a_looser_tolerance():
    compare = golden_cases.compare
    key = "uncertainty/autofit_bodyfat/reml"
    assert set(golden_cases.CASE_RTOL) == {key} and key in CASES
    want = {"std": [3.156141079837917, 3.706595102835472]}
    on_ci = {"std": [3.1561350953993283, 3.706632553124229]}
    moved = {"std": [3.156141079837917, 3.7075]}
    assert compare(want, on_ci, rtol=golden_cases.rtol_for(key)) is None
    assert compare(want, moved, rtol=golden_cases.rtol_for(key)) is not None
    assert compare(want, on_ci) is not None


def test_an_unlisted_exception_fails_instead_of_being_recorded():
    def broken():
        raise ImportError("no module named mboostrs.renamed")

    with pytest.raises(golden_cases.UnexpectedCaseError, match="renamed"):
        golden_cases.run_case("boost/Gaussian/glm/m80_nu01", broken)


@pytest.mark.parametrize("key", sorted(CASES))
def test_output_matches_snapshot(key):
    diff = golden_cases.compare(
        _recorded(key), golden_cases.run_case(key, CASES[key]), rtol=golden_cases.rtol_for(key))
    assert diff is None, f"{key} moved: {diff}"
