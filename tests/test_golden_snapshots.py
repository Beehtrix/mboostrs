"""Every model in `tests/golden/` still gives the outputs recorded there.

The refactoring plan (REFACTORING.md, Phase 0) makes these the safety net for
the clean-up: each refactoring phase must reproduce them to 1e-12. Only a pull
request that changes outputs on purpose rewrites them, with
`python tools/generate_golden.py`, and says so in its description.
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


@pytest.mark.parametrize("key", sorted(CASES))
def test_output_matches_snapshot(key):
    diff = golden_cases.compare(_recorded(key), golden_cases.run_case(CASES[key]))
    assert diff is None, f"{key} moved: {diff}"
