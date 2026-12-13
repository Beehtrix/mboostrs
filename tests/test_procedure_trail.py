"""PR 1 scaffolding for the unified modelling procedure (issue #474).

Covers the decision-trail schema, the ``DecisionTrail`` builder, the seeding
streams, the ``fit``/``Fit``/``report`` skeleton, and the export wiring
(shadowing ``mboostrs.report``). Pure Python; nothing here touches the Rust
extension beyond what ``autospec``/``gamboost`` do already.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

import mboostrs as mb


def _gaussian_data(n: int = 200, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    x3 = rng.normal(size=n)
    y = 1.0 + 0.5 * x1 - 0.3 * x2 + rng.normal(scale=0.5, size=n)
    return {"y": y, "x1": x1, "x2": x2, "x3": x3}


def _section5_trail() -> dict:
    """The abridged example trail from section 5 of the design note."""
    return {
        "schema_version": "1.0",
        "provenance": {"mboostrs": "0.x", "git_sha": "660f1ce", "seed": 1, "blas_threads": 1},
        "data": {"n": 1254, "response": "y", "columns": {"x1": "numeric", "school": "group"}},
        "folds": {"scheme": "grouped", "K": 5, "R": 1, "hash": "9f2c..."},
        "criterion": "oof_log_score",
        "steps": [
            {
                "step": 2,
                "decision": "family",
                "incumbent": "Gaussian",
                "candidates": [
                    {"spec": "Gaussian", "score": 1.412, "status": "ok"},
                    {"spec": "StudentT", "score": 1.371, "d": -0.041, "se": 0.012, "status": "ok"},
                    {"spec": "GammaLSS", "score": None, "status": "failed",
                     "reason": "PanicException: digamma(0)"},
                ],
                "threshold": 1.38,
                "adopted": "StudentT",
                "rule": "d < -c_m*SE, m=2",
            },
            {
                "step": 5,
                "decision": "scale_equation",
                "incumbent": "sigma ~ 1",
                "candidates": [{"spec": "sigma ~ bbs(x1)", "d": -0.006, "se": 0.009}],
                "adopted": None,
                "reason": "tie: |d| <= SE, kept simpler",
            },
            {
                "step": "7b",
                "decision": "reference_gap",
                "reference": "btree(all, depth=4)",
                "d": 0.003,
                "se": 0.010,
                "verdict": "no_gap",
            },
        ],
        "final": {
            "formula": "y ~ bbs(x1) + bols(school)",
            "family": "StudentT",
            "mstop": 412,
        },
        "uncertainty": {
            "method": "stability",
            "B": 100,
            "pi_thr": 0.75,
            "terms": [{"term": "bbs(x1)", "pi": 0.98}, {"term": "bols(x2)", "pi": 0.41}],
            "expected_false_selections_bound": 0.8,
        },
        "budget": {"setting": "standard", "spent": 1.9e7, "degradations": []},
    }


# -- exports ---------------------------------------------------------------


# -- schema ----------------------------------------------------------------


def test_section5_example_validates_against_the_schema():
    try:
        import jsonschema
    except ImportError:
        pytest.skip("jsonschema not installed")
    import pathlib

    schema = json.loads(
        pathlib.Path("docs/schemas/decision_trail.schema.json").read_text()
    )
    jsonschema.validate(_section5_trail(), schema)


def test_schema_pins_the_required_top_level_keys():
    schema = json.load(open("docs/schemas/decision_trail.schema.json"))
    required = set(schema["required"])
    assert {
        "schema_version",
        "provenance",
        "data",
        "folds",
        "criterion",
        "steps",
        "final",
        "uncertainty",
        "budget",
    } <= required


# -- DecisionTrail builder -------------------------------------------------


# -- seeding ---------------------------------------------------------------


# -- fit / Fit / report ----------------------------------------------------


# -- stage 0: inputs (docs/design/procedure-stages.md, first PR) ----------


# -- D10 Anchor 5: data/schema/environment lock & C12-Py submodules --------


def test_c12_submodule_namespaces_and_diagnostics_all():
    import types

    for mod_name in ("families", "learners", "causal", "conformal", "diagnostics", "quantile"):
        submod = getattr(mb, mod_name)
        assert isinstance(submod, types.ModuleType), f"mb.{mod_name} is not a module"
        # Since 0.3.0 `causal` holds names that are not at the top level, so
        # it is listed in __all__; the others only group top-level names.
        assert (mod_name in mb.__all__) == (mod_name in mb._PUBLIC_SUBMODULES)

    assert hasattr(mb.diagnostics, "__all__")
    for name in mb.diagnostics.__all__:
        assert hasattr(mb.diagnostics, name)
    assert hasattr(mb.causal, "aipw")
    assert hasattr(mb.conformal, "conformal_interval")
    assert hasattr(mb.quantile, "quantile_boost")
