"""Check the refactoring plan's Decision 5: does onceover cover mboostrs' data checks?

REFACTORING.md moves first-look data checks out of mboostrs and into
onceover. Before mboostrs drops its copies, this runs both on every bundled
dataset in ``python/mboostrs/datasets/``:

- mboostrs: the data-hygiene findings ``autospec`` attaches to its
  recommendation (``_autospec.hygiene_findings``), and
  ``screen_discontinuities`` on the numeric predictors;
- onceover: ``onceover.profile(data, target=response)`` with its default
  detectors.

Each mboostrs finding is matched to the onceover finding types that report the
same thing about the same column (``FINDING_TYPES`` below, one line per mboostrs
kind), or to the fact in onceover's column profile that the check reads. A
finding onceover misses on some dataset is a gap the plan ports into onceover
before mboostrs drops its copy.

    python benches/check_onceover_coverage.py --out docs/benchmarks/onceover_coverage.json
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

import mboostrs as mb

#: dataset loader name -> response column
RESPONSES = {
    "bank_funding": "deposits",
    "bank_funding_annual": "dep",
    "bodyfat": "DEXfat",
    "deposit_market": "deposits",
    "dutchboys": "bmi",
    "fdic_bank_yearend": "DEP",
    "hip_county": "le_raceadj_q1_M",
    "hip_cz": "le_raceadj_q1_M",
    "india": "stunting",
    "iris": "Sepal.Length",
    "motorcycle": "accel",
    "munich_rent": "rent",
    "polio": "cases",
    "resp_inf": "resp",
    "usmacro": "realgdp",
    "wpbc": "time",
    "planted": "y",
}

#: mboostrs hygiene kind -> onceover finding types that report the same thing
FINDING_TYPES = {
    "constant": {"value_concentration", "modal_share"},
    "empty": {"missing_values"},
    "every value is missing": {"missing_values"},
    "missing": {"missing_values", "predictable_missingness", "sentinel_values"},
    "identifier": {"identifier_role", "uniqueness"},
    "unique-integer": {"identifier_role", "uniqueness"},
    "duplicate-encoding": {"duplicate_encoding"},
    "zero-inflated": {"boundary_mass", "value_concentration", "modal_share", "spike_cells"},
    "right-skewed": {"outcome_distribution", "extreme_value"},
    "right-skewed predictor": {"extreme_value"},
    "few-valued": {"categorical_role", "value_concentration"},
    "discrete-under-float": {"heaping", "digit_preference"},
    "integer-labels": {"categorical_role"},
    "response-sibling": {"functional", "affine", "arithmetic_identity", "predictive", "leakage_signature"},
    "discontinuity": {"step_discontinuity", "slope_break", "level_shift", "ordered_partition"},
}

#: Kinds that describe mboostrs itself or echo the caller, not the data.
OUT_OF_SCOPE = {"large frame", "treatment"}


def profile_has(kind: str, prof: dict | None) -> bool:
    """Whether onceover's column profile carries the fact behind `kind`."""
    if not prof:
        return False
    stats = prof.get("numeric_stats") or {}
    conc = prof.get("concentration") or {}
    roles = {prof.get("card_role"), prof.get("semantic_role")}
    # onceover calls a near-unique string column free text rather than an
    # identifier; either way the advice is the same: don't model it as a factor.
    unique = bool(roles & {"identifier", "unique", "free_text"})
    rules = {
        "constant": prof.get("distinct", 2) <= 1 or conc.get("top1_share", 0) >= 0.99,
        "empty": prof.get("null_fraction", 0) >= 1.0,
        "every value is missing": prof.get("null_fraction", 0) >= 1.0,
        "missing": prof.get("null_count", 0) > 0,
        "identifier": unique or prof.get("distinct_ratio", 0) >= 0.999,
        "unique-integer": unique or prof.get("distinct_ratio", 0) >= 0.999,
        "zero-inflated": stats.get("zeros", 0) > 0,
        "right-skewed": bool(stats) and stats.get("mean", 0) > stats.get("q50", 0),
        "right-skewed predictor": bool(stats) and stats.get("mean", 0) > stats.get("q50", 0),
        "few-valued": "distinct" in prof,
        "discrete-under-float": stats.get("integral") is True,
        "integer-labels": prof.get("card_role") == "categorical" and stats.get("integral") is True,
    }
    return bool(rules.get(kind, False))


def planted():
    """A table with one column per hygiene kind the bundled data never raises."""
    import numpy as np
    import polars as pl

    rng = np.random.default_rng(0)
    n = 400
    x = rng.uniform(0, 1, n)
    code = rng.choice(["a", "b", "c"], n)
    return pl.DataFrame(
        {
            "y": np.exp(1 + 2 * x + (x > 0.5) * 1.5 + rng.normal(0, 0.6, n)),
            "x": x,
            "const": np.full(n, 3.0),
            "empty": pl.Series([None] * n, dtype=pl.Float64),
            "few": rng.choice([0.0, 1.0, 2.0], n),
            "halves": np.round(rng.uniform(0, 10, n) * 2) / 2,
            "labels": rng.integers(1, 6, n),
            "zeros": np.where(rng.uniform(size=n) < 0.7, 0.0, rng.exponential(3, n)),
            "skewed": rng.lognormal(0, 1.5, n),
            "code": code,
            "code_num": pl.Series(code).replace({"a": "1", "b": "2", "c": "3"}),
        }
    )


def mboostrs_findings(data, response: str) -> list[dict]:
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rec = mb.autospec(data, response, budget=0)
    for f in rec.hygiene:
        out.append({"column": f.column, "kind": f.kind, "detail": f.detail})
    numeric = [c for c in data.columns if c != response and data[c].dtype.is_numeric()]
    if numeric and data[response].dtype.is_numeric() and data.drop_nulls().height >= 80:
        frame = data.select([response, *numeric]).drop_nulls()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            hits = mb.screen_discontinuities(
                frame, frame[response].to_numpy(), response=response, columns=numeric, seed=0
            )
        for hit in hits:
            if hit.flagged and hit.typed_jump:
                out.append(
                    {
                        "column": ",".join(hit.columns),
                        "kind": "discontinuity",
                        "detail": f"typed jump, z={float(hit.z):.1f}",
                    }
                )
    return out


def onceover_findings(data, response: str) -> tuple[list[dict], dict]:
    import onceover

    report = onceover.profile(data, target=response)
    frame = report.findings_frame() if callable(report.findings_frame) else report.findings_frame
    out = []
    for row in frame.to_dicts():
        cols = row.get("columns") or []
        out.append(
            {
                "type": row["type"],
                "category": row["category"],
                "columns": list(cols) if not isinstance(cols, str) else [cols],
            }
        )
    columns = report.columns() if callable(report.columns) else report.columns
    return out, columns


def coverage(finding: dict, theirs: list[dict], profiles: dict) -> str:
    """`finding` (onceover reports a finding on the column), `profile` (the
    fact is in onceover's column profile, one comparison away), `out of scope`
    or `missing`."""
    kind = finding["kind"]
    if kind in OUT_OF_SCOPE:
        return "out of scope"
    cols = set(finding["column"].split(","))
    wanted = FINDING_TYPES.get(kind, set())
    if any(o["type"] in wanted and cols & set(o["columns"]) for o in theirs):
        return "finding"
    if any(profile_has(kind, profiles.get(c)) for c in cols):
        return "profile"
    return "missing"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    import onceover

    per_dataset = {}
    kinds: dict[str, dict[str, int]] = {}
    onceover_types: set[str] = set()
    for name, response in RESPONSES.items():
        data = planted() if name == "planted" else getattr(mb.datasets, name)()
        ours = mboostrs_findings(data, response)
        theirs, profiles = onceover_findings(data, response)
        onceover_types |= {o["type"] for o in theirs}
        rows = []
        for f in ours:
            how = coverage(f, theirs, profiles)
            rows.append({**f, "onceover": how})
            k = kinds.setdefault(f["kind"], {"raised": 0, "finding": 0, "profile": 0, "missing": 0, "out of scope": 0})
            k["raised"] += 1
            k[how] += 1
        per_dataset[name] = {
            "response": response,
            "rows": data.height,
            "mboostrs_findings": rows,
            "onceover_findings": len(theirs),
        }
        print(
            name,
            len(ours),
            "mboostrs findings;",
            {h: sum(r["onceover"] == h for r in rows) for h in ("finding", "profile", "missing")},
            flush=True,
        )
    missing = sorted(k for k, v in kinds.items() if v["missing"])
    payload = {
        "versions": {
            "mboostrs": mb.__version__,
            "onceover": onceover.__version__ if hasattr(onceover, "__version__") else "unknown",
        },
        "kinds": kinds,
        "kinds_onceover_misses_at_least_once": missing,
        "onceover_types_seen": sorted(onceover_types),
        "datasets": per_dataset,
    }
    args.out.write_text(json.dumps(payload, indent=1, default=lambda o: float(np.asarray(o))) + "\n")
    print(json.dumps({k: payload[k] for k in ("kinds", "kinds_onceover_misses_at_least_once")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
