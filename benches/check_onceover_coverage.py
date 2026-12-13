"""Does onceover cover mboostrs' first-look data checks?

The first-look data checks are to live in onceover alone. Before mboostrs
drops its copies, this runs both on every bundled dataset in
``python/mboostrs/datasets/`` and on planted tables that raise each kind:

- mboostrs: the data-hygiene findings ``autospec`` attaches to its
  recommendation (``_autospec.hygiene_findings``), and the flagged hits of
  ``screen_discontinuities`` on the numeric predictors (``discontinuity`` when
  the hit is a typed jump, ``kink`` otherwise);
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
    "kinked_threshold": "y",
}

#: mboostrs hygiene kind -> onceover finding types or specification forms that report the same thing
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
    "discrete-under-float": {"heaping", "digit_preference", "categorical_role"},
    "integer-labels": {"categorical_role", "unordered_levels"},
    "response-sibling": {"functional", "affine", "arithmetic_identity", "predictive", "leakage_signature"},
    "discontinuity": {"step_discontinuity", "step_shape", "slope_break", "level_shift", "ordered_partition"},
    "kink": {"hinge_shape", "slope_break", "step_discontinuity", "level_shift"},
}

#: Kinds that describe mboostrs itself or echo the caller, not the data.
OUT_OF_SCOPE = {"large frame", "treatment"}


def profile_has(kind: str, prof: dict | None) -> bool:
    """Whether onceover's column profile carries the fact behind `kind`.

    Each rule is the same test mboostrs applies, read off the profile, so a
    `profile` verdict means onceover holds the fact and only lacks the finding.
    Kinds the profile can't decide (skewness, discontinuities, siblings) have
    no rule and fall through to `missing`.
    """
    if not prof:
        return False
    stats = prof.get("numeric_stats") or {}
    conc = prof.get("concentration") or {}
    rows = prof.get("n", 0)
    distinct = prof.get("distinct")
    is_float = str(prof.get("dtype", "")).lower().startswith("float")
    roles = {prof.get("card_role"), prof.get("semantic_role")}
    hints = set(prof.get("action_hints") or ())
    identifier = bool(roles & {"identifier", "unique", "free_text"})
    skew = stats.get("skewness")
    rules = {
        "constant": distinct is not None and distinct <= 1 or conc.get("top1_share", 0) >= 0.99,
        "empty": prof.get("null_fraction", 0) >= 1.0,
        "every value is missing": prof.get("null_fraction", 0) >= 1.0,
        "missing": prof.get("null_count", 0) > 0,
        # mboostrs: a text column with >= 90% distinct values, or an integer
        # column with >= 99%.
        "identifier": identifier or prof.get("distinct_ratio", 0) >= (0.99 if stats else 0.9),
        "unique-integer": identifier or prof.get("distinct_ratio", 0) >= 0.99,
        # mboostrs: at least 30% zeros and no negative values.
        "zero-inflated": bool(rows) and stats.get("zeros", 0) / rows >= 0.3 and stats.get("negatives", 1) == 0,
        # mboostrs: positive predictor skewness above 2.0 (added to onceover cards in 0.1.14).
        "right-skewed predictor": skew is not None and float(skew) > 2.0,
        # mboostrs: a float column with at most 3 distinct values.
        "few-valued": is_float and distinct is not None and distinct <= 3,
        "discrete-under-float": is_float and distinct is not None and distinct <= 3,
        "integer-labels": "treat_as_categorical" in hints and stats.get("integral") is True,
    }
    return bool(rules.get(kind, False))


def planted() -> dict[str, tuple]:
    """Small tables that each raise hygiene kinds the bundled data never does.

    Returns name -> (frame, response). `EXPECTED` lists what each must raise;
    `main()` fails if one doesn't, so a table that stops planting its kind is
    caught instead of quietly shrinking the coverage.
    """
    import polars as pl

    rng = np.random.default_rng(0)
    n = 600
    x = rng.uniform(0, 1, n)
    code = rng.choice(["a", "b", "c"], n)
    hygiene = pl.DataFrame(
        {
            "y": np.exp(1 + 2 * x + rng.normal(0, 0.6, n)),
            "x": x,
            "const": np.full(n, 3.0),
            "empty": pl.Series([None] * n, dtype=pl.Float64),
            "few": rng.choice([0.0, 1.0, 2.0], n),
            "halves": rng.choice([0.5, 1.5, 2.5], n),
            "skewed": rng.lognormal(0, 1.5, n),
            "code": code,
            "code_num": pl.Series(code).replace({"a": "1", "b": "2", "c": "3"}),
        }
    )
    # More levels than a categorical (12) and level means that don't move
    # smoothly from one label to the next, so they read as labels, not counts.
    level = rng.integers(1, 21, n)
    effect = rng.permutation(np.linspace(-3, 3, 21))
    labels = pl.DataFrame({"y": effect[level] + rng.normal(0, 0.5, n), "labels": level, "x": rng.uniform(0, 1, n)})
    s = rng.uniform(0, 1, n)
    step = pl.DataFrame({"y": s + 3.0 * (s > 0.5) + rng.normal(0, 0.3, n), "x": s, "z": rng.uniform(0, 1, n)})
    zero = pl.DataFrame(
        {"y": np.where(rng.uniform(size=n) < 0.5, 0.0, rng.poisson(3, n) + 1.0), "x": rng.uniform(0, 1, n)}
    )
    few = pl.DataFrame({"y": rng.choice([1.0, 2.0, 3.0], n), "x": rng.uniform(0, 1, n)})
    return {
        "planted_hygiene": (hygiene, "y"),
        "planted_labels": (labels, "y"),
        "planted_step": (step, "y"),
        "planted_zero_response": (zero, "y"),
        "planted_few_response": (few, "y"),
    }


#: (table, column, kind) that must be raised, or the check fails.
EXPECTED = {
    ("planted_hygiene", "const", "constant"),
    ("planted_hygiene", "empty", "empty"),
    ("planted_hygiene", "halves", "discrete-under-float"),
    ("planted_hygiene", "few", "discrete-under-float"),
    ("planted_hygiene", "skewed", "right-skewed predictor"),
    ("planted_hygiene", "y", "right-skewed"),
    ("planted_hygiene", "code_num", "duplicate-encoding"),
    ("planted_labels", "labels", "integer-labels"),
    ("planted_step", "x", "discontinuity"),
    ("planted_zero_response", "y", "zero-inflated"),
    ("planted_few_response", "y", "few-valued"),
    ("kinked_threshold", "x0", "kink"),
}


def mboostrs_findings(data, response: str, *, baseline_hygiene: list[dict] | None = None) -> list[dict]:
    out = []
    if hasattr(mb, "autospec"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rec = mb.autospec(data, response, budget=0)
        for f in rec.hygiene:
            out.append({"column": f.column, "kind": f.kind, "detail": f.detail})
    elif baseline_hygiene is not None:
        # Phase 5 (0.3.0) removed mb.autospec and its hygiene_findings; replay
        # the frozen 0.2.15 hygiene rows recorded in the baseline artifact.
        for f in baseline_hygiene:
            if f["kind"] not in {"discontinuity", "kink"}:
                out.append({"column": f["column"], "kind": f["kind"], "detail": f.get("detail", "")})
    numeric = [c for c in data.columns if c != response and data[c].dtype.is_numeric()]
    if numeric and data[response].dtype.is_numeric() and data.drop_nulls().height >= 80:
        frame = data.select([response, *numeric]).drop_nulls()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            hits = mb.screen_discontinuities(
                frame, frame[response].to_numpy(), response=response, columns=numeric, seed=0
            )
        # A flagged hit with a typed jump is a step; without one it is a change
        # the screen can't call a step, such as a kink. One row per column set.
        seen = set()
        for hit in hits:
            if not hit.flagged:
                continue
            key = ",".join(hit.columns)
            kind = "discontinuity" if hit.typed_jump else "kink"
            if (key, kind) not in seen:
                seen.add((key, kind))
                out.append({"column": key, "kind": kind, "detail": f"z={float(hit.z):.1f}"})
    return out


def onceover_findings(data, response: str) -> tuple[list[dict], dict]:
    import onceover

    report = onceover.profile(data, target=response)
    payload = json.loads(report.to_json())
    out = []
    for row in payload.get("findings") or []:
        subj = row.get("subject") or {}
        cols = subj.get("columns") or []
        spec = row.get("specification") or {}
        form = spec.get("form")
        out.append(
            {
                "type": row["type"],
                "form": form,
                "category": row.get("category"),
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
    # Every column of the mboostrs finding must be in the onceover finding: a
    # kink between two predictors isn't covered by a level shift of one of
    # them over time.
    if any((o["type"] in wanted or o.get("form") in wanted) and cols <= set(o["columns"]) for o in theirs):
        return "finding"
    if any(profile_has(kind, profiles.get(c)) for c in cols):
        return "profile"
    return "missing"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--baseline",
        type=Path,
        default=Path("docs/benchmarks/onceover_coverage.json"),
        help="Recorded 0.2.15 coverage JSON supplying pre-removal autospec hygiene rows.",
    )
    args = parser.parse_args()
    import onceover

    baseline_ds = {}
    if args.baseline.exists():
        baseline_ds = json.loads(args.baseline.read_text()).get("datasets", {})

    per_dataset = {}
    kinds: dict[str, dict[str, int]] = {}
    onceover_types: set[str] = set()
    tables = {name: (getattr(mb.datasets, name)(), response) for name, response in RESPONSES.items()}
    tables.update(planted())
    raised = set()
    for name, (data, response) in tables.items():
        base_rows = (baseline_ds.get(name) or {}).get("mboostrs_findings")
        ours = mboostrs_findings(data, response, baseline_hygiene=base_rows)
        theirs, profiles = onceover_findings(data, response)
        onceover_types |= {o["type"] for o in theirs}
        onceover_types |= {f"{o['type']}:{o['form']}" for o in theirs if o.get("form")}
        rows = []
        for f in ours:
            raised |= {(name, col, f["kind"]) for col in f["column"].split(",")}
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
    not_raised = sorted(EXPECTED - raised)
    if not_raised:
        print("planted kinds that mboostrs did not raise:", not_raised, file=sys.stderr)
        return 1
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
