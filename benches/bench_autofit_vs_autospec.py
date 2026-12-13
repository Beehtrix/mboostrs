"""Compare `autofit` with the `autospec` search before either is retired.

The 0.3.0 clean-up keeps one automatic fit. Which one is decided by this run:
if `autospec` with ``search="fast"`` beats `autofit` on more than half the
tables, `autofit` absorbs what makes it win; otherwise the `autospec` search
is retired. Nothing is deleted before it has run. The three arms, on the same
splits:

- `autofit`: ``mb.autofit(train, "y", surrogate="none", folds=5, seed=SEED)``,
  the arm of ``bench_frontier_fresh_heldout.py``;
- `autospec_fast` and `autospec_exhaustive`: the legacy ``mb.fit`` with
  ``search="fast"`` and ``search="exhaustive"``, which runs `autospec` at the
  "standard" budget and fits its recommendation.

Tables: the 55 of ``fresh_heldout`` (split and seed of
``bench_frontier_fresh_heldout.py``) and the 6 OpenML tables of the Kumo study
(``bench_kumo_lead.TASKS``, its seed-5000 split). Loss is test MSE for
regression and log loss for binary targets.

The rule fixed in the plan: if `autospec_fast` has lower held-out loss than
`autofit` on more than half the tables, `autofit` absorbs it as its first
stage; otherwise the `autospec` search is retired.

    python benches/fresh_heldout/prep.py                       # the 55 tables
    python benches/bench_autofit_vs_autospec.py prep-kumo       # the 6 tables
    python benches/bench_autofit_vs_autospec.py run --shard 0/8 --out shard0.jsonl
    python benches/bench_autofit_vs_autospec.py analyze shard*.jsonl --out result.json

The run that decided it is in ``benches/autofit_vs_autospec/``: per-table rows
and the summary. On 62 tables `autospec_fast` beat `autofit` on 24 of 61 it
completed and `autospec_exhaustive` on 14 of 59, so the `autospec` search was
retired in 0.3.0. The two `autospec` arms need mboostrs 0.2.x to run again.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from concurrent.futures import as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FRESH_DATA = ROOT / "benches/fresh_heldout/data"
KUMO_DATA = ROOT / "benches/.cache/autofit_vs_autospec/kumo_data"
FRESH_SEED = 7000
KUMO_SEED = 5000
KUMO_TASKS = {
    "44957": "airfoil_self_noise",
    "44980": "kin8nm",
    "44977": "california_housing",
    "44971": "white_wine",
    "44973": "grid_stability",
    "44976": "sarcos",
}
ARMS = ("autofit", "autospec_fast", "autospec_exhaustive")


def prep_kumo() -> None:
    import pandas as pd
    import polars as pl
    from sklearn.datasets import fetch_openml

    KUMO_DATA.mkdir(parents=True, exist_ok=True)
    tasks = []
    for did, name in KUMO_TASKS.items():
        b = fetch_openml(
            data_id=int(did), as_frame=True, parser="auto", data_home=str(KUMO_DATA.parent / "openml_cache")
        )
        X, y = b.data, pd.Series(b.target)
        keep = y.notna().to_numpy()
        X, y = X[keep], y[keep].astype(float)
        cols, cats = {}, []
        for i, col in enumerate(X.columns):
            s = X[col]
            if not pd.api.types.is_numeric_dtype(s) or s.dtype == bool:
                cols[f"c{i}"] = pl.Series(f"c{i}", [None if pd.isna(v) else str(v) for v in s], dtype=pl.Utf8)
                cats.append(f"c{i}")
            else:
                cols[f"c{i}"] = s.astype(float).to_numpy()
        cols["y"] = y.to_numpy()
        pl.DataFrame(cols).write_parquet(KUMO_DATA / f"{did}.parquet")
        tasks.append(dict(id=did, name=name, kind="regression", categorical=cats))
        print(did, name, flush=True)
    (KUMO_DATA / "manifest.json").write_text(json.dumps({"tasks": tasks}, indent=1))


def all_tasks() -> list[dict]:
    fresh = json.loads((FRESH_DATA / "manifest.json").read_text())["tasks"]
    kumo = json.loads((KUMO_DATA / "manifest.json").read_text())["tasks"]
    return [{**t, "id": str(t["id"]), "suite": "fresh_heldout"} for t in fresh] + [
        {**t, "id": str(t["id"]), "suite": "kumo"} for t in kumo
    ]


def load_split(task: dict):
    import polars as pl
    from sklearn.model_selection import train_test_split

    fresh = task["suite"] == "fresh_heldout"
    seed = FRESH_SEED if fresh else KUMO_SEED
    frame = pl.read_parquet((FRESH_DATA if fresh else KUMO_DATA) / f"{task['id']}.parquet")
    binary = task["kind"] == "binary"
    strat = frame["y"].to_numpy() if (binary and fresh) else None
    tr, te = train_test_split(np.arange(frame.height), test_size=0.2, random_state=seed, stratify=strat)
    rng = np.random.default_rng(seed)
    if len(tr) > 4000:
        tr = rng.choice(tr, 4000, replace=False)
    if len(te) > 2000:
        te = rng.choice(te, 2000, replace=False)
    for c in task["categorical"]:
        frame = frame.with_columns(pl.col(c).cast(pl.Categorical))
    return frame[np.sort(tr).tolist()], frame[np.sort(te).tolist()], binary, seed


def loss_of(y: np.ndarray, p: np.ndarray, binary: bool) -> float:
    p = np.asarray(p, dtype=np.float64).ravel()
    if binary:
        q = np.clip(p, 1e-15, 1 - 1e-15)
        return float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))
    return float(np.mean((y - p) ** 2))


def run_one(task: dict, arm: str) -> dict:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "RAYON_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    import mboostrs as mb

    train, test, binary, seed = load_split(task)
    rec = {
        "id": task["id"],
        "name": task["name"],
        "suite": task["suite"],
        "kind": task["kind"],
        "arm": arm,
        "seed": seed,
        "n_train": train.height,
        "n_test": test.height,
    }
    y = test["y"].to_numpy().astype(np.float64)
    t0 = time.perf_counter()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if arm == "autofit":
                model = mb.autofit(train, "y", surrogate="none", folds=5, seed=seed)
                pred = model.predict(test, type="response")
            else:
                result = mb.fit(train, "y", seed=seed, search=arm.removeprefix("autospec_"))
                pred = result.predict(test, type="response")
                if isinstance(pred, dict):
                    pred = result.model.predict(test, type="mean")
        loss = loss_of(y, pred, binary)
        if not np.isfinite(loss):
            raise FloatingPointError("non-finite loss")
        rec.update(status="ok", loss=loss)
    except Exception as exc:  # noqa: BLE001 - recorded, not hidden
        rec.update(status="error", error=f"{type(exc).__name__}: {exc}"[:300])
    rec["seconds"] = round(time.perf_counter() - t0, 1)
    return rec


def run(shard: str, out: Path, workers: int) -> None:
    """Run each (table, arm) in a process of its own, so one that aborts is
    recorded as a crash instead of ending the shard."""
    import subprocess
    from concurrent.futures import ThreadPoolExecutor

    k, of = (int(v) for v in shard.split("/"))
    jobs = [(t, a) for i, t in enumerate(all_tasks()) if i % of == k for a in ARMS]

    def one(task: dict, arm: str) -> dict:
        print("start", task["id"], arm, flush=True)
        t0 = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, __file__, "one", "--suite", task["suite"], "--id", task["id"], "--arm", arm],
            capture_output=True,
            text=True,
        )
        lines = proc.stdout.strip().splitlines()
        if proc.returncode == 0 and lines:
            return json.loads(lines[-1])
        tail = " | ".join(proc.stderr.strip().splitlines()[-3:])
        return {
            "id": task["id"],
            "name": task["name"],
            "suite": task["suite"],
            "kind": task["kind"],
            "arm": arm,
            "status": "crash",
            "error": f"exit {proc.returncode}: {tail}"[:300],
            "seconds": round(time.perf_counter() - t0, 1),
        }

    with ThreadPoolExecutor(max_workers=workers) as pool, out.open("w") as fh:
        futures = [pool.submit(one, t, a) for t, a in jobs]
        for fut in as_completed(futures):
            rec = fut.result()
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            print(
                rec["id"], rec["arm"], rec["status"], rec.get("loss"), rec["seconds"], rec.get("error", ""), flush=True
            )


def analyze(paths: list[Path], out: Path) -> None:
    rows = [json.loads(line) for p in paths for line in p.read_text().splitlines() if line.strip()]
    by_task: dict[str, dict[str, dict]] = {}
    for r in rows:
        by_task.setdefault(f"{r['suite']}/{r['id']}", {})[r["arm"]] = r
    summary: dict[str, dict] = {}
    for other in ("autospec_fast", "autospec_exhaustive"):
        both = [
            t
            for t in by_task.values()
            if t.get("autofit", {}).get("status") == "ok" and t.get(other, {}).get("status") == "ok"
        ]
        wins = sum(t[other]["loss"] < t["autofit"]["loss"] for t in both)
        ratios = [t[other]["loss"] / t["autofit"]["loss"] for t in both if t["autofit"]["loss"] > 0]
        summary[other] = {
            "tables_compared": len(both),
            "tables_where_it_beats_autofit": wins,
            "share_where_it_beats_autofit": round(wins / len(both), 3) if both else None,
            "median_loss_ratio_to_autofit": round(float(np.median(ratios)), 4) if ratios else None,
            "errors": sum(t.get(other, {}).get("status") in ("error", "crash") for t in by_task.values()),
        }
    seconds = {a: round(float(np.mean([t[a]["seconds"] for t in by_task.values() if a in t])), 1) for a in ARMS}
    fast = summary["autospec_fast"]
    rule = (
        "autofit absorbs autospec(search='fast') as its first stage"
        if fast["share_where_it_beats_autofit"] and fast["share_where_it_beats_autofit"] > 0.5
        else "retire the autospec search"
    )
    payload = {
        "tables": len(by_task),
        "autofit_errors": sum(t.get("autofit", {}).get("status") in ("error", "crash") for t in by_task.values()),
        "crashes": [f"{r['suite']}/{r['id']} {r['arm']}: {r['error']}" for r in rows if r["status"] == "crash"],
        "mean_seconds": seconds,
        "comparisons": summary,
        "decision_rule": "autospec_fast beats autofit on more than half the tables -> absorb; else retire",
        "outcome": rule,
        "rows": sorted(rows, key=lambda r: (r["suite"], r["id"], r["arm"])),
    }
    out.write_text(json.dumps(payload, indent=1) + "\n")
    print(json.dumps({k: v for k, v in payload.items() if k != "rows"}, indent=1))
    for r in payload["rows"]:
        print("row", json.dumps(r), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prep-kumo")
    p_run = sub.add_parser("run")
    p_run.add_argument("--shard", default="0/1")
    p_run.add_argument("--out", type=Path, required=True)
    p_run.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    p_one = sub.add_parser("one")
    p_one.add_argument("--suite", required=True)
    p_one.add_argument("--id", required=True)
    p_one.add_argument("--arm", choices=ARMS, required=True)
    p_an = sub.add_parser("analyze")
    p_an.add_argument("paths", nargs="+", type=Path)
    p_an.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.cmd == "prep-kumo":
        prep_kumo()
    elif args.cmd == "one":
        task = next(t for t in all_tasks() if t["suite"] == args.suite and t["id"] == args.id)
        print(json.dumps(run_one(task, args.arm)), flush=True)
    elif args.cmd == "run":
        run(args.shard, args.out, args.workers)
    else:
        analyze(args.paths, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
