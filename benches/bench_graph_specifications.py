"""Evaluate conditional link screening and adjustment on planted DAGs and Sachs."""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import polars as pl

import mboostrs as mb
from mboostrs._names import quote_name


def planted(dimension, seed):
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(max(6, dimension + 1), 480))
    g, hidden, noise_x, noise_m, noise_y, noise_child, *noise = base
    confound = 0.40 if seed % 2 else 0.
    x = .8*g + confound*hidden + noise_x
    mediator = .8*x + noise_m
    y = .35*x + .6*mediator + .8*g + confound*hidden + noise_y
    child = .8*y + noise_child
    columns = {f"null_{i}": z for i,z in enumerate(noise[:dimension-5])}
    truth = {"g", "x", "mediator", "child"}
    if dimension > 5:
        weak = columns.pop("null_0")
        columns["weak_signal"] = weak
        y += .27 * (weak**2 - 1.)
        child = .8*y + noise_child
        truth.add("weak_signal")
    frame = pl.DataFrame(dict(g=g, x=x, mediator=mediator, y=y, child=child, **columns))
    return frame, truth


def precision_recall(est, truth):
    est = set(est)
    return dict(precision=len(est & truth) / max(len(est), 1), recall=len(est & truth) / len(truth),
                selected=sorted(est))


def _effect_coverage(report, frame, expected):
    results = []
    for fold in report["folds"]:
        test = frame[fold["assessment_rows"]]
        considered = [set(x["columns"]) for x in fold["candidates"] if "contrast" in x]
        selections = [("all_columns", set(frame.columns) - {"y"})]
        selections += [("graph", subset) for subset in considered]
        for label, subset in selections:
            rhs = " + ".join(f"bols({quote_name(col)})" for col in sorted(subset))
            fit = mb.gam("y ~ " + rhs, test)
            delta = fit.contrast("x", -.5, .5, data=test, level=.95)
            results.append(dict(fold=fold["fold"], controls=sorted(subset - {"x"}), method=label,
                                covered=bool(delta.lower <= expected <= delta.upper), estimate=float(delta.estimate),
                                lower=float(delta.lower), upper=float(delta.upper)))
    return results


def benchmark(frame, target, truth, seed, *, exposure=None, temporal_order=()):
    start = time.perf_counter()
    report = mb.graph_search(frame, target, exposure=exposure, folds=3, seed=seed, mstop=90,
                             temporal_order=temporal_order,
                             graph_options=dict(num_estimators=1, max_rows=360, max_cond_size=1,
                                                compute_mechanisms=False))
    metrics = {
        "graph": precision_recall(report["graph_only"], truth),
        "screen": precision_recall(report["screen_only"], truth),
        "combined": precision_recall(report["combined"], truth),
    }
    labels = []
    for fold in report["folds"]:
        discovered = {row["column"]: row["roles"] for row in fold["graph"]["variables"]}
        labels.append({name: role in discovered.get(name, []) for name, role in
                       (("g", "parent"), ("mediator", "mediator"), ("child", "child"))})
    return dict(dimension=frame.width, seed=seed, target=target, metrics=metrics,
                seconds=round(time.perf_counter() - start, 2), role_matches=labels if exposure else None,
                adjustment_coverage=_effect_coverage(report, frame, .35 + .8*.6) if exposure else None,
                candidates=[len(fold["fit_formulas"]) for fold in report["folds"]],
                graph_seconds=[fold["graph_seconds"] for fold in report["folds"]],
                temporal_order=list(temporal_order))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dimensions", type=int, nargs="+", default=[5, 12, 20, 30])
    p.add_argument("--seeds", type=int, nargs="+", default=[21, 22, 23])
    p.add_argument("--sachs-data", type=Path)
    p.add_argument("--sachs-edges", type=Path)
    p.add_argument("--known-temporal-order", action="store_true",
                   help="supply the planted order as analyst knowledge")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    warnings.simplefilter("ignore")
    for dimension in args.dimensions:
        for seed in args.seeds:
            frame, truth = planted(dimension, seed)
            order = ("g", "x", "mediator", "y", "child") if args.known_temporal_order else ()
            record = benchmark(frame, "y", truth, seed, exposure="x", temporal_order=order)
            record.update(table="planted", unobserved_confounder=bool(seed % 2))
            with args.output.open("a") as out:
                out.write(json.dumps(record) + "\n")
            print(dimension, seed, record["metrics"], record["seconds"], flush=True)
    if args.sachs_data and args.sachs_edges:
        frame = pl.read_csv(args.sachs_data).sample(n=900, seed=21)
        edges = pl.read_csv(args.sachs_edges).rows()
        for target in ("PKC", "PIP2", "P38"):
            truth = {b if a == target else a for a,b in edges if target in (a,b)}
            result = benchmark(frame, target, truth, 21)
            with args.output.open("a") as out:
                out.write(json.dumps({"table": "sachs", **result}) + "\n")
            print("sachs", target, result["metrics"], result["seconds"], flush=True)


if __name__ == "__main__":
    main()
