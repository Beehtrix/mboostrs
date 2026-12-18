"""Score the production double model on the prototype's fixed outer splits.

The stored copula and manual LSS scores use these same splits. The outer
test rows are passed to prediction only. Append the production scores to a
new JSONL path, and combine separate runs with the same fit options.
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import polars as pl

import mboostrs as mb
from prototype import LEVELS, SPLITS, crps, datasets, interval


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("munich_rent", "dutchboys_bmi", "lognormal_sim"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--splits", type=int, nargs="+", default=list(SPLITS))
    parser.add_argument("--family", default="auto_lss")
    parser.add_argument("--joint-refit", choices=("reml", "boosting", "none"), default="reml")
    parser.add_argument("--surrogate", choices=("none", "kumo"), default="none")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--max-mstop", type=int, default=4000)
    args = parser.parse_args()
    warnings.simplefilter("ignore")
    frame, target, _, _ = datasets()[args.dataset]
    stored = [json.loads(line) for line in Path(__file__).with_name(
        "results_prototype.jsonl").read_text().splitlines()]
    baseline = {(row["split"], row["arm"]): row for row in stored if row["dataset"] == args.dataset}
    for split in args.splits:
        rng = np.random.default_rng(1000 + split)
        mask = pl.Series(rng.uniform(size=frame.height) < 0.25)
        train, test = frame.filter(~mask), frame.filter(mask)
        y = test[target].to_numpy()
        tests = test.drop(target)
        start = time.perf_counter()
        model = mb.autofit(train, target, family=args.family, joint_refit=args.joint_refit,
                           surrogate=args.surrogate, folds=args.folds, max_mstop=args.max_mstop)
        params = model.params(tests)
        q = model.family.quantile(LEVELS[:, None], params).T
        cov, width = interval(q, y)
        result = dict(dataset=args.dataset, split=split, proposed_family=args.family,
                      selected_family=model.family_name, surrogate=args.surrogate, max_mstop=args.max_mstop,
                      folds=args.folds, requested_joint=args.joint_refit,
                      joint=None if model.joint_refit is None else model.joint_refit["selected"],
                      spread=model.spread_evidence, family_selection=model.family_selection,
                      crps=crps(q, y), nll=-float(np.mean(model.log_density(tests, y))),
                      cov90=cov, width90=width, seconds=round(time.perf_counter() - start, 2))
        for arm in ("copula", "lss_hand"):
            result[f"{arm}_crps"] = baseline[split, arm]["crps"]
            assert baseline[split, arm]["n_train"] == train.height
            assert baseline[split, arm]["n_test"] == test.height
        with args.output.open("a") as stream:
            stream.write(json.dumps(result) + "\n")
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
