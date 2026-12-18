"""The same comparison as run.py at the default stopping iteration, untuned.

A caller who fits `gamboostLSS(...)` without cross-validating gets
`boost_control()`'s mstop of 100. This scores every stabilization option at
mstop 100 on the same outer folds, because an option that needs many more
steps (L2 takes smaller steps than none) can win when tuned and lose here.

    .venv/bin/python benches/lss_stabilization/fixed_mstop.py

Writes benches/lss_stabilization/results_fixed_mstop.jsonl.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import polars as pl
from run import NU, OUTER, cases

import mboostrs as mb
from mboostrs.distribution_evaluation import evaluate_distribution

OUT = Path(__file__).with_name("results_fixed_mstop.jsonl")
MSTOP = 100


def main():
    OUT.unlink(missing_ok=True)
    for name, fam_name, data, formula in cases():
        fold = np.random.default_rng(0).permutation(data.height) % OUTER
        for stab in ("none", "MAD", "L2"):
            for k in range(OUTER):
                train = data.filter(pl.Series(fold != k))
                test = data.filter(pl.Series(fold == k))
                row = {"data": name, "family": fam_name, "stabilization": stab, "fold": k, "mstop": MSTOP}
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        model = mb.gamboostLSS(formula, train, families=getattr(mb, fam_name)(stabilization=stab),
                                               control=mb.boost_control(MSTOP, NU))
                        metrics = evaluate_distribution(model, test, data_role="external").metrics
                    row["log_score"] = float(metrics["mean_log_score"])
                    row["crps"] = float(metrics.get("mean_crps", float("nan")))
                except Exception as exc:  # a failed fit is a result
                    row["error"] = f"{type(exc).__name__}: {exc}"[:300]
                with OUT.open("a") as fh:
                    fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
