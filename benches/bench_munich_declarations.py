"""Compare area shape restrictions with the same Munich folds and Kumo ALE design."""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import mboostrs as mb


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--rows", type=int, default=1000)
    p.add_argument("--surrogate", default="kumo", choices=("none", "kumo"))
    args = p.parse_args()
    warnings.simplefilter("ignore")
    df = mb.datasets.munich_rent().drop("rentsqm", "district").sample(n=args.rows, seed=8)
    records = []
    rhs = "bbs(yearc) + bols(location) + bols(bath) + bols(kitchen) + bols(cheating)"
    for shape in ("increasing", "increasing_concave"):
        formulas = {"mu": f'rent ~ bmono(area, constraint="{shape}", df=4) + {rhs}',
                    "sigma": "rent ~ bbs(area) + bbs(yearc)"}
        fit = mb.gamboostLSS(formulas, df, family=mb.GaussianLSS(), mstop=260)
        records.extend(result.to_dict(include_arrays=True) for result in mb.check_declarations(
            fit, df, folds=5, seed=8, surrogate=args.surrogate, bins=10, contrast=(100., 110.)))
        print(shape, records[-1]["evidence"]["prediction_tradeoff"], flush=True)
    args.output.write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main()
