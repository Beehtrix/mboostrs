"""Variants of the boosting joint refit of the double model (prototype.py).

The first run of prototype.py rewrote brad(..., df=k) to df=1 so that every
base-learner had one degree of freedom (Hofner et al. 2011), and tuned mstop
up to 3000. On sim_wiggly the mean needs the brad surface for its x1*x2 term,
and at df=1 the surface moves too little per step; on Dutch boys the tuning
stops at the 3000 limit. This script refits the same double-model formulas
with:

  df1_3000     brad at df=1, max_mstop=3000 (the prototype)
  df1_10000    brad at df=1, max_mstop=10000
  df4_10000    brad at df=4, max_mstop=10000
  dfkeep_10000 brad at the df autofit chose, max_mstop=10000

The double model (Gaussian) is fitted once per split; its kept stages are
reused by every variant. Run from the repository root:

    .venv/bin/python benches/double_model/boosting_refit.py [dataset ...]

Appends to benches/double_model/results_boosting_refit.jsonl.
"""
from __future__ import annotations

import json
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import polars as pl

import mboostrs as mb

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prototype as P  # noqa: E402

OUT = Path(__file__).with_name("results_boosting_refit.jsonl")
VARIANTS = {
    "df1_3000": ("1", 3000),
    "df1_10000": ("1", 10000),
    "df4_10000": ("4", 10000),
    "dfkeep_10000": (None, 10000),
}


def rewrite(rhs: str, brad_df: str | None) -> str:
    """match_df, then brad's df set to brad_df (None keeps autofit's df)."""
    out = []
    for t in P.mb_split(rhs):
        t = t.strip()
        if t.startswith("brad("):
            out.append(t if brad_df is None else re.sub(r"df=\d+", f"df={brad_df}", t))
        else:
            out.append(P.match_df(t))
    return " + ".join(dict.fromkeys(out))


def main() -> None:
    warnings.simplefilter("ignore")
    only = set(sys.argv[1:]) or {"sim_wiggly", "dutchboys_bmi"}
    with OUT.open("a") as fh:
        for name, (frame, target, _rhs, _positive) in P.datasets().items():
            if name not in only:
                continue
            for split in P.SPLITS:
                rng = np.random.default_rng(1000 + split)
                test_mask = rng.uniform(size=frame.height) < 0.25
                train, test = frame.filter(~pl.Series(test_mask)), frame.filter(pl.Series(test_mask))
                y = test[target].to_numpy()
                mean, spread, _log = P.double_model(train, target, "gauss")
                mu_rhs, env1 = P.joined(P.kept_rhs(mean))
                sigma_rhs, env2 = P.joined(P.kept_rhs(spread))
                env = {**env1, **env2}
                for variant, (brad_df, max_mstop) in VARIANTS.items():
                    spec = {"mu": f"{target} ~ {rewrite(mu_rhs, brad_df)}",
                            "sigma": f"{target} ~ {rewrite(sigma_rhs, brad_df)}"}
                    t0 = time.perf_counter()
                    tuned = mb.tune_mstop(spec, train, family=mb.GaussianLSS(), folds=5,
                                          max_mstop=max_mstop, seed=0, env=env)
                    model = mb.gamboostLSS(spec, train, family=mb.GaussianLSS(), mstop=tuned.mstop, env=env)
                    p = model.predict(test, type="response")
                    Q, nll = P.normal_pred(np.asarray(p["mu"], dtype=float), np.asarray(p["sigma"], dtype=float), y)
                    cov, width = P.interval(Q, y)
                    row = {"dataset": name, "split": split, "variant": variant, "crps": P.crps(Q, y),
                           "nll": nll, "cov90": cov, "width90": width, "mstop": int(tuned.mstop),
                           "at_boundary": bool(tuned.at_boundary), "has_brad": "brad(" in mu_rhs + sigma_rhs,
                           "has_btree": "btree(" in mu_rhs + sigma_rhs,
                           "seconds": round(time.perf_counter() - t0, 1)}
                    fh.write(json.dumps(row) + "\n")
                    fh.flush()
                    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)


if __name__ == "__main__":
    main()
