"""Held-out comparison of gamboostLSS gradient stabilization: none, MAD and L2.

For each data set and distributional family, five outer folds are formed. On
each outer training set the model is fitted with every stabilization option,
the stopping iteration is chosen by the model's own 5-fold `cvrisk` on those
training rows only, and the outer held-out rows are scored by mean negative
log-likelihood (log score) and CRPS with `evaluate_distribution(...,
data_role="external")`. The model after its first step is scored too, and
`at_boundary` records a stopping iteration chosen at an end of the grid, so
a fit whose risk only rises is visible.

Run from the repository root:

    .venv/bin/python benches/lss_stabilization/run.py

Writes benches/lss_stabilization/results.jsonl, one line per data set,
family, stabilization and outer fold.
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import polars as pl

import mboostrs as mb
from mboostrs.distribution_evaluation import evaluate_distribution

OUT = Path(__file__).with_name("results.jsonl")
MSTOP = 3000
NU = 0.1
OUTER = 5
GRID = [int(g) for g in np.unique(np.geomspace(1, MSTOP, 40).astype(int))]


def _simulated_gamma(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-2, 2, n)
    mu = np.exp(1.0 + 0.5 * np.sin(1.5 * x))
    shape = np.exp(1.0 + 0.8 * x)  # spread changes strongly with x
    return pl.DataFrame({"x": x, "y": rng.gamma(shape, mu / shape)})


def _simulated_nb(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-2, 2, n)
    mu = np.exp(1.5 + 0.6 * np.sin(1.5 * x))
    size = np.exp(0.5 + 0.8 * x)
    return pl.DataFrame({"x": x, "y": rng.negative_binomial(size, size / (size + mu)).astype(float)})


def _simulated_gauss(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-2, 2, n)
    return pl.DataFrame({"x": x, "y": np.sin(1.5 * x) + np.exp(-1.0 + 0.7 * x) * rng.normal(size=n)})


def cases():
    boys = mb.datasets.dutchboys()
    rent = mb.datasets.munich_rent()
    fat = mb.datasets.bodyfat()
    cycle = mb.datasets.motorcycle()
    polio = mb.datasets.polio()
    both = lambda rhs, y: {"mu": f"{y} ~ {rhs}", "sigma": f"{y} ~ {rhs}"}  # noqa: E731
    out = []
    for fam in ("GammaLSS", "LogNormalLSS", "GaussianLSS"):
        out.append(("dutchboys", fam, boys, both("bbs(age, df=4)", "bmi")))
        out.append(("munichrent", fam, rent, both("bbs(area, df=4) + bbs(yearc, df=4)", "rent")))
        out.append(("bodyfat", fam, fat, both("bbs(hipcirc, df=4) + bbs(waistcirc, df=4)", "DEXfat")))
    out.append(("simulated_gamma", "GammaLSS", _simulated_gamma(), both("bbs(x, df=4)", "y")))
    out.append(("simulated_gamma", "LogNormalLSS", _simulated_gamma(), both("bbs(x, df=4)", "y")))
    out.append(("mcycle", "GaussianLSS", cycle, both("bbs(times, df=4)", "accel")))
    out.append(("simulated_gauss", "GaussianLSS", _simulated_gauss(), both("bbs(x, df=4)", "y")))
    out.append(("polio", "NBinomialLSS", polio, both("bbs(year, df=4) + bbs(month, df=4)", "cases")))
    out.append(("simulated_nb", "NBinomialLSS", _simulated_nb(), both("bbs(x, df=4)", "y")))
    return out


def main():
    only = set(sys.argv[1:])
    OUT.unlink(missing_ok=True)
    for name, fam_name, data, formula in cases():
        if only and name not in only:
            continue
        n = data.height
        fold = np.random.default_rng(0).permutation(n) % OUTER
        for stab in ("none", "MAD", "L2"):
            for k in range(OUTER):
                train = data.filter(pl.Series(fold != k))
                test = data.filter(pl.Series(fold == k))
                family = getattr(mb, fam_name)(stabilization=stab)
                row = {"data": name, "family": fam_name, "stabilization": stab, "fold": k,
                       "n_train": train.height, "n_test": test.height}
                t0 = time.perf_counter()
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        model = mb.gamboostLSS(formula, train, families=family,
                                               control=mb.boost_control(MSTOP, NU))
                        cv = model.cvrisk(grid=GRID, B=5, seed=k)
                        m_opt = int(np.max(np.atleast_1d(cv.optimal_mstop)))
                        row["mstop"] = m_opt
                        row["at_boundary"] = bool(np.any(np.atleast_1d(cv.at_boundary)))
                        for label, fitted in (("chosen", model.with_mstop(m_opt)),
                                              ("first_step", model.with_mstop(1))):
                            metrics = evaluate_distribution(fitted, test, data_role="external").metrics
                            row[f"{label}_log_score"] = float(metrics["mean_log_score"])
                            row[f"{label}_crps"] = float(metrics.get("mean_crps", float("nan")))
                except Exception as exc:  # recorded, not hidden: a failed fit is a result
                    row["error"] = f"{type(exc).__name__}: {exc}"[:300]
                row["seconds"] = round(time.perf_counter() - t0, 2)
                with OUT.open("a") as fh:
                    fh.write(json.dumps(row) + "\n")
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
