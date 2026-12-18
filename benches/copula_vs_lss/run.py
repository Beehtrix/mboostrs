"""autofit(copula=True) against gamboostLSS on skewed targets: CRPS and coverage.

Question: does the copula warp earn its place now that distributional (LSS)
models exist? The copula reshapes the target's overall distribution once, so
its spread cannot change with the predictors; a GammaLSS model gives the
scale its own formula.

Arms, all fitted on the same training rows of each split:
  gauss  autofit, Gaussian, intervals from out-of-fold response residuals
  copula autofit(copula=True), latent N(eta, s) mapped back through the warp,
         s = SD of the out-of-fold latent residuals
  lss    gamboostLSS(GammaLSS(stabilization="MAD")) with the same smooth
         terms for mu and sigma, step count from tune_mstop on the training rows

Scores on the held-out 25% of each of 5 random splits: CRPS (twice the mean
pinball loss over 99 quantile levels), coverage and mean width of the central
90% interval. Run from the repository root:

    .venv/bin/python benches/copula_vs_lss/run.py
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path
from statistics import NormalDist

import numpy as np
import polars as pl

import mboostrs as mb

OUT = Path(__file__).with_name("results.json")
LEVELS = np.array([k / 100 for k in range(1, 100)])
Z = np.array([NormalDist().inv_cdf(p) for p in LEVELS])
SPLITS = range(5)


def crps(Q: np.ndarray, y: np.ndarray) -> float:
    u = y[:, None] - np.sort(Q, 1)
    return float(np.mean(2 * np.mean(np.maximum(LEVELS * u, (LEVELS - 1) * u), axis=1)))


def interval(Q: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    lo, hi = Q[:, 4], Q[:, 94]  # levels 0.05 and 0.95
    return float(np.mean((y >= lo) & (y <= hi))), float(np.mean(hi - lo))


def lognormal_frame(n: int = 2000, seed: int = 11) -> pl.DataFrame:
    # Skewed target whose spread grows with x2: log y ~ N(1 + sin(x1), (0.2 + 0.3 x2)^2).
    rng = np.random.default_rng(seed)
    x1, x2 = rng.uniform(-2, 2, n), rng.uniform(0, 2, n)
    y = np.exp(1 + np.sin(x1) + (0.2 + 0.3 * x2) * rng.normal(size=n))
    return pl.DataFrame({"x1": x1, "x2": x2, "y": y})


def datasets() -> dict[str, tuple[pl.DataFrame, str, str]]:
    rent = mb.datasets.munich_rent().select(
        "rent", "area", "yearc", pl.col("location").cast(pl.Utf8), "bath", "kitchen", "cheating")
    rent_rhs = ("bbs(area, df=4) + bbs(yearc, df=4) + bols(location) + bols(bath) "
                "+ bols(kitchen) + bols(cheating)")
    return {
        "munich_rent": (rent, "rent", rent_rhs),
        "dutchboys_bmi": (mb.datasets.dutchboys(), "bmi", "bbs(age, df=4)"),
        "lognormal_sim": (lognormal_frame(), "y", "bbs(x1, df=4) + bbs(x2, df=4)"),
    }


def gauss_and_copula(train, test, target, copula):
    model = mb.autofit(train, target, surrogate="none", folds=5, seed=0,
                       max_mstop=2000, copula=copula)
    if copula:
        eta = model.predict(test, type="link")
        s = float(np.nanstd(model.residuals(oof=True, type="link")))
        Q = np.column_stack([model.copula_warp.inverse(eta + s * z) for z in Z])
    else:
        mu = model.predict(test)
        r = model.residuals(oof=True, type="response")
        Q = mu[:, None] + np.quantile(r[np.isfinite(r)], LEVELS)[None, :]
    return Q, {"stages": model.stage_names, "active": [s.spec.name for s in model.active_stages]}


def lss(train, test, target, rhs):
    fam = mb.GammaLSS(stabilization="MAD")
    spec = {"mu": f"{target} ~ {rhs}", "sigma": f"{target} ~ {rhs}"}
    tuned = mb.tune_mstop(spec, train, family=fam, folds=5, max_mstop=4000, seed=0)
    model = mb.gamboostLSS(spec, train, family=fam, mstop=tuned.mstop)
    params = model.predict(test, type="response")
    Q = np.column_stack([fam.quantile(np.full(test.height, p), params) for p in LEVELS])
    return Q, {"mstop": int(tuned.mstop), "at_boundary": bool(tuned.at_boundary)}


def main() -> None:
    rows = []
    for name, (frame, target, rhs) in datasets().items():
        for seed in SPLITS:
            rng = np.random.default_rng(1000 + seed)
            test_mask = rng.uniform(size=frame.height) < 0.25
            train, test = frame.filter(~pl.Series(test_mask)), frame.filter(pl.Series(test_mask))
            y = test[target].to_numpy()
            for arm in ("gauss", "copula", "lss"):
                t0 = time.perf_counter()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    if arm == "lss":
                        Q, info = lss(train, test, target, rhs)
                    else:
                        Q, info = gauss_and_copula(train, test, target, arm == "copula")
                cov, width = interval(Q, y)
                row = {"dataset": name, "split": seed, "arm": arm, "crps": crps(Q, y),
                       "cov90": cov, "width90": width, "seconds": time.perf_counter() - t0,
                       "n_train": train.height, "n_test": test.height, **info}
                rows.append(row)
                print(name, seed, arm, f"crps={row['crps']:.4f} cov90={cov:.3f} "
                      f"width={width:.3f} ({row['seconds']:.0f}s)", flush=True)
    OUT.write_text(json.dumps({
        "mboostrs": mb.__version__, "native_revision": mb.build_info()["git_revision"],
        "python": sys.version.split()[0], "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
