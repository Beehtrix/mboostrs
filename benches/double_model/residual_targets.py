"""Which residuals should the spread search of a double model be fitted to?

Step 2 of the plan fits the spread with a staged GammaReg search on squared
residuals r_i^2, whose mean is the variance sigma_i^2 for a Gaussian
response. Three sources of r_i are compared on simulated Gaussian data with
a known sigma_i:

  insample  y - the mean model's fit on its own training rows
  oof       y - StagedBoostModel.oof_predictions(): each row predicted by the
            fold fit that did not see it, but every row also helped choose the
            stopping iterations and stage gates
  nested    y - a fresh autofit on the other four outer folds, which chooses
            its own stopping and gates without the row

For each source, autofit(family="gammareg") is fitted to the floored r_i^2
and scored on fresh test rows against the true log sigma_i^2 (bias, RMSE,
correlation), and by Gaussian negative log-likelihood with the mean model's
test predictions. Run from the repository root:

    .venv/bin/python benches/double_model/residual_targets.py

Writes benches/double_model/results_residual_targets.jsonl.
"""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import polars as pl

import mboostrs as mb

OUT = Path(__file__).with_name("results_residual_targets.jsonl")
N_TRAIN, N_TEST = 1500, 3000
SEEDS = (0, 1, 2)
OUTER = 5


def simulate(dgp: str, n: int, rng: np.random.Generator) -> tuple[pl.DataFrame, np.ndarray, np.ndarray]:
    x = rng.uniform(-2, 2, size=(n, 4))
    x1, x2, x3, x4 = x.T
    if dgp == "smooth":
        mu = np.sin(x1) + 0.25 * x2**2
        log_sd = 0.5 * x3 - 0.3
    elif dgp == "wiggly":
        mu = np.sin(3 * x1) + x1 * x2 + 0.8 * (x4 > 0)
        log_sd = 0.4 * x1 + 0.4 * np.sin(2 * x3) - 0.3
    else:
        raise ValueError(dgp)
    sd = np.exp(log_sd)
    y = mu + sd * rng.normal(size=n)
    frame = pl.DataFrame({"x1": x1, "x2": x2, "x3": x3, "x4": x4, "y": y})
    return frame, mu, sd


def fit_mean(frame: pl.DataFrame, seed: int) -> mb.StagedBoostModel:
    return mb.autofit(frame, "y", family="gaussian", seed=seed)


def spread_scores(r2: np.ndarray, train: pl.DataFrame, test: pl.DataFrame, mu_test_hat: np.ndarray,
                  sd_test: np.ndarray, y_test: np.ndarray, seed: int) -> dict:
    floor = 1e-6 * float(np.mean(r2))
    target = train.select("x1", "x2", "x3", "x4").with_columns(pl.Series("r2", np.maximum(r2, floor)))
    t0 = time.perf_counter()
    spread = mb.autofit(target, "r2", family="gammareg", seed=seed)
    var_hat = np.asarray(spread.predict(test.select("x1", "x2", "x3", "x4")), dtype=float)
    err = np.log(var_hat) - 2 * np.log(sd_test)
    nll = 0.5 * np.log(2 * np.pi * var_hat) + 0.5 * (y_test - mu_test_hat) ** 2 / var_hat
    return {
        "log_var_bias": float(np.mean(err)),
        "log_var_rmse": float(np.sqrt(np.mean(err**2))),
        "log_var_corr": float(np.corrcoef(np.log(var_hat), 2 * np.log(sd_test))[0, 1]),
        "test_nll": float(np.mean(nll)),
        "spread_stages": [s.spec.name for s in spread.active_stages],
        "spread_seconds": round(time.perf_counter() - t0, 1),
    }


def run(dgp: str, seed: int) -> list[dict]:
    rng = np.random.default_rng(1000 * seed + (0 if dgp == "smooth" else 1))
    train, mu_tr, sd_tr = simulate(dgp, N_TRAIN, rng)
    test, mu_te, sd_te = simulate(dgp, N_TEST, rng)
    y_tr, y_te = train["y"].to_numpy(), test["y"].to_numpy()

    t0 = time.perf_counter()
    mean_model = fit_mean(train, seed)
    mean_seconds = time.perf_counter() - t0
    mu_te_hat = np.asarray(mean_model.predict(test), dtype=float)
    insample = y_tr - np.asarray(mean_model.predict(train), dtype=float)
    oof = y_tr - np.asarray(mean_model.oof_predictions(), dtype=float)

    t0 = time.perf_counter()
    nested = np.empty(N_TRAIN)
    fold = np.random.default_rng(seed + 77).permutation(N_TRAIN) % OUTER
    for k in range(OUTER):
        inner = fit_mean(train.filter(pl.Series(fold != k)), seed)
        nested[fold == k] = y_tr[fold == k] - np.asarray(inner.predict(train.filter(pl.Series(fold == k))), dtype=float)
    nested_seconds = time.perf_counter() - t0

    var_tr = sd_tr**2
    mean_err_oof = (mu_tr - (y_tr - oof)) ** 2
    common = {"dgp": dgp, "seed": seed, "n_train": N_TRAIN, "n_test": N_TEST,
              "mean_seconds": round(mean_seconds, 1), "nested_seconds": round(nested_seconds, 1),
              "mean_test_rmse": float(np.sqrt(np.mean((mu_te_hat - mu_te) ** 2))),
              "oracle_nll": float(np.mean(0.5 * np.log(2 * np.pi * sd_te**2) + 0.5 * (y_te - mu_te_hat) ** 2 / sd_te**2)),
              "constant_nll": float(np.mean(0.5 * np.log(2 * np.pi * np.mean(oof**2))
                                            + 0.5 * (y_te - mu_te_hat) ** 2 / np.mean(oof**2))),
              "oof_mean_sq_error_over_var": float(np.mean(mean_err_oof) / np.mean(var_tr))}
    rows = []
    for name, r in (("insample", insample), ("oof", oof), ("nested", nested)):
        r2 = r**2
        row = dict(common, source=name, r2_over_var=float(np.mean(r2) / np.mean(var_tr)))
        row.update(spread_scores(r2, train, test, mu_te_hat, sd_te, y_te, seed))
        rows.append(row)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
    return rows


def main() -> None:
    warnings.simplefilter("ignore")
    with OUT.open("w") as fh:
        for dgp in ("smooth", "wiggly"):
            for seed in SEEDS:
                for row in run(dgp, seed):
                    fh.write(json.dumps(row) + "\n")
                fh.flush()


if __name__ == "__main__":
    main()
