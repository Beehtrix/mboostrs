"""Can Kumo's quantiles for training rows serve as a spread target without cross-fitting?

A double model can take each training row's spread from Kumo's predicted
quantiles, sigma_i ~ (q90 - q10) / 2.56 for a Gaussian. Kumo predicts a row
from context rows, and a training row's own outcome is in the context when
all training rows are used. If Kumo leans on near-exact matches, the band at
a training row would be narrower than the true spread. Two predictions of the
training rows' quantiles are compared:

  in_context    all training rows as context
  cross_fitted  five folds; each row predicted with its own fold left out of
                the context, as benches/kumo_distill/design.py does

and, separately, the held-out calibration of the 10-90% band on test rows
predicted with all training rows as context (target coverage 0.80), overall
and by quintile of the predicted band width.

Data: two simulated Gaussian designs with a known sigma_i (as in
residual_targets.py), Munich rent, Dutch boys BMI and the motorcycle data.
For the positive responses (rent, BMI) the band is also measured on log y.
Run from the repository root with onceover_kumo installed:

    .venv/bin/python benches/double_model/kumo_context.py

Writes benches/double_model/results_kumo_context.jsonl.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import polars as pl

import mboostrs as mb
from residual_targets import simulate

OUT = Path(__file__).with_name("results_kumo_context.jsonl")
LEVELS = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
FOLDS = 5
SPLITS = (0, 1, 2)


class Kumo:
    def __init__(self, features: list[str], target: str):
        from onceover_kumo import KumoModel
        self.model = KumoModel()
        self.features = features
        self.target = target
        self.estimators: int | None = None

    def quantiles(self, context: pl.DataFrame, query: pl.DataFrame) -> np.ndarray:
        """Rows of the query, columns LEVELS, sorted along each row."""
        for est in ([self.estimators] if self.estimators else [4, 2, 1]):
            try:
                out = self.model.predict(context.select(self.features + [self.target]), query.select(self.features),
                                         target=self.target, features=self.features, num_estimators=est,
                                         seed=0, quantiles=LEVELS)
            except RuntimeError as exc:
                if "context-cache budget" not in str(exc):
                    raise
                continue
            self.estimators = est
            return np.sort(out.select([f"q{p}" for p in LEVELS]).to_numpy(), axis=1)
        raise RuntimeError("no estimator count fits the context cache")


def band(Q: np.ndarray, log: bool = False) -> np.ndarray:
    lo, hi = Q[:, LEVELS.index(0.1)], Q[:, LEVELS.index(0.9)]
    if log:
        return np.log(np.maximum(hi, 1e-12)) - np.log(np.maximum(lo, 1e-12))
    return hi - lo


def covered(Q: np.ndarray, y: np.ndarray) -> np.ndarray:
    return (y >= Q[:, LEVELS.index(0.1)]) & (y <= Q[:, LEVELS.index(0.9)])


def quintile_means(values: np.ndarray, by: np.ndarray) -> list[float]:
    edges = np.quantile(by, [0.2, 0.4, 0.6, 0.8])
    group = np.searchsorted(edges, by)
    return [float(np.mean(values[group == g])) for g in range(5)]


def compare(name: str, split: int, train: pl.DataFrame, test: pl.DataFrame, target: str, features: list[str],
            sd_train: np.ndarray | None, sd_test: np.ndarray | None, positive: bool) -> dict:
    kumo = Kumo(features, target)
    t0 = time.perf_counter()
    q_in = kumo.quantiles(train, train)
    fold = np.random.default_rng(split + 101).permutation(train.height) % FOLDS
    q_cf = np.empty_like(q_in)
    for k in range(FOLDS):
        held = fold == k
        q_cf[held] = kumo.quantiles(train.filter(pl.Series(~held)), train.filter(pl.Series(held)))
    q_te = kumo.quantiles(train, test)
    seconds = time.perf_counter() - t0
    y_tr, y_te = train[target].to_numpy(), test[target].to_numpy()

    row: dict = {"data": name, "split": split, "n_train": train.height, "n_test": test.height,
                 "estimators": kumo.estimators, "kumo_seconds": round(seconds, 1)}
    scales = [("y", False)] + ([("log_y", True)] if positive else [])
    for scale, log in scales:
        w_in, w_cf = band(q_in, log), band(q_cf, log)
        ratio = w_in / w_cf
        s = {
            "width_ratio_mean": float(np.mean(w_in) / np.mean(w_cf)),
            "width_ratio_median": float(np.median(ratio)),
            "log_width_corr": float(np.corrcoef(np.log(w_in), np.log(w_cf))[0, 1]),
            "log_ratio_sd": float(np.std(np.log(ratio))),
            "log_ratio_max_abs_corr_with_feature": float(max(
                abs(np.corrcoef(np.log(ratio), train[f].cast(pl.Float64).to_numpy())[0, 1]) for f in features)),
            "width_ratio_by_cf_width_quintile": quintile_means(ratio, w_cf),
        }
        row[scale] = s
    row["train_own_coverage_in_context"] = float(np.mean(covered(q_in, y_tr)))
    row["train_own_coverage_cross_fitted"] = float(np.mean(covered(q_cf, y_tr)))
    cov_te = covered(q_te, y_te)
    row["test_coverage"] = float(np.mean(cov_te))
    row["test_coverage_by_width_quintile"] = quintile_means(cov_te.astype(float), band(q_te))
    if sd_train is not None:
        true_w_tr, true_w_te = 2.5631 * sd_train, 2.5631 * sd_test
        row["truth"] = {
            "in_context_over_true": float(np.mean(band(q_in)) / np.mean(true_w_tr)),
            "cross_fitted_over_true": float(np.mean(band(q_cf)) / np.mean(true_w_tr)),
            "test_over_true": float(np.mean(band(q_te)) / np.mean(true_w_te)),
            "corr_log_in_context_true": float(np.corrcoef(np.log(band(q_in)), np.log(sd_train))[0, 1]),
            "corr_log_cross_fitted_true": float(np.corrcoef(np.log(band(q_cf)), np.log(sd_train))[0, 1]),
            "test_coverage_by_true_sd_quintile": quintile_means(cov_te.astype(float), sd_test),
        }
    print(json.dumps(row), flush=True)
    return row


def real_split(frame: pl.DataFrame, split: int, cap: int | None) -> tuple[pl.DataFrame, pl.DataFrame]:
    rng = np.random.default_rng(split)
    idx = rng.permutation(frame.height)
    if cap is not None:
        idx = idx[: min(frame.height, int(cap / 0.75))]
    n_train = int(0.75 * idx.size)
    return frame[idx[:n_train].tolist()], frame[idx[n_train:].tolist()]


def main() -> None:
    rows = []
    for dgp in ("smooth", "wiggly"):
        for split in SPLITS:
            rng = np.random.default_rng(1000 * split + (0 if dgp == "smooth" else 1))
            train, _, sd_tr = simulate(dgp, 1500, rng)
            test, _, sd_te = simulate(dgp, 3000, rng)
            rows.append(compare(f"sim_{dgp}", split, train, test, "y", ["x1", "x2", "x3", "x4"], sd_tr, sd_te, False))
    real = [
        ("munich_rent", mb.datasets.munich_rent().drop("rentsqm"), "rent", None, True),
        ("dutchboys", mb.datasets.dutchboys(), "bmi", 3000, True),
        ("mcycle", mb.datasets.motorcycle(), "accel", None, False),
    ]
    for name, frame, target, cap, positive in real:
        features = [c for c in frame.columns if c != target]
        for split in SPLITS:
            train, test = real_split(frame, split, cap)
            rows.append(compare(name, split, train, test, target, features, None, None, positive))
    with OUT.open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
