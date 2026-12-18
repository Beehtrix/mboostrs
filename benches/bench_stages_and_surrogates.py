"""Paired outer-split ablations for the staged and distributional workflows."""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import polars as pl

import mboostrs as mb
from benches.bench_autofit_vs_autospec import KUMO_TASKS

DATA = Path(__file__).with_name("fit_heldout") / "data"
OUTER_SEEDS = (5000, 5001, 5002)
LEVELS = np.linspace(0.01, 0.99, 99)
# A gain counts if CRPS improves by at least 1% on at least two of three splits.
PRACTICAL_CRPS_GAIN = 0.01
STAGES = ("pairs", "surface", "tree")


def load_table(dataset):
    if dataset in KUMO_TASKS:
        return pl.read_parquet(DATA / f"{dataset}.parquet"), "gaussian", "GaussianLSS"
    if dataset == "munich":
        return mb.datasets.munich_rent().drop("rentsqm", "district").rename({"rent": "y"}), "gammareg", "GammaLSS"
    if dataset == "binary":
        from sklearn.datasets import load_breast_cancer

        table = load_breast_cancer()
        return pl.DataFrame(table.data, schema=[f"x{k}" for k in range(30)]).with_columns(
            y=pl.Series(table.target)), "binomial", None
    return mb.datasets.polio().drop("date").rename({"cases": "y"}), "nbinomial", "NBinomialLSS"


def scalar_predictions(model, held, family):
    mu = model.predict(held)
    if family == "binomial":
        return mu, (LEVELS[None, :] > 1.0 - mu[:, None]).astype(float)
    effects = np.nanquantile(model.residuals(oof=True), LEVELS)
    q = mu[:, None] + effects
    if family == "nbinomial":
        q = np.maximum(np.rint(q), 0.0)
    if family == "gammareg":
        q = np.maximum(q, 0.0)
    return mu, q


def distribution_predictions(model, family, held):
    p = model.params(held) if isinstance(model, mb.DoubleModel) else model.predict(held, type="response")
    return family.mean(p), family.quantile(LEVELS[:, None], p).T


def _kumo_predict(kumo, train, held, family, seed):
    feature_names = held.columns
    if family == "binomial":
        training = train.with_columns(pl.col("y").cast(pl.String))
        p = kumo.classify(training, held, target="y", features=feature_names, seed=seed, num_estimators=2)
        mu = p["probability::1"].to_numpy()
        return mu, (LEVELS[None, :] > 1.0 - mu[:, None]).astype(float)
    p = kumo.predict(train, held, target="y", features=feature_names,
                     seed=seed, num_estimators=2, quantiles=list(LEVELS))
    q = np.sort(p.select([name for name in p.columns if name.startswith("q")]).to_numpy(), axis=1)
    return p["mean"].to_numpy(), q


def _manual_terms(train, dataset):
    if dataset == "munich":
        return "bbs(area) + bbs(yearc) + bols(location) + bols(bath) + bols(kitchen) + bols(cheating)"
    if dataset == "polio":
        return "bbs(year) + bols(month)"
    from mboostrs._names import quote_name

    return " + ".join(f"{'bols' if train[c].n_unique() < 8 else 'bbs'}({quote_name(c)})"
                      for c in train.columns if c != "y")


def evaluate_table(dataset, output, cap, budget, seeds, arms):
    from onceover_kumo import KumoModel

    frame, family, lss = load_table(dataset)
    model_type = "classification" if family == "binomial" else "regression"
    for seed in seeds:
        rng = np.random.default_rng(seed)
        idx = rng.permutation(frame.height)
        k = int(0.8 * len(idx))
        train = frame[idx[:min(k, cap)].tolist()]
        test = frame[idx[k:k + 1000].tolist()]
        y = test["y"].cast(pl.Float64).to_numpy()
        held = test.drop("y")
        options = dict(folds=3, max_mstop=budget, seed=seed)
        kumo = None

        def get_kumo():
            nonlocal kumo
            if kumo is None:
                kumo = KumoModel(task=model_type)
            return kumo

        for arm in arms:
            if (arm.startswith("double_") or arm == "manual_lss") and lss is None:
                continue
            info = dict(dataset=dataset, seed=seed, arm=arm, n_train=len(train), n_test=len(test),
                        max_mstop=budget, kind=family)
            started = time.perf_counter()
            try:
                if arm == "kumo":
                    mu, q = _kumo_predict(get_kumo(), train, held, family, seed)
                elif arm == "manual_lss":
                    fam = getattr(mb, lss)()
                    rhs = _manual_terms(train, dataset)
                    formulas = {p: f"y ~ {rhs}" for p in fam.param_names}
                    tuned = mb.tune_mstop(formulas, train, family=fam, **options)
                    mu, q = distribution_predictions(tuned.model, fam, held)
                    info["boundary"] = tuned.at_boundary
                elif arm.startswith("double_"):
                    method = arm.removeprefix("double_")
                    fit = mb.autofit(train, "y", family=lss.lower(), joint_refit=method, **options)
                    mu, q = distribution_predictions(fit, fit.family, held)
                    info.update(rounds=len(fit.rounds), converged=fit.converged, joint=fit.joint_refit,
                                active={"mu": [s.spec.name for s in fit.mean_model.active_stages],
                                        "sigma": [s.spec.name for s in fit.spread_model.active_stages]})
                else:
                    policy = {"main": dict(max_pairs=0, include_radial=False, include_tree=False),
                              "no_pairs": dict(max_pairs=0), "no_surface": dict(include_radial=False),
                              "no_tree": dict(include_tree=False)}.get(arm, {})
                    if arm == "autofit_kumo":
                        policy["surrogate"] = KumoModel(task="regression") if family == "binomial" else get_kumo()
                    fit = mb.autofit(train, "y", family=family, **options, **policy)
                    mu, q = scalar_predictions(fit, held, family)
                    info["active"] = [s.spec.name for s in fit.active_stages]
                e = y[:, None] - q
                crps = np.mean((mu - y) ** 2) if family == "binomial" else 2 * np.mean(
                    np.maximum(LEVELS * e, (LEVELS - 1) * e))
                info.update(crps=float(crps), rmse=float(np.sqrt(np.mean((mu - y) ** 2))),
                            coverage=float(np.mean((q[:, 4] <= y) & (y <= q[:, 94]))), status="ok")
            except Exception as exc:  # A failed arm is part of the result.
                info.update(error=f"{type(exc).__name__}: {exc}", status="failed")
            info["seconds"] = round(time.perf_counter() - started, 3)
            with output.open("a") as stream:
                stream.write(json.dumps(info, allow_nan=False) + "\n")
            print(dataset, seed, arm, info["status"], info.get("crps", info.get("error")), flush=True)


ARMS = ("main", "autofit", "no_pairs", "no_surface", "no_tree", "autofit_kumo", "kumo",
        "double_none", "double_reml", "double_boosting", "manual_lss")


def summarize(paths):
    rows = [json.loads(line) for path in paths for line in path.read_text().splitlines()]
    indexed = {(r["dataset"], r["seed"], r["arm"]): r for r in rows}
    if len(indexed) != len(rows):
        raise ValueError("Expected unique dataset, seed and arm combinations")
    chosen = {}
    for dataset in sorted({r["dataset"] for r in rows}):
        for arm in ARMS:
            selected = [row for row in rows if row["dataset"] == dataset and row["arm"] == arm]
            if not selected:
                continue
            pairs = [(row, indexed.get((dataset, row["seed"], "autofit"))) for row in selected]
            paired = [(row, base) for row, base in pairs
                      if base is not None and base["status"] == row["status"] == "ok"]
            record = {"runs": len(selected), "failures": sum(r["status"] != "ok" for r in selected),
                      "seconds": float(np.mean([r["seconds"] for r in selected]))}
            for field in ("crps", "rmse", "coverage"):
                d = np.asarray([row[field] - base[field] for row, base in paired])
                record[field] = None if d.size == 0 else {"mean_change": float(d.mean()),
                                                           "split_sd": float(d.std(ddof=1)) if d.size > 1 else None}
            stage_lists = [r.get("active") for r in selected if isinstance(r.get("active"), list)]
            if stage_lists:
                record["acceptance"] = {stage: float(np.mean([stage in terms for terms in stage_lists]))
                                        for stage in STAGES}
            record["material_crps_wins"] = sum(row["crps"] <= (1 - PRACTICAL_CRPS_GAIN) * base["crps"]
                                               for row, base in paired)
            if arm.startswith("no_"):
                record["material_full_wins"] = sum(base["crps"] <= (1 - PRACTICAL_CRPS_GAIN) * row["crps"]
                                                   for row, base in paired)
            chosen[f"{dataset}:{arm}"] = record
    print(json.dumps(chosen, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=(*KUMO_TASKS, "munich", "binary", "polio"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-rows", type=int, default=850)
    parser.add_argument("--max-mstop", type=int, default=160)
    parser.add_argument("--seeds", type=int, nargs="+", default=OUTER_SEEDS)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--summarize", type=Path, nargs="+")
    args = parser.parse_args()
    if args.summarize:
        summarize(args.summarize)
    elif args.dataset and args.output:
        warnings.simplefilter("ignore")
        evaluate_table(args.dataset, args.output, args.max_rows, args.max_mstop, args.seeds, args.arms)
    else:
        parser.error("provide --dataset and --output, or --summarize")


if __name__ == "__main__":
    main()
