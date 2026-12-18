"""Prototype of the double model in plan step 2, against the copula and a hand-written LSS model.

The double model fits the mean with autofit, then the spread with
autofit(family="gammareg") on out-of-fold squared residuals (Gaussian) or
out-of-fold unit deviances (Gamma), then alternates: the mean's kept stages
are refitted through staged() with weights 1/sigma_i^2 (Gaussian) or
1/phi_i (Gamma), and the spread search is rerun on the new out-of-fold
residuals, until the selected terms stop changing (at most three rounds).
Two joint refits of the found mu and sigma formulas follow:

  reml      mb.gamlss: one penalized likelihood, smoothing chosen by REML.
            Skipped when a formula holds a btree; brad's ARD weights are
            removed because the REML path cannot read them (plan, check 6).
  boosting  gamboostLSS with bbs(x) rewritten as bols(x) + bbs(x,
            center=TRUE, df=1); brad keeps the df autofit chose and btree is
            kept; mstop by tune_mstop up to 10000. brad at df=1 could not fit
            sim_wiggly's x1*x2 surface (boosting_refit.py).

Arms, all fitted on the same training rows of each split:
  gauss            autofit, Gaussian, quantiles of the out-of-fold residuals
  copula           autofit(copula=True), as in benches/copula_vs_lss
  lss_hand         gamboostLSS with the hand-written smooths for every
                   parameter (GammaLSS(stabilization="MAD") on positive
                   responses as in benches/copula_vs_lss, GaussianLSS otherwise)
  dm_gauss, dm_gauss_reml, dm_gauss_boosting
  dm_gamma, dm_gamma_reml, dm_gamma_boosting   (positive responses only)

Scores on the held-out 25% of each of five random splits (the splits of
benches/copula_vs_lss): CRPS from 99 quantiles, negative log-likelihood per
row (not for the quantile-based gauss and copula arms), and coverage and
width of the central 90% interval. Run from the repository root:

    .venv/bin/python benches/double_model/prototype.py

Writes benches/double_model/results_prototype.jsonl.
"""
from __future__ import annotations

import json
import re
import sys
import time
import traceback
import warnings
from pathlib import Path
from statistics import NormalDist

import numpy as np
import polars as pl
from scipy import stats

import mboostrs as mb

sys.path.insert(0, str(Path(__file__).resolve().parent))
from residual_targets import simulate  # noqa: E402

OUT = Path(__file__).with_name("results_prototype.jsonl")
LEVELS = np.array([k / 100 for k in range(1, 100)])
Z = np.array([NormalDist().inv_cdf(p) for p in LEVELS])
SPLITS = range(5)
ROUNDS = 3


# ── data and scores ─────────────────────────────────────────────────────────

def lognormal_frame(n: int = 2000, seed: int = 11) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    x1, x2 = rng.uniform(-2, 2, n), rng.uniform(0, 2, n)
    y = np.exp(1 + np.sin(x1) + (0.2 + 0.3 * x2) * rng.normal(size=n))
    return pl.DataFrame({"x1": x1, "x2": x2, "y": y})


def datasets() -> dict[str, tuple[pl.DataFrame, str, str, bool]]:
    rent = mb.datasets.munich_rent().select(
        "rent", "area", "yearc", pl.col("location").cast(pl.Utf8), "bath", "kitchen", "cheating")
    rent_rhs = ("bbs(area, df=4) + bbs(yearc, df=4) + bols(location) + bols(bath) "
                "+ bols(kitchen) + bols(cheating)")
    sim_rhs = "bbs(x1, df=4) + bbs(x2, df=4) + bbs(x3, df=4) + bbs(x4, df=4)"
    return {
        "munich_rent": (rent, "rent", rent_rhs, True),
        "dutchboys_bmi": (mb.datasets.dutchboys(), "bmi", "bbs(age, df=4)", True),
        "lognormal_sim": (lognormal_frame(), "y", "bbs(x1, df=4) + bbs(x2, df=4)", True),
        "sim_smooth": (simulate("smooth", 2000, np.random.default_rng(5))[0], "y", sim_rhs, False),
        "sim_wiggly": (simulate("wiggly", 2000, np.random.default_rng(6))[0], "y", sim_rhs, False),
    }


def crps(Q: np.ndarray, y: np.ndarray) -> float:
    u = y[:, None] - np.sort(Q, 1)
    return float(np.mean(2 * np.mean(np.maximum(LEVELS * u, (LEVELS - 1) * u), axis=1)))


def interval(Q: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    lo, hi = Q[:, 4], Q[:, 94]
    return float(np.mean((y >= lo) & (y <= hi))), float(np.mean(hi - lo))


def normal_pred(mu, sd, y):
    Q = mu[:, None] + sd[:, None] * Z[None, :]
    return Q, float(-np.mean(stats.norm.logpdf(y, mu, sd)))


def gamma_pred(mu, shape, y):
    scale = mu / shape
    Q = stats.gamma.ppf(LEVELS[None, :], shape[:, None], scale=scale[:, None])
    return Q, float(-np.mean(stats.gamma.logpdf(y, shape, scale=scale)))


# ── double model ────────────────────────────────────────────────────────────

def kept_rhs(model) -> list[tuple]:
    return [(s.spec.name, s.spec.rhs, s.spec.nu, s.spec.max_mstop, s.spec.env) for s in model.active_stages]


def selected_terms(model) -> list[str]:
    out = []
    for s in model.active_stages:
        sel = s.model.selected() if callable(s.model.selected) else s.model.selected
        out += [f"{s.spec.name}:{t}" for t in sorted({str(v) for v in sel})]
    return sorted(out)


def rerun_weighted(train, target, family, stages, weights):
    """The kept stages refitted through staged() with weights; stages after the first keep the CV gate."""
    name, rhs, nu, max_mstop, env = stages[0]
    model = mb.staged(train, target, rhs, family=family, weights=weights, name=name, nu=nu,
                      max_mstop=max_mstop, env=env, seed=0)
    for name, rhs, nu, max_mstop, env in stages[1:]:
        model = model.boost(rhs, name=name, nu=nu, max_mstop=max_mstop, env=env, gate="cv")
    return model


def unit_deviance_gamma(y, mu):
    return 2 * (-np.log(y / mu) + (y - mu) / mu)


def spread_target(kind, y, oof_mu):
    if kind == "gauss":
        t = (y - oof_mu) ** 2
    else:
        t = unit_deviance_gamma(y, oof_mu)
    return np.maximum(t, 1e-6 * float(np.mean(t)))


def double_model(train, target, kind):
    """Returns the final mean model, spread model and a per-round log."""
    family = "gaussian" if kind == "gauss" else "gammareg"
    y = train[target].to_numpy()
    features = [c for c in train.columns if c != target]
    mean = mb.autofit(train, target, family=family, seed=0)
    stages = kept_rhs(mean)
    log = []
    previous = None
    for round_ in range(ROUNDS):
        oof = np.asarray(mean.oof_predictions(), dtype=float)
        ok = np.isfinite(oof)
        frame = train.select(features).with_columns(pl.Series("t", spread_target(kind, y, np.where(ok, oof, np.nanmean(oof)))))
        spread = mb.autofit(frame, "t", family="gammareg", seed=0)
        terms = (selected_terms(mean), selected_terms(spread))
        log.append({"round": round_, "mean_terms": terms[0], "spread_terms": terms[1]})
        if terms == previous:
            break
        previous = terms
        if round_ == ROUNDS - 1:
            break
        w = 1.0 / np.asarray(spread.predict(train.select(features)), dtype=float)
        mean = rerun_weighted(train, target, family, stages, w / np.mean(w))
    return mean, spread, log


# ── joint refits ────────────────────────────────────────────────────────────

def joined(stages) -> tuple[str, dict]:
    env: dict = {}
    for *_, e in stages:
        env.update(e or {})
    return " + ".join(rhs for _, rhs, *_ in stages), env


def strip_ard(rhs: str) -> str:
    return re.sub(r",\s*weights=ard", "", rhs)


def match_df(rhs: str) -> str:
    terms = [t.strip() for t in mb_split(rhs)]
    out = []
    for t in terms:
        m = re.fullmatch(r"bbs\((\w+)(.*)\)", t)
        if m and "%X%" not in t and "by=" not in t:
            col, rest = m.group(1), m.group(2)
            rest = re.sub(r",\s*df=\d+", "", rest)
            out += [f"bols({col})", f"bbs({col}{rest}, center=TRUE, df=1)"]
        else:
            out.append(t)
    return " + ".join(dict.fromkeys(out))


def mb_split(rhs: str) -> list[str]:
    from mboostrs.staged import _split_top_level_terms
    return _split_top_level_terms(rhs)


def refit_reml(train, test, target, lss_family, mu_stages, sigma_stages):
    mu_rhs, _ = joined(mu_stages)
    sigma_rhs, _ = joined(sigma_stages)
    if "btree(" in mu_rhs + sigma_rhs:
        return None, {"skipped": "btree in a formula"}
    spec = {"mu": f"{target} ~ {strip_ard(mu_rhs)}", "sigma": f"{target} ~ {strip_ard(sigma_rhs)}"}
    model = mb.gamlss(spec, train, family=lss_family)
    params = {p: np.asarray(model.predict(test, parameter=p, type="response", extrapolation="clip"), dtype=float)
              for p in ("mu", "sigma")}
    return params, {"ard_removed": "weights=ard" in mu_rhs + sigma_rhs}


def refit_boosting(train, test, target, lss_family, mu_stages, sigma_stages):
    mu_rhs, env1 = joined(mu_stages)
    sigma_rhs, env2 = joined(sigma_stages)
    spec = {"mu": f"{target} ~ {match_df(mu_rhs)}", "sigma": f"{target} ~ {match_df(sigma_rhs)}"}
    env = {**env1, **env2}
    tuned = mb.tune_mstop(spec, train, family=lss_family, folds=5, max_mstop=10000, seed=0, env=env)
    model = mb.gamboostLSS(spec, train, family=lss_family, mstop=tuned.mstop, env=env)
    params = {p: np.asarray(v, dtype=float) for p, v in model.predict(test, type="response").items()}
    return params, {"mstop": int(tuned.mstop), "at_boundary": bool(tuned.at_boundary)}


# ── arms ────────────────────────────────────────────────────────────────────

def arm_gauss_copula(train, test, target, copula):
    model = mb.autofit(train, target, surrogate="none", folds=5, seed=0, max_mstop=2000, copula=copula)
    if copula:
        eta = model.predict(test, type="link")
        s = float(np.nanstd(model.residuals(oof=True, type="link")))
        Q = np.column_stack([model.copula_warp.inverse(eta + s * z) for z in Z])
    else:
        mu = model.predict(test)
        r = model.residuals(oof=True, type="response")
        Q = mu[:, None] + np.quantile(r[np.isfinite(r)], LEVELS)[None, :]
    return Q, None, {"active": [s.spec.name for s in model.active_stages]}


def arm_lss_hand(train, test, target, rhs, positive):
    fam = mb.GammaLSS(stabilization="MAD") if positive else mb.GaussianLSS()
    spec = {"mu": f"{target} ~ {rhs}", "sigma": f"{target} ~ {rhs}"}
    tuned = mb.tune_mstop(spec, train, family=fam, folds=5, max_mstop=4000, seed=0)
    model = mb.gamboostLSS(spec, train, family=fam, mstop=tuned.mstop)
    p = {k: np.asarray(v, dtype=float) for k, v in model.predict(test, type="response").items()}
    y = test[target].to_numpy()
    if positive:
        Q, nll = gamma_pred(p["mu"], p["sigma"], y)
    else:
        Q, nll = normal_pred(p["mu"], p["sigma"], y)
    return Q, nll, {"mstop": int(tuned.mstop)}


def double_arms(train, test, target, kind):
    """Yields (arm, Q, nll, info) for the double model and its two refits."""
    y = test[target].to_numpy()
    features = [c for c in train.columns if c != target]
    t0 = time.perf_counter()
    mean, spread, log = double_model(train, target, kind)
    mu = np.asarray(mean.predict(test), dtype=float)
    v = np.asarray(spread.predict(test.select(features)), dtype=float)
    base = f"dm_{kind}"
    info = {"rounds": len(log), "log": log, "seconds_fit": round(time.perf_counter() - t0, 1)}
    if kind == "gauss":
        Q, nll = normal_pred(mu, np.sqrt(v), y)
        lss_family = mb.GaussianLSS()
    else:
        Q, nll = gamma_pred(mu, 1.0 / v, y)
        lss_family = mb.GammaLSS()
    yield base, Q, nll, info
    mu_stages, sigma_stages = kept_rhs(mean), kept_rhs(spread)
    for name, fn in (("reml", refit_reml), ("boosting", refit_boosting)):
        t1 = time.perf_counter()
        try:
            params, rinfo = fn(train, test, target, lss_family, mu_stages, sigma_stages)
        except Exception as exc:  # recorded, not hidden
            yield f"{base}_{name}", None, None, {"error": f"{type(exc).__name__}: {exc}"[:400],
                                                  "trace": traceback.format_exc()[-800:]}
            continue
        if params is None:
            yield f"{base}_{name}", None, None, rinfo
            continue
        if kind == "gauss":
            Q, nll = normal_pred(params["mu"], params["sigma"], y)
        else:
            Q, nll = gamma_pred(params["mu"], params["sigma"], y)
        yield f"{base}_{name}", Q, nll, {**rinfo, "seconds_fit": round(time.perf_counter() - t1, 1)}


def main() -> None:
    warnings.simplefilter("ignore")
    only = set(sys.argv[1:])
    with OUT.open("a") as fh:
        for name, (frame, target, rhs, positive) in datasets().items():
            if only and name not in only:
                continue
            for split in SPLITS:
                rng = np.random.default_rng(1000 + split)
                test_mask = rng.uniform(size=frame.height) < 0.25
                train, test = frame.filter(~pl.Series(test_mask)), frame.filter(pl.Series(test_mask))
                y = test[target].to_numpy()
                results = []
                for arm in ("gauss", "copula", "lss_hand"):
                    t0 = time.perf_counter()
                    if arm == "lss_hand":
                        Q, nll, info = arm_lss_hand(train, test, target, rhs, positive)
                    else:
                        Q, nll, info = arm_gauss_copula(train, test, target, arm == "copula")
                    results.append((arm, Q, nll, {**info, "seconds": round(time.perf_counter() - t0, 1)}))
                for kind in (("gauss", "gamma") if positive else ("gauss",)):
                    results += list(double_arms(train, test, target, kind))
                for arm, Q, nll, info in results:
                    row = {"dataset": name, "split": split, "arm": arm, "n_train": train.height, "n_test": test.height}
                    if Q is not None:
                        cov, width = interval(Q, y)
                        row.update(crps=crps(Q, y), nll=nll, cov90=cov, width90=width)
                    row.update(info)
                    fh.write(json.dumps(row) + "\n")
                    fh.flush()
                    print(name, split, arm, {k: (round(v, 4) if isinstance(v, float) else v)
                                             for k, v in row.items() if k in ("crps", "nll", "cov90", "rounds", "error", "skipped")},
                          flush=True)


if __name__ == "__main__":
    main()
