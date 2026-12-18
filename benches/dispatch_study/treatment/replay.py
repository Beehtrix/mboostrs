"""Refit dispatch forecasts. Use --validate to reproduce the temporal comparison."""

import argparse
import os

for key in [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "POLARS_MAX_THREADS",
    "RAYON_NUM_THREADS",
    "LOKY_MAX_CPU_COUNT",
    "MKL_NUM_THREADS",
]:
    os.environ[key] = "1"
import numpy as np
import pandas as pd
import mboostrs as mb
from pathlib import Path
from scipy.special import expit, ndtr, logit
from scipy.stats import gamma
from sklearn.linear_model import Ridge, LogisticRegression, GammaRegressor
from sklearn.preprocessing import OneHotEncoder, SplineTransformer
from scipy.sparse import hstack, csr_matrix


def load(root):
    jobs = pd.read_csv(root / "dispatch.csv")
    ledger = pd.read_csv(root / "completions.csv")
    assert not ledger.duplicated(["job_id", "revision"]).any()
    latest = ledger.loc[ledger.groupby("job_id").revision.idxmax(), ["job_id", "elapsed_minutes"]]
    assert set(latest.job_id) == set(jobs.job_id)
    return jobs.merge(latest, on="job_id", validate="1:1")


def features(raw):
    f = pd.DataFrame(index=raw.index)
    clock = pd.to_datetime(raw.pickup)
    f["h"] = clock.dt.hour + clock.dt.minute / 60 + clock.dt.second / 3600
    f["we"] = (clock.dt.dayofweek >= 5) * 1.0
    f["day"] = clock.dt.dayofweek
    f["date"] = clock.dt.day
    f["m"] = raw.planned_miles
    f["l"] = np.log1p(f.m)
    f["t"] = raw.traffic_index
    f["u"] = raw.fleet_utilization
    f["c"] = raw.curb_occupancy
    f["p"] = (raw.provider == 6) * 1.0
    f["o"] = raw.origin_zone.astype(str)
    f["d"] = raw.destination_zone.astype(str)
    f["od"] = f.o + "_" + f.d
    f["n"] = raw.navigation_minutes
    f["base"] = 5 + 4 * f.m
    f["lp"] = f.l * f.p
    f["lt"] = (f.l - 1.3) * (f.t - 0.35)
    f["bend"] = expit(6 * (f.l - 1.55)) * expit(22 * (f.t - 0.43))
    f["uc"] = expit(17 * (f.u - 0.62)) * expit(16 * (f.c - 0.48))
    f["gu"] = expit(17 * (f.u - 0.62))
    f["gc"] = expit(16 * (f.c - 0.48))
    f["gt"] = expit(14 * (f.t - 0.48))
    f["tu"] = f.gu * f["gt"]
    f["tc"] = f.gc * f["gt"]
    if "elapsed_minutes" in raw:
        f["y"] = raw.elapsed_minutes
        f["r"] = f.y / f.base
        f["q"] = np.log(f.r)
    return f.reset_index(drop=True)


def central_mb(a, b, variable=True, interaction=False):
    loc = "r ~ bbs(l, knots=7) + bbs(t, knots=6) + bbs(h, knots=16) + bols(we)"
    if interaction:
        loc += " + bols(lt) + bols(bend)"
    spec = {"mu": loc}
    if variable:
        spec["sigma"] = "r ~ bbs(u, knots=6) + bbs(c, knots=5)"
    model = mb.gamlss(spec, a, family=mb.GammaLSS())
    pred = model.predict(newdata=b, type="response")
    mean = pred["mu"] * b.base.values
    shape = pred["sigma"]
    return mean, mean * gamma.ppf(0.9, shape) / shape


def central_stock(a, b):
    def loc(f):
        basis = [f.l, f.l**2, f.l**3, f.t, f.t**2, f.we]
        for k in range(1, 6):
            basis.extend([np.sin(k * np.pi * f.h / 12), np.cos(k * np.pi * f.h / 12)])
        return np.column_stack(basis)

    def var(f):
        return np.column_stack([10 * (f.u - 0.5) ** 2, f.u, f.c, f.c**2])

    X, Z = loc(a), var(a)
    w = np.ones(len(a))
    for _ in range(3):
        g = GammaRegressor(alpha=0.0001, max_iter=1000, tol=1e-8).fit(X, a.r, sample_weight=w)
        v = GammaRegressor(alpha=0.003, max_iter=1000).fit(Z, (a.r / g.predict(X) - 1) ** 2 + 1e-9)
        w = 1 / v.predict(Z)
    mean = g.predict(loc(b)) * b.base.values
    shape = 1 / v.predict(var(b))
    return mean, mean * gamma.ppf(0.9, shape) / shape


def mixture_forecast(f, loc, prob, shift, s0, s1):
    mean = (1 - prob) * np.exp(0.5 * s0**2) + prob * np.exp(shift + 0.5 * s1**2)
    lo, hi = 0.0, 2.0
    for _ in range(32):
        x = (lo + hi) / 2
        cdf = (1 - prob) * ndtr(x / s0) + prob * ndtr((x - shift) / s1)
        lo, hi = np.where(cdf < 0.9, x, lo), np.where(cdf < 0.9, hi, x)
    med = f.base.values * np.exp(loc)
    return med * mean, med * np.exp(x)


def west(a, b, use_mb, interaction=True):
    # Two normal components for log time relative to route length.
    f = pd.concat([a, b], ignore_index=True)
    X = np.c_[f.l, f.l**2, f.l**3, f.t, f.t**2, f["lt"], f.p, f.lp]
    gates = ["gu", "gc", "gt"] + (["uc", "tu", "tc"] if interaction else [])
    Z = f[gates].to_numpy()
    n = len(a)
    q = a.q.values
    w = expit(18 * (q - 0.46 - 0.5 * (a.t.values - 0.35)))
    # Start both arms with stock fits, then refit location and gate in mboostrs for its last three steps.
    for i in range(11):
        s = 1 - w
        if use_mb and i >= 8:
            reg = mb.gam("q ~ bbs(l, knots=7) + bbs(t, knots=6) + bols(lt) + bols(p) + bols(lp)", a, weights=s)
            loc = reg.predict(newdata=f)
            rep = pd.concat([a.assign(event=0.0), a.assign(event=1.0)], ignore_index=True)
            spec = "event ~ " + " + ".join("bols(" + v + ")" for v in gates)
            gate = mb.gam(spec, rep, family="binomial", weights=np.r_[s, w])
            prob = gate.predict(newdata=f, type="response")
        else:
            loc = Ridge(alpha=0.25).fit(X[:n], q, sample_weight=s).predict(X)
            gate = LogisticRegression(C=3, tol=1e-7, max_iter=500).fit(
                np.tile(Z[:n], (2, 1)), np.repeat([0, 1], n), sample_weight=np.r_[s, w]
            )
            prob = gate.predict_proba(Z)[:, 1]
        e = q - loc[:n]
        shift = np.average(e, weights=w)
        s0 = np.sqrt(np.average(e**2, weights=s))
        s1 = np.sqrt(np.average((e - shift) ** 2, weights=w))
        w = expit(logit(prob[:n]) + np.log(s0 / s1) + 0.5 * ((e / s0) ** 2 - ((e - shift) / s1) ** 2))
    return mixture_forecast(b, loc[n:], prob[n:], shift, s0, s1)


def east_location(a, b, use_mb, zones, clock):
    f = pd.concat([a, b], ignore_index=True)
    n = len(a)
    if use_mb:
        spec = "trim ~ bbs(l, knots=12) + bols(p) + bols(lp)"
        if clock:
            spec += " + bbs(h, knots=16) + bols(we) + bbs(h, knots=8, by=we)"
        model = mb.gam(spec, a.assign(trim=a.q.clip(-1.2, 1)))
        loc = model.predict(newdata=f)
        if zones:
            # Partial pooling of geographic residuals, unseen levels have zero effect.
            Z = OneHotEncoder(handle_unknown="ignore").fit(a[["o", "d", "od"]]).transform(f[["o", "d", "od"]])
            reg = Ridge(alpha=5, solver="lsqr", tol=1e-6).fit(Z[:n], np.clip(a.q - loc[:n], -0.8, 0.8))
            loc = loc + reg.predict(Z)
    else:

        def smooth(col, k):
            sm = SplineTransformer(n_knots=k, include_bias=False)
            return sm.fit(a[[col]]).transform(f[[col]])

        basis = [5 * smooth("l", 10), 4 * f[["p", "lp"]].values]
        if clock:
            h = smooth("h", 13)
            basis.extend([3 * h, 2 * h * f.we.values[:, None], 1.5 * h * (f.l.values[:, None] - 1.25)])

        def codes(cols):
            return OneHotEncoder(handle_unknown="ignore").fit(a[cols]).transform(f[cols])

        matrices = [csr_matrix(np.hstack(basis))]
        if zones:
            matrices.extend([codes(["o", "d"]), 0.8 * codes(["od"])])
        if clock:
            matrices.append(codes(["day"]))
        Z = hstack(matrices, format="csr")
        loc = Ridge(alpha=4, solver="lsqr", tol=1e-6).fit(Z[:n], a.q.clip(-1.2, 1)).predict(Z)
    return loc[n:]


def east(a, b, use_mb, zones=True, clock=True):
    loc = east_location(a, b, use_mb, zones, clock)
    held = np.zeros(len(a))
    for ix in np.array_split(np.arange(len(a)), 4):
        held[ix] = east_location(a.drop(ix).reset_index(drop=True), a.iloc[ix], use_mb, zones, clock)
    # Use cross-fitted residuals for smearing and tail estimation.
    e = a.q - held

    def calibrate(x):
        high = x.p.values
        long = (x.l > 1.7) * 1.0
        return np.c_[high, long, high * long, (x.l < 0.7) * 1.0, x.we]

    X = calibrate(a)
    mean = Ridge(alpha=100).fit(X, np.exp(e)).predict(calibrate(b))

    # Quantile by provider and distance, shrinking to the portfolio.
    def group(x):
        return np.where(x.p > 0, 3, np.digitize(x.m, [1.1, 4.0]))

    q90 = np.quantile(e, 0.9)
    offsets = []
    for i in range(4):
        g = e[group(a) == i]
        offsets.append((len(g) * np.quantile(g, 0.9) + 100 * q90) / (len(g) + 100))
    # Adjust to recent conditions with half of the log displacement between halves.
    early = a.date <= int(a.date.max() / 2)
    first = east_location(a[early].reset_index(drop=True), a[~early], use_mb, zones, clock)
    shift = np.mean(np.clip(a[~early].q.values - first, -0.8, 0.8))
    fit = b.base.values * np.exp(loc + 0.5 * shift)
    return fit * mean, fit * np.exp(np.asarray(offsets)[group(b)])


def loss(y, r):
    return np.maximum(r - y, 9 * (y - r))


def metrics(y, m, r):
    return [np.mean(loss(y, r)), np.mean(r >= y), np.sqrt(np.mean((m - y) ** 2)), np.mean(m - y)]


def compare(portfolio, a, b):
    if portfolio == "central":
        return central_stock(a, b), central_mb(a, b)
    if portfolio == "west":
        return west(a, b, False), west(a, b, True)
    if portfolio == "east":
        return east(a, b, False), east(a, b, True)
    raise ValueError(portfolio)


def validate(data):
    overall = []
    for p, x in data.groupby("portfolio"):
        test = pd.to_datetime(x.pickup).dt.day > 22
        a, b = features(x[~test]), features(x[test])
        print(p, len(a), len(b))
        stock, treatment = compare(p, a, b)
        simple = b.n.values + np.quantile(a.y - a.n, 0.9)
        options = {
            "common": (b.n.values + (a.y - a.n).mean(), simple),
            "ratio": (b.n.values * (a.y / a.n).mean(), b.n.values * np.quantile(a.y / a.n, 0.9)),
            "stock": stock,
            "mb": treatment,
        }
        winner = min(["stock", "mb", "common", "ratio"], key=lambda k: np.mean(loss(b.y, options[k][1])))
        mean, r = options[winner]
        print("selected", winner)
        overall.append([metrics(b.y, *pair) for pair in [*options.values(), options[winner]]])
        if p == "central":
            options["fixed spread"] = central_mb(a, b, variable=False)
            options["traffic interaction"] = central_mb(a, b, interaction=True)
            groups = {
                "edge": abs(b.u - 0.5) >= 0.30,
                "middle": abs(b.u - 0.5) < 0.15,
                "busy long": (b.t > 0.5) & (b.m > 4),
                "curb high": b.c > 0.6,
                "curb low": b.c < 0.25,
            }
        if p == "west":
            options["additive"] = west(a, b, winner == "mb", interaction=False)
            groups = {
                "both": (b.u > 0.65) & (b.c > 0.5),
                "neither": (b.u <= 0.65) & (b.c <= 0.5),
                "fleet only": (b.u > 0.65) & (b.c <= 0.5),
                "curb only": (b.u <= 0.65) & (b.c > 0.5),
            }
        if p == "east":
            options["no zones"] = east(a, b, winner == "mb", zones=False)
            options["no clock"] = east(a, b, winner == "mb", clock=False)
            groups = {
                "provider6": b.p > 0,
                "others": b.p == 0,
                "new route": ~b.od.isin(a.od),
                "known route": b.od.isin(a.od),
            }
        for name, (m, reserve) in options.items():
            print(name, np.round(metrics(b.y, m, reserve), 4))
        groups.update({"long": b.m >= 5, "short": b.m < 2, "legacy": x.loc[test, "feed"].values == "legacy"})
        for name, idx in groups.items():
            print(
                name,
                sum(idx),
                np.round(
                    [
                        *metrics(b.y[idx], b.n.values[idx], simple[idx])[:2],
                        *metrics(b.y[idx], mean[idx], r[idx])[:2],
                        np.mean(b.y[idx]),
                        np.mean(mean[idx]),
                        np.mean(r[idx]),
                    ],
                    3,
                ),
            )
        print("relative residual spread")
        print([round(np.std((b.y / mean)[idx]), 3) for idx in groups.values()])
        print("stock cost minus mb cost by day")
        print(
            (loss(b.y, stock[1]) - loss(b.y, treatment[1]))
            .groupby(pd.to_datetime(x.loc[test, "pickup"]).dt.day.values)
            .mean()
            .round(3)
        )
    print("aggregate", np.mean(overall, axis=0))


# Fixed from the April 23-30 comparison. Re-estimate every fit on all of April.
WINNER = {"central": "mb", "east": "stock", "west": "mb"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--new", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--review", type=Path)
    args = parser.parse_args()
    np.random.seed(42)
    data = load(args.data).sort_values("pickup", kind="stable")
    if args.review:
        flags = pd.DataFrame(
            {
                "zero_passengers": data.passengers.eq(0),
                "nine_passengers": data.passengers.eq(9),
                "planned_miles_above_elapsed_minutes": data.planned_miles > data.elapsed_minutes,
                "above_four_times_navigation": data.elapsed_minutes > 4 * data.navigation_minutes,
            }
        )
        review = pd.concat([data[["job_id", "portfolio"]], flags], axis=1)
        review[flags.any(axis=1)].to_csv(args.review, index=False)
        print("Review flags", flags.sum().to_dict())
    if args.validate:
        print("Cost / coverage / mean RMSE / mean bias")
        validate(data)
    new = pd.read_csv(args.new)
    assert new.job_id.is_unique
    columns = ["mean", "reserve", "stock_reserve", "mb_reserve"]
    out = new[["job_id"]].copy()
    out[columns] = np.nan
    for p, rows in new.groupby("portfolio"):
        a, b = features(data[data.portfolio == p]), features(rows)
        stock, treatment = compare(p, a, b)
        mean, reserve = treatment if WINNER[p] == "mb" else stock
        out.loc[rows.index, columns] = np.column_stack([mean, reserve, stock[1], treatment[1]])
    assert np.isfinite(out[columns]).all().all() and (out[columns] > 0).all().all()
    out.to_csv(args.out, index=False)
    assert pd.read_csv(args.out).job_id.equals(new.job_id)
    print("Verified predictions for", len(new), "jobs")


if __name__ == "__main__":
    main()
