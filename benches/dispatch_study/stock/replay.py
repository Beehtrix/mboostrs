"""Fit dispatch models using the April CSVs. See memo.md for validation."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit, ndtr, ndtri
from scipy.optimize import minimize
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder
from scipy import sparse


def load_train(data):
    dispatch = pd.read_csv(Path(data) / "dispatch.csv", parse_dates=["pickup"])
    ledger = pd.read_csv(Path(data) / "completions.csv")
    assert not ledger.duplicated(["job_id", "revision"]).any()
    latest = ledger.sort_values("revision").drop_duplicates("job_id", keep="last")
    train = dispatch.merge(latest[["job_id", "elapsed_minutes"]], validate="one_to_one")
    assert len(train) == len(dispatch) and (train.elapsed_minutes > 0).all()
    return train


def design(x, portfolio):
    m = np.log(x.planned_miles.to_numpy())
    a = np.log(x.navigation_minutes.to_numpy())
    t = x.traffic_index.to_numpy()
    h = (x.pickup.dt.hour + x.pickup.dt.minute / 60).to_numpy() * np.pi / 12
    we = (x.pickup.dt.dayofweek >= 5).to_numpy()
    u, b = x.fleet_utilization.to_numpy(), x.curb_occupancy.to_numpy()
    provider6 = (x.provider == 6).to_numpy()
    cols = [m, m * m, a, t]
    if portfolio == "central":
        cols += [t * t]
    if portfolio == "west":
        cols = [np.log1p(x.planned_miles), t]
    if portfolio != "west":
        cols += [we]
        for i in range(1, 6):
            cols += [np.cos(i * h), np.sin(i * h)]
        for k in np.arange(-0.6, 2.8, 0.45):
            cols += [np.maximum(m - k, 0)]
    if portfolio != "central":
        cols += [provider6]
    if portfolio == "east":
        cols += [
            x.origin_zone == x.destination_zone,
            we * np.sin(h),
            we * np.cos(h),
            we * np.cos(2 * h),
            we * np.sin(2 * h),
            provider6 * m,
        ]
    return np.column_stack(cols).astype(float), u, b


def distribution(train, new, p, flat=False):
    """Conditional mean and 90th percentile. flat is a validation ablation."""
    X, u, b = design(train, p)
    Z, v, c = design(new, p)
    y = np.log(train.elapsed_minutes.to_numpy())
    if p == "central":
        # Profile lognormal likelihood over the spread coefficients.
        def scale(a, r, s):
            return np.clip(a[0] + a[1] * r + a[2] * s + a[3] * s * r, 0.05, 1.0)

        def fit(a):
            sd = scale(a, (u - 0.5) ** 2, b)
            model = Ridge(alpha=0.45).fit(X, y + 0.5 * sd**2, sample_weight=(0.3 / sd) ** 2)
            e = y - model.predict(X) + 0.5 * sd**2
            return model, np.mean(np.log(sd) + 0.5 * (e / sd) ** 2)

        a = minimize(lambda a: fit(a)[1], [0.15, 2, 0.15, 0], method="BFGS", tol=1e-7).x
        model = fit(a)[0]
        sd = scale(a, (v - 0.5) ** 2, c)
        if flat:
            sd = np.full_like(sd, np.std(y - model.predict(X)))
        mu = model.predict(Z)
        return np.exp(mu), np.exp(mu - 0.5 * sd**2 + ndtri(0.9) * sd)

    # A second log-duration component for the long right tail.
    def gate(a, r, s):
        return a[0] + a[1] * expit((r - a[2]) * a[3]) * expit((s - a[4]) * a[5])

    pars = [0.02, 0.44, 0.6, 17, 0.45, 16, 0.22, 0.24, 0.95]
    bounds = [
        (0.001, 0.08),
        (0.1, 0.8),
        (0.35, 0.85),
        (3, 60),
        (0.2, 0.75),
        (3, 60),
        (0.1, 0.45),
        (0.1, 0.6),
        (0.5, 1.5),
    ]
    model = Ridge(alpha=0.1).fit(X, y)
    for _ in range(18):
        e = y - model.predict(X)

        def density(a, residual=e):
            g = gate(a, u, b)
            normal = (1 - g) * np.exp(-0.5 * (residual / a[6]) ** 2) / a[6]
            delayed = g * np.exp(-0.5 * ((residual - a[8]) / a[7]) ** 2) / a[7]
            return normal, delayed

        pars = minimize(lambda a: -np.log(sum(density(a))).sum(), pars, bounds=bounds, method="L-BFGS-B").x
        normal, delayed = density(pars)
        weight = delayed / (normal + delayed)
        s, d, delta = pars[6:]
        precision = (1 - weight) + weight * (s / d) ** 2
        adjusted = y - delta * weight * (s / d) ** 2 / precision
        model = Ridge(alpha=0.1).fit(X, adjusted, sample_weight=precision)
    mu = model.predict(Z)
    prob = gate(pars, v, c)
    if flat:
        prob = np.full_like(prob, weight.mean())
    mean = (1 - prob) * np.exp(mu + 0.5 * s * s) + prob * np.exp(mu + delta + 0.5 * d * d)
    # Invert the fitted mixture CDF on the log scale.
    lo, hi = np.zeros(len(mu)), np.full(len(mu), 4.0)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        below = (1 - prob) * ndtr(mid / s) + prob * ndtr((mid - delta) / d) < 0.9
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    return mean, np.exp(mu + mid)


def zone_features(x):
    return pd.DataFrame(
        dict(
            origin=x.origin_zone,
            dest=x.destination_zone,
            route=x.origin_zone.astype(str) + "_" + x.destination_zone.astype(str),
        )
    )


def east(train, new, az, ar, extra=False, dated=True):
    X = design(train, "east")[0]
    Z = design(new, "east")[0]
    if dated:
        X = np.column_stack((X, train.pickup < pd.Timestamp("2026-04-14")))
        Z = np.column_stack((Z, new.pickup < pd.Timestamp("2026-04-14")))
    # Optional validation ablation to check additional booking fields.
    if extra:
        fields = [
            "fleet_utilization",
            "curb_occupancy",
            "queue_depth",
            "passengers",
            "seats",
            "gps_error_m",
            "signal_dbm",
            "device_charge",
        ]

        def more(x):
            return np.column_stack([x[fields].fillna(0), x.feed == "legacy", x.passengers.isna()])

        extra_x = more(train)
        X = np.column_stack((X, extra_x / extra_x.std(axis=0)))
        Z = np.column_stack((Z, more(new) / extra_x.std(axis=0)))
    A, B = [X], [Z]
    for keys, penalty in [(["origin", "dest"], az), (["route"], ar)]:
        if penalty:
            enc = OneHotEncoder(handle_unknown="ignore")
            A.append(enc.fit_transform(zone_features(train)[keys]) / np.sqrt(penalty))
            B.append(enc.transform(zone_features(new)[keys]) / np.sqrt(penalty))
    A = sparse.hstack(A, format="csr") if len(A) > 1 else X
    B = sparse.hstack(B, format="csr") if len(B) > 1 else Z
    y = np.log(train.elapsed_minutes.to_numpy())
    w = np.ones(len(train))
    weights = w
    for _ in range(4):
        model = Ridge(alpha=1.0, solver="lsqr", tol=1e-7).fit(A, y, sample_weight=weights)
        e = y - model.predict(A)
        weights = w * np.minimum(1.0, 0.45 / (abs(e) + 1.0e-10))
    mu = model.predict(B)
    return mu


def calibrated(train, new, az=15.0, ar=4.0, extra=False, dated=True):
    """Estimate residual spread and the quantile on held-out training folds."""
    from sklearn.model_selection import KFold

    def predict(t, v):
        return east(t, v, az, ar, extra=extra, dated=dated)

    mu = predict(train, new)
    e = np.empty(len(train))
    for t, v in KFold(n_splits=5, shuffle=True, random_state=17).split(train):
        e[v] = np.log(train.elapsed_minutes.to_numpy()[v]) - predict(train.iloc[t], train.iloc[v])

    def scale(x):
        m = np.log(x.planned_miles.to_numpy())
        return np.column_stack([m, m**2, np.abs(m - 1), x.provider == 6, x.origin_zone == x.destination_zone])

    scale_model = Ridge(alpha=10.0).fit(scale(train), np.minimum(abs(e), 0.7))
    std = np.clip(scale_model.predict(scale(new)), 0.12, 0.4)
    train_std = np.clip(scale_model.predict(scale(train)), 0.12, 0.4)
    ratio = np.quantile(e / train_std, 0.9)
    # Approximate lognormal correction from clipped mean absolute residuals.
    return np.exp(mu + 0.5 * (std * 1.36) ** 2), np.exp(mu + std * ratio)


def predict(train, new):
    out = new[["job_id"]].copy()
    for p, group in new.groupby("portfolio"):
        fit = train[train.portfolio == p]
        if p == "east":
            mean, reserve = calibrated(fit, group)
        else:
            mean, reserve = distribution(fit, group, p)
        out.loc[group.index, "mean"] = mean
        out.loc[group.index, "reserve"] = reserve
    out["stock_reserve"] = out.reserve
    values = out[["mean", "reserve", "stock_reserve"]].to_numpy()
    assert np.isfinite(values).all() and (values > 0).all()
    assert out.job_id.is_unique and len(out) == len(new)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for option in ["data", "new", "out"]:
        parser.add_argument("--" + option, required=True)
    args = parser.parse_args()
    train = load_train(args.data)
    new = pd.read_csv(args.new, parse_dates=["pickup"])
    predict(train, new).to_csv(args.out, index=False)
