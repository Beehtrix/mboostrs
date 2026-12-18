"""Construct three dispatch problems from disjoint samples of NYC green trips."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from scipy.special import expit, ndtr, ndtri

PORTFOLIOS = ("central", "east", "west")


def mixture_quantile(location, chance, deviation):
    """Conditional 90th percentile of two lognormal components."""
    low = np.zeros_like(location)
    high = 12 * location
    for _ in range(50):
        mid = (low + high) / 2
        z = np.log(mid / location)
        cdf = (1 - chance) * ndtr(z / deviation) + chance * ndtr((z - 0.89) / 0.26)
        low = np.where(cdf < 0.9, mid, low)
        high = np.where(cdf >= 0.9, mid, high)
    return high


def batch(d, portfolio, rng, month):
    n = len(d)
    start = d.lpep_pickup_datetime
    hour = start.dt.hour.to_numpy() + start.dt.minute.to_numpy() / 60
    rush = np.exp(-(((hour - 17) / 2.4) ** 2)) + 0.72 * np.exp(-(((hour - 8) / 1.8) ** 2))
    weekday = (start.dt.dayofweek < 5).to_numpy()
    miles = np.round(d.trip_distance.to_numpy() * rng.lognormal(0, 0.15, n), 2)
    congestion = np.round(np.clip(0.24 + 0.32 * rush * weekday + rng.normal(0, 0.17, n), 0.01, 0.99), 3)
    load = np.round(rng.beta(2.2, 2.1, n), 3)
    exposure = np.round(rng.beta(1.6, 2.4, n), 3)
    provider = d.VendorID.to_numpy()
    passengers = d.passenger_count.to_numpy()
    capacity = np.maximum(rng.integers(3, 9, n), np.nan_to_num(passengers)).astype(int)
    nav = np.round((4 + 3.25 * miles) * (1 + 0.65 * congestion) * rng.lognormal(0, 0.10, n), 2)
    # Two releases of the same dispatch feed. Missing telemetry is informative
    # about the device, and the later month contains a different device mix.
    legacy = rng.uniform(size=n) < np.where(provider == 6, 0.8, 0.15 if month == 4 else 0.05)
    x = pd.DataFrame(
        {
            "job_id": [f"J{k:09d}" for k in d.index],
            "portfolio": portfolio,
            "pickup": start.to_numpy(),
            "origin_zone": d.PULocationID.to_numpy(),
            "destination_zone": d.DOLocationID.to_numpy(),
            "provider": provider,
            "planned_miles": miles,
            "planned_feet": np.round(miles * 5280, 1),
            "navigation_minutes": nav,
            "traffic_index": congestion,
            "fleet_utilization": load,
            "curb_occupancy": exposure,
            "feed": np.where(legacy, "legacy", "current"),
            "passengers": passengers,
            "seats": capacity,
            "gps_error_m": np.where(legacy, np.nan, rng.gamma(3, 3, n).round(1)),
            "queue_depth": rng.poisson(3 + load * 12),
            "device_charge": rng.integers(10, 101, n),
            "signal_dbm": np.where(legacy, np.nan, rng.normal(-80, 7, n).round(1)),
        }
    )
    if portfolio == "east":
        duration = d.minutes.to_numpy()
        mean = reserve = np.full(n, np.nan)
    elif portfolio == "central":
        # Constant conditional mean as utilization changes, with a U-shaped
        # conditional spread. The traffic response varies with distance.
        mean = (4 + 3.7 * miles**0.83) * np.exp(
            0.65 * congestion + 0.34 * rush * weekday + 0.38 * np.tanh(miles - 3) * congestion
        )
        sigma = 0.13 + 0.60 * (2 * load - 1) ** 2 + 0.16 * exposure
        median = mean * np.exp(-0.5 * sigma**2)
        duration = median * np.exp(sigma * rng.standard_normal(n))
        reserve = median * np.exp(sigma * ndtri(0.9))
    else:
        # A queueing delay becomes likely only when two bottlenecks coincide.
        median = (4 + 3.4 * miles**0.88) * np.exp(0.65 * congestion + 0.17 * (provider == 6))
        chance = 0.025 + 0.45 * expit(24 * (load - 0.58)) * expit(24 * (exposure - 0.44))
        delayed = rng.uniform(size=n) < chance
        sigma = 0.18 + 0.07 * rush
        duration = median * np.exp(0.89 * delayed + rng.standard_normal(n) * np.where(delayed, 0.26, sigma))
        mean = median * ((1 - chance) * np.exp(0.5 * sigma**2) + chance * np.exp(0.89 + 0.5 * 0.26**2))
        reserve = mixture_quantile(median, chance, sigma)
    y = pd.DataFrame({"job_id": x.job_id, "elapsed_minutes": duration, "true_mean": mean, "true_reserve": reserve})
    return x, y


def prepare(source, study, *, replicate=False):
    rng = np.random.default_rng(19620732 if replicate else 19620731)
    for month, letter in [(4, "a"), (5, "b")]:
        d = pl.read_parquet(source / f"trips_{letter}.parquet").to_pandas()
        d.index += 100000 * month
        d["minutes"] = (d.lpep_dropoff_datetime - d.lpep_pickup_datetime).dt.total_seconds() / 60
        d = d[
            d.lpep_pickup_datetime.dt.month.eq(month) & d.trip_distance.between(0.2, 25) & d.minutes.between(1, 120)
        ].sample(frac=1, random_state=413 + month)
        primary_size = 5000 if month == 4 else 8000
        if replicate:
            d = d.iloc[primary_size * len(PORTFOLIOS) :]
        n = 5000 if replicate else primary_size
        if len(d) < n * len(PORTFOLIOS):
            raise ValueError("too few eligible source trips for disjoint portfolios")
        parts = [batch(d.iloc[i * n : (i + 1) * n], name, rng, month) for i, name in enumerate(PORTFOLIOS)]
        jobs = pd.concat([x for x, _ in parts], ignore_index=True).sort_values("pickup")
        truth = pd.concat([y for _, y in parts], ignore_index=True)
        private = study / "private"
        private.mkdir(parents=True, exist_ok=True)
        truth.to_csv(private / f"truth_{month}.csv", index=False)
        if month == 5:
            jobs.to_csv(private / "future.csv", index=False)
            continue
        final = truth[["job_id", "elapsed_minutes"]].copy()
        corrected = final.sample(frac=0.08, random_state=17)
        final["revision"] = 1
        final.loc[corrected.index, "revision"] = 2
        provisional = corrected.assign(revision=1, elapsed_minutes=corrected.elapsed_minutes * 0.45)
        ledger = pd.concat([final, provisional]).sample(frac=1, random_state=41)
        for arm in ("stock", "treatment"):
            folder = study / arm / "data"
            folder.mkdir(parents=True, exist_ok=True)
            jobs.to_csv(folder / "dispatch.csv", index=False)
            jobs.tail(120).to_csv(folder / "preview.csv", index=False)
            ledger.to_csv(folder / "completions.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("study", type=Path)
    parser.add_argument("--replicate", action="store_true")
    args = parser.parse_args()
    prepare(args.source, args.study, replicate=args.replicate)
