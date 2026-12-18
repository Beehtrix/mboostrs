"""Replay the two dispatch submissions and score their paired decisions."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, ndtr

from prepare import PORTFOLIOS

THREADS = dict(
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    POLARS_MAX_THREADS="1",
    RAYON_NUM_THREADS="1",
    LOKY_MAX_CPU_COUNT="1",
    VECLIB_MAXIMUM_THREADS="1",
)


def replay(source, arm, future, ids):
    """Expose only the submission, development files and unlabeled future jobs."""
    with tempfile.TemporaryDirectory(prefix="dispatch-") as tmp:
        work = Path(tmp) / arm
        work.mkdir()
        shutil.copytree(source / "data", work / "data")
        for name in ("replay.py", "run_analysis.py"):
            shutil.copyfile(source / name, work / name)
        shutil.copyfile(future, work / "future.csv")
        start = time.perf_counter()
        result = subprocess.run(
            [
                sys.executable,
                "run_analysis.py",
                "replay.py",
                "--data",
                "data",
                "--new",
                "future.csv",
                "--out",
                "predictions.csv",
            ],
            cwd=work,
            env={**os.environ, **THREADS},
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        seconds = time.perf_counter() - start
        if result.returncode:
            raise RuntimeError(result.stderr[-1800:])
        columns = ["mean", "reserve", "stock_reserve"]
        if arm == "treatment":
            columns.append("mb_reserve")
        y = pd.read_csv(work / "predictions.csv").set_index("job_id", verify_integrity=True)
        if not y.index.symmetric_difference(ids).empty:
            raise ValueError(f"{arm} submitted missing or unexpected job IDs")
        values = y.loc[ids, columns].astype(float)
        if not np.isfinite(values).all().all() or (values <= 0).any().any():
            raise ValueError(f"{arm} submitted invalid minutes")
        return values, seconds


def cost(y, reserve):
    return 9 * np.maximum(y - reserve, 0) + np.maximum(reserve - y, 0)


def expected_cost(frame, reserve):
    """Integrate the asymmetric loss over each hidden lognormal component."""
    load, curb = frame.fleet_utilization, frame.curb_occupancy
    if frame.portfolio.iloc[0] == "central":
        sigma = 0.13 + 0.60 * (2 * load - 1) ** 2 + 0.16 * curb
        components = [(1.0, frame.true_mean * np.exp(-0.5 * sigma**2), sigma)]
    else:
        hour = frame.pickup.dt.hour + frame.pickup.dt.minute / 60
        rush = np.exp(-(((hour - 17) / 2.4) ** 2)) + 0.72 * np.exp(-(((hour - 8) / 1.8) ** 2))
        median = (4 + 3.4 * frame.planned_miles**0.88) * np.exp(
            0.65 * frame.traffic_index + 0.17 * (frame.provider == 6)
        )
        chance = 0.025 + 0.45 * expit(24 * (load - 0.58)) * expit(24 * (curb - 0.44))
        components = [(1 - chance, median, 0.18 + 0.07 * rush), (chance, median * np.exp(0.89), 0.26)]
    expected = reserve - frame.true_mean
    for weight, median, sigma in components:
        z = np.log(median / reserve) / sigma
        mean = median * np.exp(0.5 * sigma**2)
        expected += 10 * weight * (mean * ndtr(z + sigma) - reserve * ndtr(z))
    return expected


def metrics(frame, reserve, staff=None):
    y = frame.elapsed_minutes
    covered = y <= reserve
    tails = frame.fleet_utilization.lt(0.2) | frame.fleet_utilization.gt(0.8)
    busy = frame.fleet_utilization.gt(0.58) & frame.curb_occupancy.gt(0.44)
    groups = {
        "utilization_extremes": tails,
        "middle_utilization": ~tails,
        "both_busy": busy,
        "other_conditions": ~busy,
        "high_curb_occupancy": frame.curb_occupancy.gt(0.44),
        "low_curb_occupancy": frame.curb_occupancy.le(0.44),
    }
    result = {
        "cost": cost(y, reserve).mean(),
        "coverage": covered.mean(),
        "coverage_by_group": {
            name: {"jobs": int(mask.sum()), "coverage": covered[mask].mean()} for name, mask in groups.items()
        },
    }
    if staff is not None:
        result["staffing_rmse"] = np.sqrt(((staff - y) ** 2).mean())
    if frame.true_reserve.notna().all():
        oracle = expected_cost(frame, frame.true_reserve)
        excess = expected_cost(frame, reserve) - oracle
        if excess.min() < -1e-8:
            raise ValueError("check the generating distribution and its optimal quantile")
        result.update(
            expected_cost=oracle.mean() + excess.mean(),
            optimal_expected_cost=oracle.mean(),
            excess_cost=excess.mean(),
            reservation_mae=(reserve - frame.true_reserve).abs().mean(),
        )
    return result


def paired_days(frame, first, second):
    """Resample the same days for both policies, preserving the per-job objective."""
    diffs = cost(frame.elapsed_minutes, first) - cost(frame.elapsed_minutes, second)
    days = diffs.groupby(frame.pickup.dt.date).agg(["sum", "size"])
    samples = np.random.default_rng(7351).integers(0, len(days), (5000, len(days)))
    estimates = days["sum"].to_numpy()[samples].sum(axis=1) / days["size"].to_numpy()[samples].sum(axis=1)
    return {
        "delta": diffs.mean(),
        "interval_95": np.quantile(estimates, [0.025, 0.975]).tolist(),
        "days": len(days),
        "first_lower_cost_days": int(days["sum"].lt(0).sum()),
    }


def score(study):
    private = study / "private"
    future = private / "future.csv"
    jobs = pd.read_csv(future, parse_dates=["pickup"]).set_index("job_id", verify_integrity=True)
    truth = pd.read_csv(private / "truth_5.csv").set_index("job_id", verify_integrity=True)
    if not jobs.index.symmetric_difference(truth.index).empty:
        raise ValueError("incomplete assessment labels")
    jobs = jobs.join(truth)
    history = pd.read_csv(study / "stock/data/dispatch.csv").merge(
        pd.read_csv(private / "truth_4.csv"),
        on="job_id",
        validate="one_to_one",
    )
    ratio = history.elapsed_minutes / history.navigation_minutes
    q = ratio.groupby(history.portfolio).quantile(0.9)
    decisions = {"navigation": jobs.navigation_minutes * jobs.portfolio.map(q)}
    staffing = {}
    traces = {}
    for arm in ("stock", "treatment"):
        source = study / arm
        logs = [json.loads(line) for line in (source / "calls.jsonl").read_text().splitlines()]
        traces[arm] = dict(
            calls=len(logs),
            errors=sum(row["status"] != "ok" for row in logs),
            analysis_seconds=sum(row["seconds"] for row in logs),
        )
        try:
            one, elapsed = replay(source, arm, future, jobs.index)
            two, repeated = replay(source, arm, future, jobs.index)
        except (RuntimeError, ValueError, OSError, KeyError, subprocess.TimeoutExpired) as exc:
            traces[arm]["error"] = str(exc)
            continue
        traces[arm].update(replay_seconds=[elapsed, repeated], exactly_reproduced=one.equals(two))
        decisions[arm] = one.reserve
        decisions[f"{arm}_challenger"] = one.stock_reserve
        staffing[arm] = one["mean"]
        if arm == "treatment":
            decisions["treatment_mboostrs"] = one.mb_reserve
    rows = {}
    for name in PORTFOLIOS:
        frame = jobs[jobs.portfolio.eq(name)]
        rows[name] = {}
        for method, reserve in decisions.items():
            staff = staffing[method].loc[frame.index] if method in staffing else None
            rows[name][method] = metrics(frame, reserve.loc[frame.index], staff)
    observed = jobs[jobs.portfolio.eq("east")]
    pairs = [("treatment", "stock"), ("treatment_mboostrs", "treatment_challenger")]
    return {
        "traces": traces,
        "overall_cost": {k: np.mean([rows[name][k]["cost"] for name in PORTFOLIOS]) for k in decisions},
        "portfolios": rows,
        "observed_paired_days": {
            f"{a}_minus_{b}": paired_days(observed, decisions[a].loc[observed.index], decisions[b].loc[observed.index])
            for a, b in pairs
            if a in decisions and b in decisions
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    print(json.dumps(score(parser.parse_args().study), indent=2, allow_nan=False))
