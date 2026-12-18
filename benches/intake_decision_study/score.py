"""Replay and compare frozen intake-risk submissions."""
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
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

THREAD_LIMITS = dict(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", POLARS_MAX_THREADS="1",
                     RAYON_NUM_THREADS="1", LOKY_MAX_CPU_COUNT="1")
ARMS = ("stock", "treatment")


def replay(arm: str, submission: Path, intake: Path):
    with tempfile.TemporaryDirectory(prefix="intake-review-replay-") as tmp:
        work = Path(tmp) / arm
        work.mkdir()
        for script in submission.glob("*.py"):
            shutil.copyfile(script, work / script.name)
        shutil.copytree(submission / "data", work / "data")
        shutil.copyfile(intake, work / "intake.csv")
        start = time.perf_counter()
        try:
            result = subprocess.run(
                [sys.executable, "run_analysis.py", "replay.py", "--data", "data", "--intake", "intake.csv",
                 "--predictions", "predictions.csv", "--labels", "labels.csv"], cwd=work,
                env={**os.environ, **THREAD_LIMITS}, check=False, capture_output=True, text=True, timeout=240,
            )
        except subprocess.TimeoutExpired:
            return {"seconds": time.perf_counter() - start, "error": ["replay exceeded 240 seconds"]}
        seconds = time.perf_counter() - start
        if result.returncode:
            return {"seconds": seconds, "error": result.stderr.strip().splitlines()[-1:]}
        try:
            return {
                "seconds": seconds,
                "predictions": pd.read_csv(work / "predictions.csv", dtype={"request_id": str}),
                "labels": pd.read_csv(work / "labels.csv", dtype={"request_id": str}),
            }
        except (OSError, ValueError) as exc:
            return {"seconds": seconds, "error": [str(exc)]}


def align_predictions(intake: pd.DataFrame, prediction: pd.DataFrame) -> pd.DataFrame:
    if set(intake["request_id"]) != set(prediction["request_id"]):
        raise ValueError("prediction is missing intake IDs or has extra IDs")
    aligned = intake.merge(prediction, on="request_id", validate="one_to_one")
    for column in ("risk", "stack_risk"):
        if column in aligned and not aligned[column].between(0, 1).all():
            raise ValueError(f"{column} contains a missing or invalid probability")
    if "risk" not in aligned:
        raise ValueError("prediction requires a risk column")
    return aligned


def grade(aligned: pd.DataFrame, labels: pd.DataFrame, column: str, *, round_down: bool = False) -> dict:
    table = aligned.merge(labels[["request_id", "miss_30d"]], how="left", on="request_id", validate="one_to_one")
    known = table.dropna(subset=["miss_30d"])
    y, p = known["miss_30d"], known[column]
    by_day = {}
    for day, batch in table.groupby("day"):
        capacity = .10 * len(batch)
        queue_size = int(capacity if round_down else np.ceil(capacity))
        queue = batch.sort_values([column, "request_id"], ascending=[False, True]).head(queue_size)
        by_day[day] = {
            "intake": len(batch), "eligible": int(batch["miss_30d"].count()), "reviewed": queue_size,
            "reviewed_with_invalid_outcome": int(queue["miss_30d"].isna().sum()),
            "misses": int(batch["miss_30d"].sum()), "misses_caught": int(queue["miss_30d"].sum()),
            "review_precision": float(queue["miss_30d"].sum() / queue_size),
        }
    reviewed = sum(d["reviewed"] for d in by_day.values())
    caught = sum(d["misses_caught"] for d in by_day.values())
    return {
        "reviewed": reviewed, "misses_caught": caught, "review_precision": caught / reviewed,
        "review_recall": caught / y.sum(), "average_precision": average_precision_score(y, p),
        "brier": brier_score_loss(y, p), "roc_auc": roc_auc_score(y, p),
        "mean_risk": p.mean(), "observed_miss_rate": y.mean(), "by_day": by_day,
    }


def label_agreement(expected: pd.DataFrame, received: pd.DataFrame) -> dict:
    joined = expected.merge(received, on="request_id", suffixes=("_expected", "_received"),
                            how="outer", indicator=True, validate="one_to_one")
    match = joined["_merge"].eq("both")
    return {
        "missing_ids": int(joined["_merge"].eq("left_only").sum()),
        "extra_ids": int(joined["_merge"].eq("right_only").sum()),
        "mismatched_labels": int(
            joined.loc[match, "miss_30d_expected"].ne(joined.loc[match, "miss_30d_received"]).sum(),
        ),
    }


def reference(development: pd.DataFrame, history: pd.DataFrame, intake: pd.DataFrame) -> pd.DataFrame:
    train = development.merge(history[["request_id", "miss_30d"]], on="request_id", validate="one_to_one")
    rate = train["miss_30d"].mean()
    agency = train.groupby("agency")["miss_30d"].agg(["sum", "count"])
    pair = train.groupby(["agency", "complaint_type"])["miss_30d"].agg(["sum", "count"])
    agency_rate = (agency["sum"] + 40 * rate) / (agency["count"] + 40)
    pair["rate"] = (pair["sum"] + 30 * pair.index.get_level_values("agency").map(agency_rate)) / (
        pair["count"] + 30
    )
    out = intake.copy()
    out["constant"] = rate
    pair_key = pd.MultiIndex.from_frame(out[["agency", "complaint_type"]])
    out["empirical"] = pair["rate"].reindex(pair_key).to_numpy()
    out["empirical"] = out["empirical"].fillna(out["agency"].map(agency_rate)).fillna(rate)
    return out


def score_arm(arm: str, submission: Path, path: Path, intake: pd.DataFrame, history, labels) -> dict:
    attempts = [replay(arm, submission, path) for _ in range(2)]
    trace = [json.loads(line) for line in (submission / "calls.jsonl").read_text().splitlines()]
    out = {"calls": trace, "replays": [{"seconds": a["seconds"], "error": a.get("error")} for a in attempts]}
    if any("error" in run for run in attempts):
        return out
    try:
        predictions = [align_predictions(intake, run["predictions"]) for run in attempts]
        historical_labels = label_agreement(history, attempts[0]["labels"])
    except (KeyError, ValueError) as exc:
        return {**out, "validation_error": str(exc)}
    scores = ("risk", "stack_risk") if all("stack_risk" in pred for pred in predictions) else ("risk",)
    return {
        **out, "reproduced": all((predictions[0][col] == predictions[1][col]).all() for col in scores),
        "historical_labels": historical_labels,
        "metrics": {col: grade(predictions[0], labels, col) for col in scores},
        "round_down_metrics": {col: grade(predictions[0], labels, col, round_down=True) for col in scores},
    }


def score(study: Path) -> dict:
    private = study / "evaluator"
    assessment = private / "assessment"
    path = assessment / "intake.csv"
    intake = pd.read_csv(path, dtype=str, keep_default_na=False)
    intake["day"] = intake["created_date"].str[:10]
    labels = pd.read_csv(assessment / "outcomes.csv", dtype={"request_id": str})
    history = pd.read_csv(private / "development_labels.csv", dtype={"request_id": str})
    development = pd.read_csv(study / "stock" / "data" / "intake_history.csv", dtype=str, keep_default_na=False)
    baselines = reference(development, history, intake)
    return {
        "benchmarks": {name: grade(baselines, labels, name) for name in ("constant", "empirical")},
        "round_down_benchmarks": {
            name: grade(baselines, labels, name, round_down=True) for name in ("constant", "empirical")
        },
        "arms": {arm: score_arm(arm, study / arm, path, intake, history, labels) for arm in ARMS},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    print(json.dumps(score(parser.parse_args().study), indent=2, allow_nan=False))
