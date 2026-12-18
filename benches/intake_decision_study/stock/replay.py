"""Refit the intake model, score new requests, and export historical labels."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

# The extract gives only a date. Its local calendar day ends at this exclusive bound.
SNAPSHOT_END = pd.Timestamp("2026-12-17")
CATEGORY = ["agency", "complaint_type", "descriptor", "location_type",
            "incident_zip", "borough", "community_board", "open_data_channel_type"]


def read_requests(path):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if frame["request_id"].str.strip().eq("").any() or frame["request_id"].duplicated().any():
        raise ValueError(f"Blank or repeated request_id values in {path}")
    return frame


def local_timestamp(raw):
    return pd.to_datetime(raw.str.strip(), format="ISO8601", errors="coerce")


def historical_rows(directory):
    intake = read_requests(directory / "intake_history.csv")
    status = read_requests(directory / "status_extract.csv")
    joined = intake.merge(status[["request_id", "closed_date"]], on="request_id",
                          how="left", validate="one_to_one", indicator=True)
    created = local_timestamp(joined["created_date"])
    closed = local_timestamp(joined["closed_date"].fillna(""))
    closure_blank = joined["closed_date"].fillna("").str.strip().eq("")
    deadline = created + pd.Timedelta(days=30)
    valid_closure = closed.ge(created) & closed.lt(SNAPSHOT_END)
    eligible = (
        joined["_merge"].eq("both")
        & created.notna()
        & deadline.lt(SNAPSHOT_END)
        & (closure_blank | valid_closure)
    )
    joined["intake_day"] = created.dt.normalize()
    joined["miss_30d"] = (closure_blank | closed.gt(deadline)).astype("Int64").where(eligible)
    return joined


def intake_features(frame):
    features = frame[CATEGORY].apply(lambda values: values.str.strip()).replace("", "(missing)")
    created = local_timestamp(frame["created_date"])
    hour = created.dt.hour.astype("Int64")
    features["hour_block"] = hour.floordiv(4).astype("string").fillna("(missing)").astype(str)
    features["agency_complaint"] = features["agency"] + " | " + features["complaint_type"]
    features["complaint_descriptor"] = features["complaint_type"] + " | " + features["descriptor"]
    features["agency_borough"] = features["agency"] + " | " + features["borough"]
    return features


def logistic_model():
    return make_pipeline(
        OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=8),
        LogisticRegression(C=0.5, solver="lbfgs", max_iter=600),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--intake", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--labels", required=True, type=Path)
    args = parser.parse_args()

    history = historical_rows(args.data).dropna(subset=["miss_30d"])
    new_intake = read_requests(args.intake)
    target = history["miss_30d"].astype(int)
    model = logistic_model().fit(intake_features(history), target)
    risk = model.predict_proba(intake_features(new_intake))[:, 1] if len(new_intake) else np.empty(0)
    if not np.isfinite(risk).all() or np.any((risk < 0) | (risk > 1)):
        raise ValueError("Model returned invalid probabilities")
    pd.DataFrame({"request_id": new_intake["request_id"], "risk": risk}).to_csv(
        args.predictions, index=False
    )
    history[["request_id", "miss_30d"]].to_csv(args.labels, index=False)


if __name__ == "__main__":
    main()
