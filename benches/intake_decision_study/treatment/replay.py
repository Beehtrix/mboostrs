"""Rebuild the 30-day labels and score a new intake extract."""

import argparse
from pathlib import Path

import mboostrs as mb
import numpy as np
import pandas as pd
import polars as pl

# The final date in the snapshot description is inclusive.
SNAPSHOT_END = pd.Timestamp("2026-12-17")
FOLLOW_UP = pd.Timedelta(days=30)
BOOST_ROUNDS = 800
FINAL_MODEL = "stack"
RATE_LEVELS = (
    (["agency"], 30),
    (["agency", "complaint_type"], 16),
    (["agency", "complaint_type", "descriptor"], 18),
)
BOOST_LEVELS = {
    "agency_group": ["agency"],
    "complaint_group": ["agency", "complaint_type"],
    "issue_group": ["agency", "complaint_type", "descriptor"],
    "borough_group": ["agency", "borough"],
    "channel_group": ["agency", "open_data_channel_type"],
    "location_group": ["agency", "location_type"],
}


def read_table(path):
    data = pd.read_csv(path, dtype=str, keep_default_na=False)
    ids = data["request_id"]
    if ids.str.strip().eq("").any() or ids.duplicated().any():
        raise ValueError(f"Missing or duplicate request_id in {path}")
    return data


def local_timestamp(values):
    return pd.to_datetime(values, format="ISO8601", errors="coerce")


def history_and_labels(directory):
    history = read_table(directory / "intake_history.csv")
    status = read_table(directory / "status_extract.csv")
    joined = history[["request_id", "created_date"]].merge(
        status[["request_id", "closed_date"]],
        on="request_id",
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    created = local_timestamp(joined["created_date"])
    closure = local_timestamp(joined["closed_date"])
    deadline = created + FOLLOW_UP
    no_date = joined["closed_date"].str.strip().eq("")
    valid_closure = closure.ge(created) & closure.lt(SNAPSHOT_END)
    eligible = (
        joined["_merge"].eq("both")
        & deadline.lt(SNAPSHOT_END)
        & (no_date | valid_closure)
    )
    missed = no_date | closure.gt(deadline)
    labels = joined.loc[eligible, ["request_id"]].assign(
        miss_30d=missed.loc[eligible].astype(int)
    )
    return history, labels


def empirical_fit_predict(train, new):
    priors = train[["agency", "complaint_type", "descriptor", "miss_30d"]].copy()
    scores = new[["agency", "complaint_type", "descriptor"]].copy()
    overall_rate = train["miss_30d"].mean()
    scores["risk"] = overall_rate
    priors["risk"] = overall_rate
    for keys, prior_count in RATE_LEVELS:
        rates = (
            priors.groupby(keys, sort=False)
            .agg(misses=("miss_30d", "sum"), n=("miss_30d", "size"), prior=("risk", "first"))
            .reset_index()
        )
        rates["updated"] = (
            (rates["misses"] + prior_count * rates["prior"]) / (rates["n"] + prior_count)
        )
        priors = update_rates(priors, rates, keys)
        scores = update_rates(scores, rates, keys)
    return scores["risk"].to_numpy()


def update_rates(frame, rates, keys):
    updated = frame.merge(rates[[*keys, "updated"]], on=keys, how="left", validate="many_to_one")
    updated["risk"] = updated.pop("updated").fillna(updated["risk"])
    return updated


def boost_features(intake):
    features = pl.from_pandas(intake, include_index=False)
    return features.select(
        [
            # Length prefixes distinguish field separators from literal intake text.
            pl.concat_str(
                [
                    pl.col(key).str.len_chars().cast(pl.String) + ":" + pl.col(key)
                    for key in keys
                ]
            ).alias(name)
            for name, keys in BOOST_LEVELS.items()
        ]
        + [
            (
                pl.col("created_date").str.slice(11, 2).cast(pl.UInt8, strict=False) // 4
            ).cast(pl.String).fill_null("unknown").alias("intake_shift")
        ]
        + ([pl.col("miss_30d")] if "miss_30d" in features.columns else [])
    )


def fit_stack(train):
    features = boost_features(train)
    terms = [
        f"brandom({name}, lambda=20)"
        for name in features.columns
        if name != "miss_30d" and features[name].n_unique() > 1
    ]
    if not terms or train["miss_30d"].nunique() < 2:
        return float(train["miss_30d"].mean())
    return mb.gamboost(
        "miss_30d ~ " + " + ".join(terms),
        features,
        family=mb.Binomial(),
        control=mb.boost_control(BOOST_ROUNDS, nu=0.1, risk="none"),
    )


def predict_stack(model, new):
    if isinstance(model, float):
        return np.full(len(new), model)
    return model.predict(
        newdata=boost_features(new),
        type="response",
        unseen_levels="zero_effect",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--intake", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    args = parser.parse_args()
    history, labels = history_and_labels(args.data)
    train = history.merge(labels, on="request_id", validate="one_to_one")
    if train.empty:
        raise ValueError("No eligible outcomes in the historical extracts.")
    new = read_table(args.intake)
    predictions = new[["request_id"]].copy()
    stack_risk = predict_stack(fit_stack(train), new) if len(new) else np.empty(0)
    if FINAL_MODEL == "stack":
        predictions["risk"] = stack_risk
    else:
        predictions["risk"] = empirical_fit_predict(train, new)
        predictions["stack_risk"] = stack_risk
    probabilities = predictions.drop(columns="request_id").to_numpy()
    if not (np.isfinite(probabilities) & (probabilities >= 0) & (probabilities <= 1)).all():
        raise ValueError("The model returned an invalid probability.")
    predictions.to_csv(args.predictions, index=False)
    labels.to_csv(args.labels, index=False)


if __name__ == "__main__":
    main()
