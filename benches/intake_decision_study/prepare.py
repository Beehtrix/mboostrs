"""Prepare the trial exports from frozen NYC 311 intake and closure records."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd

DEVELOPMENT_DAYS = ("2026-08-18", "2026-08-23", "2026-09-01", "2026-09-05", "2026-09-12",
                    "2026-09-18", "2026-09-24")
ASSESSMENT_DAYS = ("2026-11-01", "2026-11-05", "2026-11-09")
AS_OF = pd.Timestamp("2026-12-17")
INTAKE_FIELDS = ["request_id", "created_date", "agency", "complaint_type", "descriptor",
                 "location_type", "incident_zip", "borough", "community_board", "open_data_channel_type"]
HISTORY_FIELDS = ["request_id", "closed_date", "status", "resolution_action_updated_date", "due_date"]


def assemble(raw: Path, days: tuple[str, ...]) -> pd.DataFrame:
    batches = []
    for day in days:
        table = pd.read_csv(raw / f"{day}.csv", dtype=str, keep_default_na=False)
        batches.append(table.rename(columns={"unique_key": "request_id"}))
    data = pd.concat(batches, ignore_index=True)
    if data["request_id"].eq("").any() or data["request_id"].duplicated().any():
        raise ValueError("extract contains missing or repeated request IDs")
    return data


def outcomes(data: pd.DataFrame) -> pd.DataFrame:
    created = pd.to_datetime(data["created_date"], format="mixed")
    closed = pd.to_datetime(data["closed_date"], format="mixed")
    deadline = created + pd.Timedelta(days=30)
    if deadline.ge(AS_OF).any():
        raise ValueError("insufficient follow-up for at least one case")
    valid = closed.isna() | (closed.ge(created) & closed.lt(AS_OF))
    return pd.DataFrame({
        "request_id": data.loc[valid, "request_id"],
        "day": created.loc[valid].dt.strftime("%Y-%m-%d"),
        "miss_30d": (closed.isna() | closed.gt(deadline)).loc[valid].astype(int),
    })


def prepare(study: Path) -> dict:
    private = study / "evaluator"
    raw = private / "raw"
    development = assemble(raw, DEVELOPMENT_DAYS)
    assessment = assemble(raw, ASSESSMENT_DAYS)
    if set(development["request_id"]) & set(assessment["request_id"]):
        raise ValueError("development and assessment reuse request IDs")
    dev_labels, test_labels = outcomes(development), outcomes(assessment)

    stock = study / "stock" / "data"
    treatment = study / "treatment" / "data"
    assess = private / "assessment"
    for output in (stock, treatment, assess):
        output.mkdir(parents=True, exist_ok=True)
    development[INTAKE_FIELDS].to_csv(stock / "intake_history.csv", index=False)
    development[HISTORY_FIELDS].sample(frac=1, random_state=1843).to_csv(
        stock / "status_extract.csv", index=False,
    )
    # Model developers can test the prediction interface before receiving unseen rows.
    development[INTAKE_FIELDS].tail(70).to_csv(stock / "intake_preview.csv", index=False)
    for path in stock.glob("*.csv"):
        shutil.copyfile(path, treatment / path.name)
    assessment[INTAKE_FIELDS].to_csv(assess / "intake.csv", index=False)
    test_labels.to_csv(assess / "outcomes.csv", index=False)
    dev_labels.to_csv(private / "development_labels.csv", index=False)
    return {
        "development": {"intake": len(development), "eligible": len(dev_labels),
                        "days": list(DEVELOPMENT_DAYS)},
        "assessment": {"intake": len(assessment), "eligible": len(test_labels),
                       "days": list(ASSESSMENT_DAYS)},
        "raw_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                       for path in sorted(raw.glob("*.csv"))},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    print(json.dumps(prepare(parser.parse_args().study), indent=2))
