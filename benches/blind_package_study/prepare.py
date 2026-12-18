"""Prepare matched local audit tables from public operations data."""
from pathlib import Path
import shutil
import sys

import polars as pl

COLUMN_NAMES = {
    "NAME": "bank_name", "STALP": "state", "CERT": "bank_id", "REPDTE": "report_date",
    "ASSET": "assets", "DEP": "deposits", "DEPI": "interest_bearing_deposits",
    "DEPNI": "noninterest_bearing_deposits", "EDEP": "deposit_interest_expense",
    "EINTEXP": "total_interest_expense", "LNLSNET": "net_loans",
    "BRO": "brokered_deposits", "OFFDOM": "domestic_offices",
}
BANK_SEED = 260419


def prepare(root, bank_data):
    raw = root / "evaluator"
    holdout = raw / "assessment"
    holdout.mkdir(exist_ok=True)
    bank = pl.read_parquet(bank_data).rename(COLUMN_NAMES)
    cohort = bank.select("bank_id").unique().sort("bank_id").sample(n=1600, seed=BANK_SEED)
    bank = (
        bank.join(cohort, on="bank_id", how="semi")
        .filter(pl.col("report_date") >= "20211231")
        .with_columns(pl.col("report_date").str.to_date("%Y%m%d"))
        .sort("report_date", "bank_id")
    )
    for period, target, seed, year_filter in (
        ("a", root / "stock" / "tables", 47219, pl.col("report_date").dt.year() < 2025),
        ("b", holdout, 71439, pl.col("report_date").dt.year() == 2025),
    ):
        trips = pl.read_parquet(raw / f"trips_{period}.parquet").rename({
            "lpep_pickup_datetime": "pickup_time", "lpep_dropoff_datetime": "dropoff_time",
        })
        trips.sample(n=9000, seed=seed).sort("pickup_time").write_csv(target / "trip_records.csv")
        requests = pl.read_csv(raw / f"requests_{period}.csv", infer_schema_length=10000)
        requests.sort("created_date", "agency", "complaint_type").write_csv(target / "service_requests.csv")
        bank.filter(year_filter).write_csv(target / "institution_reports.csv")
    for f in (root / "stock" / "tables").glob("*.csv"):
        shutil.copyfile(f, root / "treatment" / "tables" / f.name)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), Path(sys.argv[2]))
