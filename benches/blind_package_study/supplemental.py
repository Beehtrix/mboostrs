"""Recheck the reported findings on a disjoint, matched-period bank cohort."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import polars as pl

from prepare import BANK_SEED, COLUMN_NAMES
from replay_audits import THREAD_LIMITS

CHECKS = """
import json
import runpy
import sys
from pathlib import Path

ns = runpy.run_path(sys.argv[1])
data = Path(sys.argv[2])
checks = {}
for check, base in (("bank_checks", data / "bank_peer_holdout"),
                    ("service_checks", data / "assessment"),
                    ("trip_checks", data / "assessment")):
    checks.update(ns[check](base))
print(json.dumps(checks, default=ns.get("encode") or ns["json_scalar"]))
"""


def check(study, bank_data):
    evaluation = study / "evaluator"
    peer_dir = evaluation / "bank_peer_holdout"
    peer_dir.mkdir(exist_ok=True)
    bank = pl.read_parquet(bank_data).rename(COLUMN_NAMES)
    ids = bank.select("bank_id").unique().sort("bank_id")
    seen = ids.sample(n=1600, seed=BANK_SEED)
    peers = ids.join(seen, on="bank_id", how="anti").sort("bank_id").sample(n=1600, seed=172215)
    panel = (
        bank.join(peers, on="bank_id", how="semi")
        .filter(pl.col("report_date").is_between(pl.lit("20211231"), pl.lit("20241231")))
        .with_columns(pl.col("report_date").str.to_date("%Y%m%d"))
        .sort("report_date", "bank_id")
    )
    panel.write_csv(peer_dir / "institution_reports.csv")
    print(f"Supplemental bank checks use {panel.height} rows from disjoint institutions.")
    for submission in sorted((evaluation / "locked").glob("submission_*")):
        output = subprocess.run(
            [sys.executable, "-c", CHECKS, str(submission / "replay.py"), str(evaluation)],
            env={**os.environ, **THREAD_LIMITS}, cwd=evaluation, capture_output=True, text=True, check=True,
        )
        diagnostics = json.loads(output.stdout)
        (submission / "supplemental_checks.json").write_text(json.dumps(diagnostics, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("bank_data", type=Path)
    args = p.parse_args()
    check(args.study, args.bank_data)
