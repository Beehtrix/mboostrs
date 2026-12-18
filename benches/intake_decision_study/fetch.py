"""Fetch the public, address-free 311 cohorts used by the intake study."""
import argparse
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from prepare import ASSESSMENT_DAYS, DEVELOPMENT_DAYS, HISTORY_FIELDS, INTAKE_FIELDS

SOURCE = "https://data.cityofnewyork.us/resource/erm2-nwe9.csv"
AGENCIES = ("HPD", "DOT", "DPR", "DEP", "DSNY", "DOB")


def download(raw: Path, day: str) -> str:
    fields = ["unique_key", *INTAKE_FIELDS[1:], *HISTORY_FIELDS[1:]]
    agencies = ", ".join(repr(agency) for agency in AGENCIES)
    where = f"created_date between '{day}T00:00:00' and '{day}T23:59:59.999' and agency in ({agencies})"
    path = raw / f"{day}.csv"
    partial = path.with_suffix(".download")
    subprocess.run([
        "curl", "-fsSG", "--compressed", "--http1.1", "--max-time", "120", "--retry", "1",
        SOURCE, "--data-urlencode", "$select=" + ",".join(fields),
        "--data-urlencode", "$where=" + where, "--data-urlencode", "$order=created_date,unique_key",
        "--data-urlencode", "$limit=24000", "-o", str(partial),
    ], check=True)
    os.replace(partial, path)
    return f"{day} {path.stat().st_size:,} bytes"


def fetch(study: Path) -> None:
    raw = study / "evaluator" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        work = [pool.submit(download, raw, day) for day in (*DEVELOPMENT_DAYS, *ASSESSMENT_DAYS)]
        for future in work:
            print(future.result(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    fetch(parser.parse_args().study)
