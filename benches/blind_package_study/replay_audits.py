"""Freeze submissions and run paired recipe checks in fresh processes."""
import argparse
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ARMS = ("stock", "treatment")
THREAD_LIMITS = dict(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", POLARS_MAX_THREADS="1",
                     RAYON_NUM_THREADS="1", LOKY_MAX_CPU_COUNT="1")
TABLES = {"institution_reports.csv", "service_requests.csv", "trip_records.csv"}


def finite_tree(value):
    if isinstance(value, (int, float)):
        return math.isfinite(value)
    if isinstance(value, list):
        return all(finite_tree(item) for item in value)
    if isinstance(value, dict):
        return all(finite_tree(item) for item in value.values())
    return True


def check_report(report):
    ids = {row["id"] for row in report}
    if len(ids) != len(report):
        raise ValueError("claim IDs are not unique")
    for table in TABLES:
        if sum(row["table"] == table for row in report) > 5:
            raise ValueError("too many claims for one table")
    for row in report:
        if row["table"] not in TABLES:
            raise ValueError("an unknown CSV appears in the report")
        for field in ("claim", "evidence", "implication"):
            if not row[field]:
                raise ValueError(f"claim {row['id']} is missing {field}")
    return ids


def replay(arm, source, tables):
    with tempfile.TemporaryDirectory(prefix="blind-audit-replay-") as directory:
        work = Path(directory) / arm
        work.mkdir()
        for script in source.glob("*.py"):
            shutil.copyfile(script, work / script.name)
        shutil.copytree(tables, work / "tables")
        result = subprocess.run(
            [sys.executable, "run_analysis.py", "replay.py", "tables"],
            cwd=work, env={**os.environ, **THREAD_LIMITS},
            capture_output=True, text=True, timeout=120, check=False,
        )
        if result.returncode:
            return None, result.stderr.strip()
        return json.loads(result.stdout.strip().splitlines()[-1]), None


def run(path):
    out = path / "evaluator" / "locked"
    out.mkdir(exist_ok=False)
    order = list(ARMS)
    random.SystemRandom().shuffle(order)
    mapping = {}
    for i, arm in enumerate(order, 1):
        directory = out / f"submission_{i}"
        directory.mkdir()
        mapping[directory.name] = arm
        source = path / arm
        report = json.loads((source / "report.json").read_text())
        ids = check_report(report)
        for script in source.glob("*.py"):
            shutil.copyfile(script, directory / script.name)
        shutil.copyfile(source / "report.json", directory / "report.json")
        shutil.copyfile(source / "calls.jsonl", directory / "calls.jsonl")

        data = {}
        for partition, tables, repeats in (("development", source / "tables", 1),
                                             ("assessment", path / "evaluator" / "assessment", 2)):
            attempts = [replay(arm, directory, tables) for _ in range(repeats)]
            first, error = attempts[0]
            data[partition] = dict(
                diagnostics=first, errors=[err for _, err in attempts if err],
                covered=sorted(ids & first.keys()) if isinstance(first, dict) else [],
                finite=bool(not error and finite_tree(first)),
                reproducible=bool(not error and all(series == first for series, _ in attempts)),
            )
        (directory / "replay_results.json").write_text(json.dumps(data, indent=2) + "\n")
    (out / "arm_labels.json").write_text(json.dumps(mapping, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    run(parser.parse_args().study)
