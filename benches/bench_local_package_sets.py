"""Run paired, staged analysis with the local AgentCore package sets."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from benches.bench_agentcore_workflows import prepare

ARMS = ("stock", "with_packages")
STUDY_SEED = 2026121602
ANALYSIS_BUDGET = 3
FILES = {
    "audit": ("predictors.csv", "dictionary.json"),
    "analysis": ("train.csv", "dictionary.json"),
    "replay": ("train.csv", "newdata.csv", "dictionary.json"),
}


def _execute(case, script, phase):
    """Copy just this phase's data and run a fresh interpreter."""
    with tempfile.TemporaryDirectory(prefix="mboostrs-package-study-") as tmp:
        cwd = Path(tmp)
        for name in FILES[phase]:
            shutil.copyfile(case / name, cwd / name)
        start = time.perf_counter()
        result = subprocess.run(
            [sys.executable, str(script.resolve())], cwd=cwd, capture_output=True, text=True, check=False,
        )
        return result.stdout, result.stderr, result.returncode, time.perf_counter() - start


def analyze(fixtures, logs, arm, phase, script):
    logs.mkdir(parents=True, exist_ok=True)
    for case in sorted(fixtures.glob("case-*")):
        path = logs / f"{arm}-{case.name}.jsonl"
        records = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
        if len(records) >= ANALYSIS_BUDGET:
            raise ValueError(f"exceeded the {ANALYSIS_BUDGET}-call budget for {arm}/{case.name}")
        if (phase == "audit" and records) or (phase == "analysis" and not records):
            raise ValueError("run the target-free audit before revealing the outcome")
        output, error, code, elapsed = _execute(case, script, phase)
        row = {"phase": phase, "script": script.name, "seconds": elapsed, "exit_code": code, "output": output}
        if code:
            row["error"] = error
        with path.open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        print(f"{arm}/{case.name} {phase} ({elapsed:.2f}s)", flush=True)
        print(output if code == 0 else error, flush=True)
        if code:
            raise RuntimeError(f"analytical call failed for {case.name}")


def score(fixtures, logs, submissions_path):
    manifest = json.loads((fixtures / "evaluation_key.json").read_text())
    submissions = json.loads(submissions_path.read_text())
    for arm in ARMS:
        if set(submissions[arm]) != set(manifest):
            raise ValueError(f"submit one recipe for every case in {arm}")
    scores = []
    for case_name, key in manifest.items():
        case = fixtures / case_name
        y = np.loadtxt(case / "assessment.csv", skiprows=1)
        for arm in ARMS:
            submission = submissions[arm][case_name]
            recipe = submissions_path.parent / submission["recipe"]
            trace = [json.loads(line) for line in (logs / f"{arm}-{case_name}.jsonl").read_text().splitlines()]
            if [row["phase"] for row in trace] != ["audit", "analysis", "analysis"]:
                raise ValueError(f"expected one audit and two analyses for {arm}/{case_name}")
            results = []
            for _ in range(2):
                out, err, code, _ = _execute(case, recipe, "replay")
                if code:
                    raise RuntimeError(f"recipe failed for {arm}/{case_name}: {err}")
                result = json.loads(out.splitlines()[-1])
                mean = np.asarray(result["mean"], dtype=float)
                sd = np.asarray(result["sd"], dtype=float)
                if mean.shape != y.shape or sd.shape != y.shape or not (
                    np.all(np.isfinite(mean)) and np.all(np.isfinite(sd) & (sd > 0))
                ):
                    raise ValueError(f"{arm}/{case_name} needs a finite mean and positive scale for every row")
                results.append((mean, sd))
            mean, sd = results[0]
            z = (y - mean) / sd
            submitted, truth = set(submission["supported"]), set(key["truth"])
            scores.append({
                "case": case_name, "design": key["design"], "arm": arm, "recipe": submission["recipe"],
                "findings": sorted(submitted & truth), "contradicted": sorted(submitted - truth),
                "checklist_score": len(submitted & truth) - len(submitted - truth),
                "replayed": bool(np.allclose(*results, rtol=1e-10, atol=1e-12)),
                "assessment_rmse": float(np.sqrt(np.mean((y - mean) ** 2))),
                "assessment_nll": float(np.mean(np.log(sd) + z**2/2 + np.log(2*np.pi)/2)),
                "assessment_90_coverage": float(np.mean(np.abs(z) <= 1.64485362695)),
                "calls": len(trace), "tool_seconds": sum(row["seconds"] for row in trace),
                "tool_trace": [{k: row[k] for k in ("phase", "script", "seconds", "exit_code")} for row in trace],
                "notes": submission["notes"],
            })
    return scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("fixtures", type=Path)
    run = sub.add_parser("analyze")
    run.add_argument("fixtures", type=Path)
    run.add_argument("logs", type=Path)
    run.add_argument("arm", choices=ARMS)
    run.add_argument("phase", choices=("audit", "analysis"))
    run.add_argument("script", type=Path)
    result = sub.add_parser("score")
    result.add_argument("fixtures", type=Path)
    result.add_argument("logs", type=Path)
    result.add_argument("submissions", type=Path)
    a = p.parse_args()
    if a.command == "prepare":
        prepare(a.fixtures, STUDY_SEED)
    elif a.command == "analyze":
        analyze(a.fixtures, a.logs, a.arm, a.phase, a.script)
    else:
        print(json.dumps(score(a.fixtures, a.logs, a.submissions), indent=2))


if __name__ == "__main__":
    main()
