"""Run blind, paired analyst tasks in stock AgentCore Code Interpreter sessions.

The same analyst drives --call for both arms. Assessment rows and the
evaluation key stay outside those sessions. A Linux wheel built from the
checkout is provisioned only in the mboostrs arm. All payloads are synthetic.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from benches.bench_target_free_agents import CASES, DICTIONARY, TRUTH, table

INTERPRETER = "aws.codeinterpreter.v1"
ARM_NAMES = ("stock", "mboostrs")
PHASE_ONE = """Investigate this table before the response is named. Use predictors.csv
and dictionary.json to check row identity, group and time structure,
redundant fields, and associations that replicate. Record the evidence and
alternative explanations. Do not choose a response just to fit a model."""
PHASE_TWO = """The response is y in response.csv. Join it by row order. Examine
which hypotheses the development rows support. Report supported claims,
their evidence, and an editable Python recipe. Use the same tool budget as
the other arm. Assessment rows are reserved. The recipe must read train.csv
and newdata.csv and print one JSON list of response predictions."""

def _fingerprint(files):
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _case_identity(case):
    return _fingerprint(case / name for name in (
        "predictors.csv", "dictionary.json", "response.csv", "train.csv", "newdata.csv", "assessment.csv",
    ))


def prepare(directory: Path, seed: int) -> None:
    """Save matched tables and staged prompts for both arms."""
    rng = np.random.default_rng(seed)
    manifest = {}
    for j, design in enumerate(rng.permutation(CASES), 1):
        train, test = table(design, seed=int(rng.integers(1, 2**31)))
        mapping = {name: f"f{i}" for i, name in enumerate(rng.permutation(list(DICTIONARY)), 1)}
        predictors = sorted(mapping.values())
        train = train.rename(mapping).select(*predictors, "y")
        test = test.rename(mapping).select(*predictors, "y")
        case = f"case-{j}"
        location = directory / case
        location.mkdir(parents=True, exist_ok=False)
        train.select(predictors).write_csv(location / "predictors.csv")
        train.select("y").write_csv(location / "response.csv")
        train.write_csv(location / "train.csv")
        test.select(predictors).write_csv(location / "newdata.csv")
        test.select("y").write_csv(location / "assessment.csv")
        dictionary = {mapping[k]: v for k, v in DICTIONARY.items()}
        (location / "dictionary.json").write_text(json.dumps(dictionary, indent=2) + "\n")
        manifest[case] = {"design": design, "truth": sorted(TRUTH[design])}
    (directory / "evaluation_key.json").write_text(json.dumps(manifest, indent=2) + "\n")


class Interpreter:
    """A single managed session with explicit disposal and measured tool calls."""

    def __init__(self, client, name: str, *, timeout: int = 900):
        self.client = client
        self.id = client.start_code_interpreter_session(
            codeInterpreterIdentifier=INTERPRETER, name=name, sessionTimeoutSeconds=timeout)["sessionId"]

    @classmethod
    def attach(cls, client, session_id: str):
        instance = cls.__new__(cls)
        instance.client = client
        instance.id = session_id
        return instance

    def close(self):
        self.client.stop_code_interpreter_session(codeInterpreterIdentifier=INTERPRETER, sessionId=self.id)

    def invoke(self, name, arguments):
        t0 = time.perf_counter()
        response = self.client.invoke_code_interpreter(
            codeInterpreterIdentifier=INTERPRETER, sessionId=self.id, name=name, arguments=arguments)
        text, failed = [], False
        for event in response["stream"]:
            result = event.get("result")
            if result is None:
                raise RuntimeError(f"AgentCore event: {list(event)}")
            failed |= result.get("isError", False)
            text.extend(block["text"] for block in result.get("content", ()) if block.get("type") == "text")
        return "\n".join(text), failed, time.perf_counter() - t0

    def write(self, files):
        output, error, _ = self.invoke("writeFiles", {"content": [
            {"path": name, "text": data} for name, data in files]})
        if error:
            raise RuntimeError(output)

    def execute(self, source):
        return self.invoke("executeCode", {"language": "python", "code": source})


def provision(interpreter, arm, wheel):
    if arm == "mboostrs":
        if wheel is None or not wheel.name.startswith("mboostrs-") or "linux" not in wheel.name:
            raise ValueError("the treatment needs a compatible Linux mboostrs wheel")
        encoded = base64.b64encode(wheel.read_bytes()).decode("ascii")
        part_count = 0
        for start in range(0, len(encoded), 180_000):
            interpreter.write([(f"wheel_part_{part_count:04d}.txt", encoded[start:start + 180_000])])
            part_count += 1
        source = f"""
import base64, pathlib, subprocess, sys
parts = sorted(pathlib.Path('.').glob('wheel_part_*.txt'))
p = pathlib.Path({wheel.name!r})
p.write_bytes(base64.b64decode(''.join(item.read_text() for item in parts)))
subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps',
                '--target', 'treatment_lib', str(p)], check=True)
sys.path.insert(0, str(pathlib.Path('treatment_lib').resolve()))
import mboostrs
print(mboostrs.__version__)
"""
        output, failed, _ = interpreter.execute(source)
        if failed:
            raise RuntimeError(output)
    output, failed, _ = interpreter.execute("""
import importlib.metadata, importlib.util, json, platform, sys
print(json.dumps({"machine": platform.machine(), "python": sys.version.split()[0],
    "mboostrs": bool(importlib.util.find_spec("mboostrs")),
    "stock_libraries": {name: importlib.metadata.version(name) for name in
     ("pandas", "polars", "numpy", "scipy", "statsmodels", "scikit-learn", "xgboost")}}))
""")
    if failed:
        raise RuntimeError(output)
    inventory = json.loads(output.splitlines()[-1])
    if inventory["mboostrs"] != (arm == "mboostrs"):
        raise ValueError(f"unexpected mboostrs availability in {arm} session")
    return inventory


def _append_log(state, record):
    with state.with_suffix(".jsonl").open("a") as stream:
        stream.write(json.dumps(record) + "\n")


def _read(state):
    return json.loads(state.read_text())


def _write(state, data):
    state.write_text(json.dumps(data, indent=2) + "\n")


def start(client, args):
    if args.state.exists():
        raise ValueError("use a new state file for each case and arm")
    interpreter = Interpreter(client, f"benchmark-{args.case.name}-{args.arm}")
    try:
        inventory = provision(interpreter, args.arm, args.wheel)
        interpreter.write([(name, (args.case / name).read_text())
                           for name in ("predictors.csv", "dictionary.json")])
        _write(args.state, {"id": interpreter.id, "arm": args.arm, "case": str(args.case.resolve()),
                            "case_digest": _case_identity(args.case),
                            "wheel_digest": _fingerprint([args.wheel]) if args.arm == "mboostrs" else None,
                            "model": args.model, "budget": args.budget, "calls": 0,
                            "inventory": inventory, "started": time.time(), "phase": 1,
                            "tool_seconds": 0.0})
    except BaseException:
        interpreter.close()
        raise
    print(PHASE_ONE)


def perform(client, args):
    state = _read(args.state)
    interpreter = Interpreter.attach(client, state["id"])
    if args.action == "call":
        if state["calls"] >= state["budget"]:
            raise ValueError("reached the shared analysis tool budget")
        source = args.code.read_text()
        # Count an attempted analytical call even if the service returns an error.
        state["calls"] += 1
        _write(args.state, state)
        output, failed, elapsed = interpreter.execute(source)
        state["tool_seconds"] += elapsed
        _append_log(args.state, {"phase": state["phase"], "seconds": elapsed, "failed": failed,
                                 "code": source, "output": output})
        _write(args.state, state)
        print(output)
        return int(failed)
    if args.action == "reveal":
        if state["phase"] != 1:
            raise ValueError("response is already revealed")
        case = Path(state["case"])
        interpreter.write([("response.csv", (case / "response.csv").read_text())])
        state["phase"] = 2
        _write(args.state, state)
        print(PHASE_TWO)
        return 0
    interpreter.close()
    state["finished"] = time.time()
    _write(args.state, state)
    return 0


def _predict_fresh(client, case, arm, wheel, recipe):
    interpreter = Interpreter(client, f"benchmark-replay-{arm}")
    try:
        provision(interpreter, arm, wheel)
        interpreter.write([(name, (case / name).read_text()) for name in ("train.csv", "newdata.csv")])
        output, failed, _ = interpreter.execute(recipe)
        if failed:
            raise RuntimeError(output)
        result = np.asarray(json.loads(output.splitlines()[-1]), dtype=float)
        if result.ndim != 1 or not np.isfinite(result).all():
            raise ValueError("recipe must return finite response predictions")
        return result
    finally:
        interpreter.close()


def score(client, args):
    state = _read(args.state)
    if state.get("finished") is None or state["phase"] != 2:
        raise ValueError("complete and stop the analysis session before scoring")
    case = Path(state["case"])
    if _case_identity(case) != state["case_digest"]:
        raise ValueError("the evaluation files changed after analysis began")
    if state["arm"] == "mboostrs" and (args.wheel is None or
                                       _fingerprint([args.wheel]) != state["wheel_digest"]):
        raise ValueError("replay needs the same mboostrs wheel used during analysis")
    truth = json.loads((case.parent / "evaluation_key.json").read_text())[case.name]
    correct = set(truth["truth"])
    submitted = set(json.loads(args.claims.read_text())["supported"])
    y = np.loadtxt(case / "assessment.csv", skiprows=1)
    recipe = args.code.read_text()
    rows = [_predict_fresh(client, case, state["arm"], args.wheel, recipe) for _ in range(2)]
    if y.shape != rows[0].shape or y.shape != rows[1].shape:
        raise ValueError("recipe predictions do not align with assessment rows")
    replayed = bool(np.allclose(*rows, rtol=1e-9, atol=1e-10))
    result = {key: state[key] for key in ("arm", "model", "budget", "calls", "tool_seconds", "inventory",
                                          "case_digest", "wheel_digest")}
    result.update(case=case.name, design=truth["design"], checklist_score=len(correct & submitted),
                  contradicted=sorted(submitted - correct), replayed=replayed,
                  assessment_rmse=math.sqrt(float(np.mean((y - rows[0]) ** 2))),
                  elapsed_seconds=state["finished"] - state["started"])
    print(json.dumps(result, indent=2))
    return int(not replayed)


def _client(region, profile):
    try:
        import boto3
    except ImportError as exc:
        raise SystemExit("Install boto3 in the benchmark environment to invoke AgentCore") from exc
    session = boto3.Session(profile_name=profile, region_name=region)
    if session.get_credentials() is None:
        raise SystemExit("AgentCore needs an authenticated AWS session")
    return session.client("bedrock-agentcore")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "start", "call", "reveal", "stop", "score"))
    p.add_argument("--directory", type=Path)
    p.add_argument("--case", type=Path)
    p.add_argument("--state", type=Path)
    p.add_argument("--code", type=Path)
    p.add_argument("--claims", type=Path)
    p.add_argument("--wheel", type=Path)
    p.add_argument("--arm", choices=ARM_NAMES)
    p.add_argument("--model", default="Codex")
    p.add_argument("--budget", type=int, default=12)
    p.add_argument("--seed", type=int, default=20261216)
    p.add_argument("--region")
    p.add_argument("--profile")
    args = p.parse_args()
    needed = {
        "prepare": ("directory",), "start": ("case", "state", "arm"),
        "call": ("state", "code"), "reveal": ("state",), "stop": ("state",),
        "score": ("state", "claims", "code"),
    }
    if missing := [name for name in needed[args.action] if getattr(args, name) is None]:
        p.error(f"{args.action} requires {', '.join('--' + name for name in missing)}")
    if args.action == "prepare":
        prepare(args.directory, args.seed)
        return 0
    client = _client(args.region, args.profile)
    if args.action == "start":
        start(client, args)
        return 0
    return score(client, args) if args.action == "score" else perform(client, args)


if __name__ == "__main__":
    sys.exit(main())
