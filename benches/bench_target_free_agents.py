"""Prepare, inspect and score the same analyst on two sets of synthetic cases."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl

CASES = ("mixed", "mediation", "threshold")
HYPOTHESES = ("group_reversal", "mediator", "threshold", "varying_spread", "group_interaction", "derived_field",
              "time_trend", "lucky_association")
TRUTH = {
    "mixed": {"group_reversal", "varying_spread", "group_interaction", "derived_field"},
    "mediation": {"mediator", "derived_field", "time_trend"},
    "threshold": {"threshold", "varying_spread", "derived_field"},
}
DICTIONARY = dict(a="first numeric measurement", b="second numeric measurement", c="a separate reading",
                  g="integer code from the intake system", t="acquisition sequence", p="recorded rate",
                  w="exposure used when collecting the rate", j="audit reading", k="quality-control reading",
                  z="ambient reading", v="instrument reading")


def table(case, seed=97):
    rng = np.random.default_rng(seed)
    n = 440
    g = rng.integers(0, 6, n)
    a, b, c, j, k, v, z, err = rng.normal(size=(8, n))
    t = np.linspace(0, 1, n)
    w = rng.uniform(.3, 2., n)
    if case == "mixed":
        a = a + 1.9*g
        y = 13. + 2.5*g - .7*a + (g > 2)*b*c + (.35+np.abs(b))*err
    elif case == "mediation":
        b = .8*a + .4*b
        y = 10. + .95*b + 2.*t + .6*err
    else:
        y = 10. + 2.1*np.maximum(a - .4, 0) + (.35 + .8*np.abs(c))*err
    # The partial association with j is present in selection rows alone.
    y[:320] += .65*j[:320]
    frame = pl.DataFrame(dict(a=a, b=b, c=c, g=g, t=t, p=y/w, w=w, j=j, k=k, z=z, v=v, y=y))
    return frame[:320], frame[320:]



def recipe_for(user_report, arm, allowed):
    out = []
    for learner in user_report.get("recipe", []):
        if not isinstance(learner, dict):
            continue
        kind, columns = learner.get("kind"), learner.get("columns", [])
        if not isinstance(columns, list) or not columns or any(
            not isinstance(col, str) or col not in allowed for col in columns
        ):
            continue
        if kind == "linear" and len(columns) == 1:
            out.append(f"bols({columns[0]})" if arm == "mboostrs" else columns[0])
        elif kind == "spline" and len(columns) == 1:
            out.append(f"bbs({columns[0]}, df=4)" if arm == "mboostrs" else f"bs({columns[0]}, df=4)")
        elif kind == "factor" and len(columns) == 1:
            out.append(f"bols({columns[0]}_factor)" if arm == "mboostrs" else f"C({columns[0]})")
        elif kind == "interaction" and len(columns) == 2 and len(set(columns)) == 2:
            a, b = columns
            out.append(f"bols({a}) %X% bols({b})" if arm == "mboostrs" else f"{a}:{b}")
        elif kind == "group_interaction" and len(columns) == 3 and len(set(columns)) == 3:
            a, b, g = columns
            out.append(f"bols({a}_{b}_product, by={g}_factor)" if arm == "mboostrs" else f"{a}:{b}:C({g})")
    return "y ~ " + (" + ".join(dict.fromkeys(out)) or "1")


def replay(path, arm, formula):
    train, test = (pl.read_ipc(Path(path) / f"{name}.arrow") for name in ("train", "assessment"))
    if arm == "mboostrs":
        import mboostrs as mb

        for name in train.columns:
            if re.search(rf"\b{name}_factor\b", formula):
                train = train.with_columns(pl.col(name).cast(pl.String).alias(f"{name}_factor"))
                test = test.with_columns(pl.col(name).cast(pl.String).alias(f"{name}_factor"))
        for first, second in re.findall(r"\b(f\d+)_(f\d+)_product\b", formula):
            name = f"{first}_{second}_product"
            train = train.with_columns((pl.col(first) * pl.col(second)).alias(name))
            test = test.with_columns((pl.col(first) * pl.col(second)).alias(name))
        model = mb.gamboost(formula, train, control=mb.boost_control(120))
        pred = model.predict(test, extrapolation="clip")
    else:
        import statsmodels.formula.api as smf

        hold = test.to_pandas()
        for column in re.findall(r"bs\((f\d+),", formula):
            hold[column] = hold[column].clip(train[column].min(), train[column].max())
        pred = smf.ols(formula, data=train.to_pandas(), eval_env=-1).fit().predict(hold)
    return float(np.sqrt(np.mean((test["y"].to_numpy() - np.asarray(pred)) ** 2)))



def prepare(output, seed):
    """Materialize independent draws behind anonymous case IDs and column names."""
    rng = np.random.default_rng(seed)
    manifest = {}
    for arm in ("statsmodels", "mboostrs"):
        for j, index in enumerate(rng.permutation(len(CASES))):
            case = CASES[index]
            train, test = table(case, seed=int(rng.integers(1, 2**31)))
            labels = {name: f"f{i}" for i, name in enumerate(rng.permutation(list(DICTIONARY)), 1)}
            case_id = f"{arm}-{j + 1}"
            record = output / case_id
            record.mkdir(parents=True, exist_ok=False)
            train = train.rename(labels).select(*sorted(labels.values()), "y")
            test = test.rename(labels).select(*sorted(labels.values()), "y")
            train.write_ipc(record / "train.arrow")
            test.write_ipc(record / "assessment.arrow")
            (record / "dictionary.json").write_text(json.dumps({
                labels[name]: description for name, description in DICTIONARY.items()}, indent=2))
            manifest[case_id] = {"arm": arm, "design": case, "truth": sorted(TRUTH[case]),
                                 "allowed": sorted(set(labels.values()) - {labels["p"], labels["w"]})}
    (output / "evaluation_key.json").write_text(json.dumps(manifest, indent=2) + "\n")


def score(output, submissions):
    answers = json.loads(submissions.read_text())
    manifest = json.loads((output / "evaluation_key.json").read_text())
    if set(manifest) != set(answers):
        raise ValueError("expected one submitted analysis for every case")
    records = []
    for case, truth in manifest.items():
        answer = answers[case]
        claims = set(answer["supported"])
        if not claims <= set(HYPOTHESES):
            raise ValueError(f"unknown hypotheses in {case}: {sorted(claims - set(HYPOTHESES))}")
        known = set(truth["truth"])
        formula = recipe_for(answer, truth["arm"], set(truth["allowed"]))
        call = subprocess.run([sys.executable, "-m", "benches.bench_target_free_agents",
                               "--replay", str(output / case), "--arm", truth["arm"], "--formula", formula],
                              check=True, capture_output=True, text=True)
        records.append(dict(case=case, design=truth["design"], arm=truth["arm"], truth=truth["truth"],
                            true_findings=sorted(claims & known), contradicted=sorted(claims - known),
                            checklist_score=len(claims & known) - len(claims - known),
                            formula=formula, notes=answer.get("notes"),
                            held_out_rmse=float(call.stdout.strip().splitlines()[-1]), replayed=True))
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepare", type=Path)
    p.add_argument("--seed", type=int, default=20261215)
    p.add_argument("--score", type=Path)
    p.add_argument("--submissions", type=Path)
    p.add_argument("--replay", type=Path)
    p.add_argument("--arm", choices=("statsmodels", "mboostrs"))
    p.add_argument("--formula")
    args = p.parse_args()
    if args.replay:
        print(replay(args.replay, args.arm, args.formula))
    elif args.prepare:
        prepare(args.prepare, args.seed)
    elif args.score and args.submissions:
        print(json.dumps(score(args.score, args.submissions), indent=2))
    else:
        p.error("provide --prepare, --score with --submissions, or --replay")


if __name__ == "__main__":
    main()
