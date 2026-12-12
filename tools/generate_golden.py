"""Write or check the end-to-end output snapshots in `tests/golden/`.

    python tools/generate_golden.py            # rewrite every snapshot
    python tools/generate_golden.py --check    # compare, exit 1 on a change
    python tools/generate_golden.py --only autofit/bodyfat

The cases are defined in `tests/golden_cases.py`; `tests/test_golden_snapshots.py`
runs the same comparison under pytest. Rewrite the snapshots only in a pull
request that changes outputs on purpose, and say so in its description.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

import golden_cases  # noqa: E402

GOLDEN = ROOT / "tests" / "golden"


def snapshot_path(key: str) -> Path:
    return GOLDEN / f"{key.split('/', 1)[0]}.json"


def load(group_file: Path) -> dict:
    return json.loads(group_file.read_text()) if group_file.exists() else {}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--only", action="append", default=[])
    args = parser.parse_args()

    cases = golden_cases.all_cases()
    keys = [k for k in cases if not args.only or any(k.startswith(o) for o in args.only)]
    by_file: dict[Path, dict] = {}
    for key in keys:
        path = snapshot_path(key)
        by_file.setdefault(path, load(path))
    changed = []
    for key in keys:
        result = golden_cases.run_case(cases[key])
        path = snapshot_path(key)
        if args.check:
            diff = golden_cases.compare(by_file[path].get(key), result)
            if diff:
                changed.append(f"{key}: {diff}")
        else:
            by_file[path][key] = result
        print(f"{key}: {result['status']}", flush=True)
    if args.check:
        for line in changed:
            print("CHANGED", line)
        return 1 if changed else 0
    GOLDEN.mkdir(parents=True, exist_ok=True)
    for path, payload in by_file.items():
        path.write_text(json.dumps(dict(sorted(payload.items())), indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
