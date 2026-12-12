"""Fail on new mypy errors in `python/mboostrs`, allowing the recorded ones.

    python tools/check_mypy_baseline.py            # check
    python tools/check_mypy_baseline.py --update   # rewrite the baseline

The baseline (`tools/mypy_baseline.txt`) lists each error once per
occurrence as `path: [code] message`, without line numbers, so moving code
does not count as a new error. Fixing an error makes the check print a
reminder to shrink the baseline; adding one fails it. The aim is to work
the baseline down to empty.

Run it with the mypy version CI pins, because each release reports a
slightly different set.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "tools" / "mypy_baseline.txt"
ERROR = re.compile(r"^(?P<path>[^:]+):\d+(?::\d+)?: error: (?P<msg>.*?)\s+\[(?P<code>[a-z0-9-]+)\]$")


def current_errors() -> Counter[str]:
    out = subprocess.run(
        [
            sys.executable,
            "-m",
            "mypy",
            "--ignore-missing-imports",
            "--no-error-summary",
            "--no-pretty",
            "--show-column-numbers",
            "--show-error-codes",
            "python/mboostrs",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    errors: Counter[str] = Counter()
    unparsed = []
    for line in out.stdout.splitlines():
        m = ERROR.match(line.strip())
        if m:
            errors[f"{m['path']}: [{m['code']}] {m['msg']}"] += 1
        elif ": error:" in line:
            unparsed.append(line)
    if unparsed:
        # An error line the pattern does not read would otherwise be skipped
        # whenever other errors are present, and a new error could pass.
        sys.stderr.write("\n".join(unparsed) + "\n")
        raise SystemExit(f"{len(unparsed)} mypy error line(s) did not match the expected format")
    if out.returncode not in (0, 1) or (out.returncode == 1 and not errors):
        sys.stderr.write(out.stdout + out.stderr)
        raise SystemExit("mypy did not run cleanly")
    return errors


def read_baseline() -> Counter[str]:
    lines = BASELINE.read_text().splitlines() if BASELINE.exists() else []
    return Counter(line for line in lines if line and not line.startswith("#"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--update", action="store_true")
    args = parser.parse_args()
    errors = current_errors()
    if args.update:
        header = "# mypy errors allowed in python/mboostrs; see tools/check_mypy_baseline.py\n"
        BASELINE.write_text(header + "".join(f"{e}\n" for e in sorted(errors.elements())))
        print(f"baseline: {sum(errors.values())} errors")
        return 0
    baseline = read_baseline()
    new = errors - baseline
    fixed = baseline - errors
    print(f"mypy: {sum(errors.values())} errors, baseline {sum(baseline.values())}")
    for e in sorted(new.elements()):
        print(f"NEW {e}")
    if fixed:
        print(f"{sum(fixed.values())} baseline errors are fixed; run with --update to shrink it.")
    return 1 if new else 0


if __name__ == "__main__":
    sys.exit(main())
