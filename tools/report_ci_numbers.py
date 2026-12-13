"""Print the size and speed numbers each refactoring pull request reports.

    python tools/report_ci_numbers.py dist/

Prints the wheel size and the median of five cold `import mboostrs` times, and
appends them to the GitHub job summary when run in Actions. The test-suite
time is pytest's own closing line in the same job.
"""

from __future__ import annotations

import os
import statistics
import subprocess
import sys
from pathlib import Path


def import_seconds() -> float:
    runs = []
    for _ in range(5):
        out = subprocess.run(
            [sys.executable, "-X", "importtime", "-c", "import mboostrs"],
            capture_output=True,
            text=True,
            check=True,
            cwd="/",
        )
        last = [ln for ln in out.stderr.splitlines() if ln.rstrip().endswith("| mboostrs")][-1]
        runs.append(int(last.split("|")[1]) / 1e6)
    return statistics.median(runs)


def main() -> int:
    dist = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("dist")
    wheels = sorted(dist.glob("*.whl"))
    lines = [f"wheel {w.name}: {w.stat().st_size / 1e6:.2f} MB" for w in wheels]
    lines.append(f"import mboostrs: {import_seconds() * 1000:.0f} ms (median of 5)")
    print("\n".join(lines))
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as fh:
            fh.write("### Size and speed\n\n" + "\n".join(f"- {ln}" for ln in lines) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
