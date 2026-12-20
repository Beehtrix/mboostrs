"""How often `screen_discontinuities` flags its top row on a slope change, a
real step and pure noise.

Each scenario draws `--reps` seeded data sets of each size and records the
share whose top row is `flagged`. A relationship that only changes slope
(a regression kink) should rarely flag; a real step on a sloped line should;
noise should flag at about the screen's stated size. Run:

    python benches/audit_discontinuity_kink.py --reps 40

The numbers quoted for #122 came from this script with `--reps 40`
(share of data sets whose top row is flagged):

    scenario           n     before #122  after #122
    kink               2000  0.675        0.025
    kink               6000  1.000        0.100
    kink_plus_column   2000  1.000        0.050
    kink_plus_column   6000  1.000        0.075
    step               2000  0.775        0.450
    step               6000  1.000        0.975
    noise              2000  0.025        0.025
    noise              6000  0.050        0.050
"""

from __future__ import annotations

import argparse

import numpy as np
import polars as pl

import mboostrs as mb


def scenario(name, n, seed):
    rng = np.random.default_rng(1000 + seed)
    r = rng.uniform(25, 80, n)
    noise = rng.normal(0, 4, n)
    if name == "kink":
        y = 20 + 0.8 * r - 0.5 * np.maximum(0, r - 50) + noise
        frame = {"r": r}
    elif name == "kink_plus_column":
        y = 20 + 0.8 * r - 0.5 * np.maximum(0, r - 50) + noise
        frame = {"r": r, "w": rng.uniform(0, 1, n)}
    elif name == "step":
        y = 20 + 0.8 * r + 2.0 * (r > 50) + noise
        frame = {"r": r}
    elif name == "noise":
        y = noise
        frame = {"r": r}
    else:
        raise ValueError(name)
    return pl.DataFrame(frame), y


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reps", type=int, default=40)
    parser.add_argument("--sizes", type=int, nargs="+", default=[2000, 6000])
    args = parser.parse_args()
    print("scenario           n     top row flagged")
    for name in ("kink", "kink_plus_column", "step", "noise"):
        for n in args.sizes:
            flagged = 0
            for seed in range(args.reps):
                frame, y = scenario(name, n, seed)
                flagged += mb.screen_discontinuities(frame, y, seed=seed)[0].flagged
            print(f"{name:18s} {n:5d}  {flagged / args.reps:.3f}")


if __name__ == "__main__":
    main()
