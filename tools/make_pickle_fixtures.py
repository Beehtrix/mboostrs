"""Write the 0.2.15 model fixtures that `tests/test_pickles_from_0_2_15.py` loads.

Run once, with mboostrs 0.2.15 installed, before the boosted-model classes
change (Phase 4 of the refactoring plan). The output must not be regenerated
with a later version: the point is that models saved by the released package
keep loading.
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np

import mboostrs as mb

OUT = Path(__file__).resolve().parents[1] / "tests" / "data" / "pickles_0_2_15"


def frame():
    rng = np.random.default_rng(20261212)
    n = 120
    x1 = rng.normal(size=n)
    x2 = rng.uniform(-1, 1, size=n)
    g = np.where(rng.uniform(size=n) < 0.5, "a", "b")
    y = 1.0 + 0.8 * x1 - 0.5 * x2 + np.sin(2 * x2) + (g == "b") * 0.4 + rng.normal(0, 0.3, n)
    counts = rng.poisson(np.exp(0.3 + 0.4 * x1))
    return {"y": y, "counts": counts.astype(float), "x1": x1, "x2": x2, "g": g}


def main() -> int:
    if mb.__version__ != "0.2.15":
        print(f"needs mboostrs 0.2.15, found {mb.__version__}", file=sys.stderr)
        return 1
    data = frame()
    models = {
        "glmboost_gaussian": mb.glmboost("y ~ x1 + x2 + g", data, control=mb.boost_control(mstop=60)),
        "glmboost_poisson": mb.glmboost("counts ~ x1 + x2", data, family=mb.Poisson(), control=mb.boost_control(mstop=40)),
        "gamboost_gaussian": mb.gamboost("y ~ bols(x1) + bbs(x2) + bols(g)", data, control=mb.boost_control(mstop=60)),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    expected = {}
    for name, model in models.items():
        (OUT / f"{name}.pkl").write_bytes(pickle.dumps(model, protocol=4))
        mb.save_model(model, OUT / f"{name}.mbm")
        expected[name] = {
            "class": type(model).__name__,
            "predict": np.asarray(model.predict(data)).ravel().tolist(),
            "fitted": np.asarray(model.fitted_).ravel().tolist(),
            "mstop": int(model.mstop),
        }
    (OUT / "data.json").write_text(json.dumps(
        {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in data.items()}))
    (OUT / "expected.json").write_text(json.dumps(expected))
    print("wrote", sorted(p.name for p in OUT.iterdir()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
