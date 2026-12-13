"""The step count of `mb.fit`'s final model is cross-validated on all rows.

The search can end without measuring it: its time limit can expire before the
first model fit, leaving autospec's default of 100 steps, or it can run on a
subsample. `fit` then tunes the step count of the chosen specification on all
rows, growing the path while the held-out risk still falls, and records the
decision in the trail.
"""

from __future__ import annotations

import numpy as np
import pytest



def _smooth_data(n: int = 400, seed: int = 0) -> dict[str, np.ndarray]:
    """Three smooth effects and little noise: the held-out risk keeps falling
    for several hundred steps at the step length 0.3."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(size=(n, 4))
    y = (2.0 * np.sin(2.0 * np.pi * x[:, 0]) + 12.0 * (x[:, 1] - 0.5) ** 2
         + 1.5 * np.cos(3.0 * x[:, 2]) + 0.1 * rng.normal(size=n))
    data = {f"x{i + 1}": x[:, i] for i in range(4)}
    data["y"] = y
    return data


def test_screen_runs_scikit_learn_on_one_openmp_thread():
    """The limit holds in a fresh interpreter, where the screen's own import of
    scikit-learn is what loads the OpenMP runtime."""
    import subprocess
    import sys

    pytest.importorskip("sklearn")
    pytest.importorskip("threadpoolctl")
    script = (
        "import threadpoolctl\n"
        "from mboostrs import _fast_screen\n"
        "seen = []\n"
        "def record(*args, **kwargs):\n"
        "    import sklearn.ensemble\n"
        "    seen.extend(i['num_threads'] for i in threadpoolctl.threadpool_info()\n"
        "                if i['user_api'] == 'openmp')\n"
        "_fast_screen._fast_radar = record\n"
        "_fast_screen.fast_radar({}, 'y', [])\n"
        "print(sorted(set(seen)))\n"
    )
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                         check=True)
    assert out.stdout.strip() == "[1]"
