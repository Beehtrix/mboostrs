"""Issue #133: a weighted aipw estimate describes the target its weights define.

With weights 1/cluster_size the estimate is a cluster-average effect. The result
must not call it the ATE over every row, and counts that are weighted sums must
not be reported as row counts.
"""

import warnings

import numpy as np
import polars as pl

from mboostrs import causal
from mboostrs.folds import grouped_folds


def _clinics(seed=7, n_clinics=60):
    rng = np.random.default_rng(seed)
    size = np.clip(np.round(np.exp(rng.normal(np.log(12), 0.8, n_clinics))).astype(int), 3, 80)
    treated = rng.integers(0, 2, n_clinics)
    effect = -1 + 2.2 * (np.log(size) - np.log(12))
    clinic = np.repeat(np.arange(n_clinics), size)
    outcome = (np.repeat(50 - 3 * (np.log(size) - np.log(12)), size)
               + np.repeat(treated * effect, size) + rng.normal(0, 8, size.sum()))
    data = pl.DataFrame({"clinic": clinic, "treated": np.repeat(treated, size),
                         "log_size": np.log(np.repeat(size, size)), "outcome": outcome})
    return data, clinic, 1.0 / np.repeat(size, size)


def _spec(**kw):
    return causal.CausalSpec(treatment="treated", outcome="outcome", covariates=("log_size",),
                             time_zero="randomization", follow_up="measurement",
                             adjustment_rationale="randomized clinics", **kw)


def _fit(data, clinic, spec, weights):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return causal.aipw(data, spec, folds=grouped_folds(clinic, B=5, seed=42), tune=False,
                           mstop=50, weights=weights)


def test_weighted_estimate_names_the_weighted_target():
    data, clinic, w = _clinics()
    result = _fit(data, clinic, _spec(target_population="clinics, each counted once"), w)
    text = result.describe()
    assert "every row" not in text.split("Target:")[1].split("\n")[0]
    assert "observation weights you supplied" in text
    assert "clinics, each counted once" in text
    assert f"{data.height} rows (weighted: total weight 60" in text
    assert "weighted" in result.digest().splitlines()[0]


def test_unweighted_estimate_keeps_row_target():
    data, clinic, _ = _clinics()
    text = _fit(data, clinic, _spec(), None).describe()
    assert "Target: ATE over every row" in text
    assert f"n={data.height};" in text


def test_weighted_sparse_bin_warning_labels_weighted_counts():
    report = {
        "target": "all rows", "weighted": True, "target_share": 0.05,
        "min_rows_per_arm": 20,
        "bins": [{"bin": 0, "sparse_arms": ["control"], "propensity_min": 0.4,
                  "propensity_max": 0.5, "share_of_target": 0.25, "n_treated": 30.5,
                  "n_control": 4.25, "covariate_span": {"x": [0.0, 1.0]}}],
    }
    text = causal._sparse_arm_message(report, ("x",), "separate", False, "auto")
    assert "units of weight in an arm" in text
    assert "weighted counts" in text
    assert "rows of an arm" not in text
