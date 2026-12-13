"""Reporting of residual trees, interaction screens and tensor surfaces (#124).

The report separates a screen's lead (what the additive fit leaves behind,
measured on training rows) from the adopted term (what held-out risk says),
states how much of the adopted prediction the tree carries, records whether a
tensor surface has its marginal effects in the formula, and reports how many
candidates each screen generated.
"""

import math
import warnings

import numpy as np
import pytest

import mboostrs as mb
from mboostrs._rust import contribution_shares, leftover_share, paired_mean_se


# ── contribution statistics (Rust core, thin binding) ──────────────────────


def test_covariance_shares_of_two_parts_sum_to_one():
    rng = np.random.default_rng(1)
    part = rng.normal(size=200)
    rest = 0.5 * part + rng.normal(size=200) + 3.0
    cov_part, _ = contribution_shares(part, rest)
    cov_rest, _ = contribution_shares(rest, part)
    assert math.isclose(cov_part + cov_rest, 1.0, abs_tol=1e-12)


def test_a_part_with_no_contribution_has_zero_shares():
    rest = np.array([1.0, 2.0, 4.0, 3.0])
    assert contribution_shares(np.zeros(4), rest) == (0.0, 0.0)


def test_an_intercept_does_not_change_the_absolute_share():
    rng = np.random.default_rng(2)
    part = rng.normal(size=100)
    rest = rng.normal(size=100)
    base = contribution_shares(part, rest)[1]
    shifted = contribution_shares(part + 5.0, rest - 2.0)[1]
    assert math.isclose(base, shifted, rel_tol=1e-12)


def test_paired_mean_and_standard_error():
    mean, se = paired_mean_se(np.array([2.0, 4.0, 3.0, 5.0]),
                              np.array([1.0, 1.0, 1.0, 3.0]))
    assert math.isclose(mean, 2.0)
    assert math.isclose(se, math.sqrt((2.0 / 3.0) / 4.0), rel_tol=1e-12)


def test_leftover_share_of_an_exact_and_an_empty_fit():
    y = np.array([1.0, 2.0, 3.0, 6.0])
    assert math.isclose(leftover_share(y, np.zeros(4)), 1.0)
    assert math.isclose(leftover_share(y, y), 0.0, abs_tol=1e-12)


def test_contribution_statistics_reject_mismatched_lengths():
    with pytest.raises(ValueError):
        contribution_shares(np.ones(3), np.ones(4))
    with pytest.raises(ValueError):
        paired_mean_se(np.ones(3), np.ones(2))


# ── residual tree: adoption, held-out value and share ──────────────────────


# ── residual tree on the distributional (LSS) route (#839) ─────────────────


# ── detection (screen lead) separate from adoption ─────────────────────────


# ── candidate counts ───────────────────────────────────────────────────────


def test_term_report_reports_its_candidate_specifications():
    rng = np.random.default_rng(3)
    n = 240
    x1, x2 = rng.uniform(-1, 1, n), rng.uniform(-1, 1, n)
    frame = {"x1": x1, "x2": x2, "y": x1 + 0.5 * x2 + rng.normal(0, .3, n)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = mb.term_report("y ~ bbs(x1) + bbs(x2)", frame, folds=3, mstop=30,
                                shapes=False)
    # The full specification and one removal per term: 1 + 2 candidates.
    assert report.candidates == 3
    assert report.to_dict()["candidates"] == 3
    assert "3 candidate specifications" in repr(report)


def test_insights_pair_leads_report_the_pairs_screened():
    rng = np.random.default_rng(4)
    n = 300
    X = rng.uniform(-1, 1, (n, 3))
    frame = {"x0": X[:, 0], "x1": X[:, 1], "x2": X[:, 2],
             "y": X[:, 0] + X[:, 1] * X[:, 2] + rng.normal(0, .3, n)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        findings = mb.insights(frame, "y")
    leads = [f for f in findings if f.basis == "detected"
             and f.finding.startswith("interaction between")]
    assert leads, "the screen should report at least one pair lead"
    # Three predictor columns give C(3, 2) = 3 candidate pairs.
    assert all(f.evidence["candidates"] == 3 for f in leads)


# ── tensor surfaces: marginal effects and purification ─────────────────────


