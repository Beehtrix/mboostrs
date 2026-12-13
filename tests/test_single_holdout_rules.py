"""Single-holdout adoption rules (issue #541).

A supplied design with one fold carries no across-fold variation: the
paired fold standard error is undefined, so before this fix the
residual tree was adopted on a bare 2% margin on the aggregate curve.
On the frozen cancer battery that rule validated at 0.032 and tested
at 0.42: the tree was adopted on a 34.7% margin, carried the whole
adopted prediction, and scored worse on the disjoint calibration rows
(0.56) than on the test rows it was reported on. Its per-row paired z
on the very rows that adopted it was 0.86.

On a single holdout the tree step now reads the per-row evidence of
the holdout itself: adoption needs its margin AND a paired per-row z
of at least 2.0, the bar the fold route uses when folds exist. The
interaction-pair rule was audited the same way and left unchanged:
on the battery draws the adopted pairs' per-row evidence is positive
and a pair-free counterfactual does no better, so pairs were not the
failure. A one-SE step rule for the same design was also tried on the
frozen battery, in level and paired form; each variant traded one
draw's gain for another's loss, so the stopping rule is unchanged.

Two sibling routes decide on the same design and were flagged by the
tree fix: the shape probe, whose paired fold comparison is inert on
one fold, leaving its aggregate margin alone; and the pair-form
picker, whose adoption test degenerates the same way. Both were
measured on the frozen battery before any change: all 20 shape
replacements the probe made across the three draws carry a
full-formula per-row z under 2.0 (range -0.84 to 1.66), and the
picker's two adoptions (draws 0 and 2) carry per-row z of 0.50 and
0.65 against margins of 3.5% and 4.0%. Each route now reads the
per-row differences of the comparison that produced its margin and
requires the same 2.0 bar, scoped exactly as the tree rule is: a
single supplied holdout only, row-coupled families untouched.

The coordinate-surface step was audited last, after the constructive
test for the judging-layer census recorded it adopting on the same
design: in 4 of 40 additive-panel draws it adopted a surface over two
noise columns on the margin route, the fold z inert, and a fresh-data
audit refused all four (per-row z on 20,000 fresh rows between -10.7
and 1.3; three of the four lose significantly out of sample). The
step now reads the per-row differences of its adoption comparison
and requires the same 2.0 bar, with the same scoping. One of the
four draws clears even the per-row bar on its own holdout (margin
6.2%, z 2.35) while fresh rows reverse it: the recorded limit of an
audit that reads the supplied rows, not a reason to leave the bar
off the other three.

The distributional adoption checks (census C6, `_validate_lss`, and
C7, `compare_finished_routes`) are the same defect in another form:
their paired standard error is NaN at one fold, and both SE clauses
waived on a non-finite SE, so adoption rested on the 2% margin
alone. Their held-out score is a log score with no per-row audit
form in the probes, so there is no substitute proof to read: the
checks now require the paired proof itself, and a standard error
that cannot be computed fails the check it belongs to. On a
Gaussian bell clipped inside (0, 1) -- a panel where the mean family
is the truth -- the unfixed checks adopted BetaLSS in 5 of 40
single-holdout draws; a fresh-data audit refuses all five (per-row
z on 20,000 fresh rows between -12.0 and -1.9). The study is
recorded in docs/book/benchmarks/lss_single_holdout_se.md.
"""

import warnings

import numpy as np

import mboostrs as mb


def _tree_term(p):
    return ("btree(" + ", ".join(f"x{j}" for j in range(p))
            + ", maxdepth=5, selection=sse)")


def _single_holdout(rng, n, n_hold):
    folds = np.ones((n, 1))
    folds[rng.permutation(n)[:n_hold], 0] = 0.0
    return folds


def _pair_panel(kind, seed):
    rng = np.random.default_rng(seed)
    n = 300
    x = rng.uniform(-1, 1, (n, 4))
    interaction = (1.5 * x[:, 0] * x[:, 1] if kind == "tensor" else 0.0)
    y = np.sin(2 * x[:, 0]) + x[:, 1] + interaction \
        + rng.normal(0, .3, n)
    data = {f"x{j + 1}": x[:, j] for j in range(4)} | {"y": y}
    folds = np.ones((n, 1))
    folds[rng.permutation(n)[: n // 4], 0] = 0.0
    return data, folds


def _surface_panel(seed):
    """The constructive test's secondary panel: two noise columns
    named as a coordinate pair (x, y), additive truth on the other
    two columns, a single supplied holdout of 91 rows."""
    rng = np.random.default_rng(seed)
    n = 364
    X = rng.uniform(0, 1, size=(n, 4))
    resp = (1.5 * np.sin(np.pi * X[:, 2]) + X[:, 3]
            + rng.normal(scale=0.7, size=n))
    data = {"x": X[:, 0], "y": X[:, 1], "x2": X[:, 2], "x3": X[:, 3],
            "resp": resp}
    folds = np.ones((n, 1))
    folds[rng.permutation(n)[:91], 0] = 0.0
    return data, folds


# ── distributional adoption checks (census C6 and C7) ─────────────────────


def _beta_bell_panel(seed):
    """A Gaussian bell clipped inside (0, 1): the mean family is the
    truth, and BetaLSS is a flexible alternative density with no
    second-parameter signal behind it. n = 364 with a single supplied
    holdout of 91 rows, the constructive test's geometry."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-2, 2, 364)
    y = np.clip(0.5 + 0.1 * x + rng.normal(0, 0.1, 364), 0.02, 0.98)
    data = {"y": y, "x": x}
    hold = np.random.default_rng(seed + 777_000)
    folds = np.ones((364, 1))
    folds[hold.permutation(364)[:91], 0] = 0.0
    return data, folds


def _patched_paired_se(monkeypatch, values):
    """Replace the paired-SE helper with a queue of returned values, so
    a test can give one check a proof and the next check none."""
    import mboostrs.explore as explore

    queue = list(values)
    real = explore._paired_se

    def fake(first, second, partitions=1):
        return queue.pop(0) if queue else real(first, second, partitions)

    monkeypatch.setattr(explore, "_paired_se", fake)
    return queue


def test_lss_mean_check_refuses_when_its_se_cannot_be_computed(monkeypatch):
    """The mean check in `_validate_lss` is an adoption gate: when the
    log-score check has a proof but the squared-error difference's
    standard error cannot be computed, the check cannot pass. (At one
    fold the log-score gate refuses first, so this state is reached
    here by giving the first check a finite standard error and the
    second none.)"""
    from mboostrs._probe import FamilyEvidence, _validate_lss

    rng = np.random.default_rng(7)
    n = 400
    x = rng.uniform(-2, 2, n)
    mu = 1 / (1 + np.exp(-(0.3 + 0.6 * x)))
    phi = np.exp(2.2 + 0.8 * x)
    data = {"y": rng.beta(mu * phi, (1 - mu) * phi), "x": x}
    folds = mb.cv_weights(n, "kfold", 5, seed=0)
    evidence = FamilyEvidence(
        recommended=mb.Gaussian(), dispersion=float("nan"),
        spread_tracks_mean=float("nan"), n_scored=n, fits=0,
        sentence="every response lies in (0, 1)")
    _patched_paired_se(monkeypatch, [0.001, float("nan")])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = _validate_lss(
            "BetaLSS", data, "y", "y ~ bbs(x, df=4.0)", folds, 100, 0.1,
            None, evidence, mean_mstop=100)
    assert not hasattr(out.recommended, "param_names")
    assert out.lss_mean_check == "failed"
    assert "cannot be computed" in out.sentence


