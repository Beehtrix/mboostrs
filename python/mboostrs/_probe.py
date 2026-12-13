"""Held-out probes that compare candidate specifications.

`probe_family` scores the candidate response families on shared folds,
`_validate_gamma` and `_validate_against_gaussian` check its pick against
Gaussian, and `score_coordinate_candidates` compares the forms a pair of
coordinates can take. `discover`, `reference_gap` and `insights` use them.
"""

from __future__ import annotations

import contextvars
import re
import warnings
from dataclasses import dataclass, field

import numpy as np

from mboostrs._names import partition_tilde, quote_name


def _finite(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    return values[np.isfinite(values)]


@dataclass(frozen=True)
class FamilyEvidence:
    """What the held-out residuals say about the response's distribution."""

    recommended: object
    #: Pearson dispersion, mean((y - mu)^2 / V(mu)), on out-of-fold rows. One
    #: is what the assumed family predicts; above one is overdispersion.
    dispersion: float
    #: Spearman-style association between |residual| and the fitted mean. A
    #: Gamma's spread grows with the mean; a Gaussian's does not.
    spread_tracks_mean: float
    n_scored: int
    fits: int
    sentence: str
    #: True when the measurement fell too close to the decision line to
    #: distinguish the candidates, so the probe kept the dtype-inferred
    #: family and reported both sides rather than choosing. `recommended`
    #: is then the inferred family, not a measured verdict.
    declined: bool = False
    #: Held-out squared error of GammaReg and Gaussian, each at its own
    #: cross-validated step count, and the paired standard error of their
    #: difference. Set when the spread pointed at GammaReg and the budget
    #: allowed the check.
    gamma_mse: float = float("nan")
    gaussian_mse: float = float("nan")
    mse_difference_se: float = float("nan")
    #: Held-out squared error of the non-Gaussian candidate the check
    #: compared (GammaReg, Poisson or NBinomial).
    candidate_mse: float = float("nan")
    #: Held-out log score in nats per row of the distributional family the
    #: support pointed at (BetaLSS inside (0, 1), GammaLSS for a growing
    #: spread) and of the mean family it was measured against, plus the
    #: paired standard error of their difference. Set when the budget
    #: allowed the check (#228).
    lss_score: float = float("nan")
    mean_log_score: float = float("nan")
    score_difference_se: float = float("nan")
    #: The per-parameter step count the distributional family's own
    #: cross-validation chose, in family-parameter order, when the LSS
    #: candidate was adopted.
    lss_mstop: tuple = ()
    #: The multi-parameter formula a non-support probe adopted, a mapping
    #: from family parameter to formula (``{"mu": ..., "sigma": ...}``) when
    #: the response's spread moved with a covariate and GaussianLSS carried
    #: it (#322). `None` when the LSS candidate, if any, fitted the mean's
    #: single formula for every parameter.
    lss_formula: object = None
    #: The step count the mean family was tuned to by cross-validation (0
    #: when no tuning was run), so a later check scores the same mean model.
    mean_mstop: int = 0
    #: Gradient stabilization the distributional candidate was fitted with
    #: ("none", "MAD" or "L2"), and whether its cross-validated score was
    #: still improving at the largest step count tried (`lss_at_boundary`),
    #: with that largest step count (`lss_largest`).
    lss_stabilization: str = ""
    lss_at_boundary: bool = False
    lss_largest: int = 0
    #: The distributional candidate's mean check: held-out squared error of
    #: its mean (mu on the response scale) and of the mean family at its own
    #: tuned step count, and the paired standard error of their difference.
    #: `lss_mean_check` is "passed", "failed" or "" (not run).
    lss_mse: float = float("nan")
    mean_family_mse: float = float("nan")
    lss_mse_se: float = float("nan")
    lss_mean_check: str = ""
    #: The mean family the distributional candidate was adopted over (the
    #: family the single-predictor probes continue with), set when the
    #: candidate passed the preliminary checks. `None` otherwise.
    mean_family: object = None


#: Dispersion this far above one is more than sampling noise at the sizes
#: these probes run on, and says the count family is too tight.
_OVERDISPERSION = 1.5


#: Dispersion this far below one says the counts vary less than a Poisson
#: mean allows -- bounded scores, percentages, ratings -- and a
#: constant-variance Gaussian describes them better.
_UNDERDISPERSION = 1.0 / _OVERDISPERSION


#: Correlation between |residual| and the mean above this says the spread
#: grows with the level, which is Gamma's shape, not Gaussian's.
_SPREAD_TRACKS = 0.25


#: How many standard errors a measurement must clear the decision line by
#: before it chooses. A Pearson dispersion has variance about 2/n under the
#: Poisson it is testing, and a correlation about 1/n under independence;
#: a measurement inside the band is sampling noise around the line, and the
#: probe declines to choose and says so, rather than reporting a verdict
#: the same data could have produced on the other side.
_FAMILY_DECISION_SES = 2.0


#: The step rule every probe fits with. A caller may set it to
#: "line_search" when a fixed-step fit of the specification diverges.
_STEP = contextvars.ContextVar("probe_step", default="fixed")


#: The per-row log-exposure offset every probe fit carries, for a call that
#: declared `exposure=`. A caller sets it on the complete rows; None means
#: the response is not a rate.
_EXPOSURE = contextvars.ContextVar("probe_exposure", default=None)


def _offset_kwargs():
    """`{"offset": ...}` for a probe fit under a declared exposure, else `{}`."""
    offset = _EXPOSURE.get()
    return {} if offset is None else {"offset": offset}


def _control(mstop, nu):
    """The probes' control record, at the step rule of the current call."""
    from mboostrs import boost_control

    return boost_control(int(mstop), nu, step=_STEP.get())


def _out_of_fold_mean_or_search(data, response, formula, family, folds, mstop, nu,
                                env=None, cache=None, judge=None):
    """`_out_of_fold_mean`, repeated with the line search when the fixed step
    makes a log-link fit overflow; only these fits change step rule."""
    from mboostrs._errors import MboostrsRuntimeError

    try:
        return _out_of_fold_mean(data, response, formula, family, folds, mstop, nu,
                                 env=env, cache=cache, judge=judge)
    except MboostrsRuntimeError as exc:
        if "non-finite" not in str(exc) or _STEP.get() != "fixed":
            raise
        token = _STEP.set("line_search")
        try:
            return _out_of_fold_mean(data, response, formula, family, folds, mstop, nu,
                                     env=env, cache=None, judge=judge)
        finally:
            _STEP.reset(token)


def _out_of_fold_mean(data, response, formula, family, folds, mstop, nu,  # noqa: ARG001
                      env=None, cache=None, judge=None):
    """Out-of-fold response predictions, and the rows they belong to.

    `cache`, when the probes share one within a call, remembers
    the fit for each fold so a later probe with the same specification
    reuses it instead of refitting. `judge`, when the fold design carries
    one (a rolling-origin scheme judges only the horizon block), names the
    rows a fold is judged on; without it every zero-weight row counts,
    which is the right judge set for k-fold and grouped splits.
    """

    folds = np.asarray(folds, dtype=float)
    n_rows, n_folds = folds.shape
    predicted = np.full(n_rows, np.nan)
    fits = 0
    for column in range(n_folds):
        in_bag = folds[:, column]
        out = in_bag == 0
        if judge is not None:
            out &= np.asarray(judge, dtype=bool)[:, column]
        held_out = np.flatnonzero(out)
        if held_out.size == 0:
            continue
        fit, hit = _shared_fold_fit(
            cache, data, formula, family, folds, column, mstop, nu, env)
        if not hit:
            fits += 1
        predicted[held_out] = np.asarray(
            fit.predict(type="response"), dtype=float)[held_out]
    return predicted, fits


def _shared_fold_fit(cache, data, formula, family, folds, column, mstop, nu,
                    env):
    """The fold-column fit for one specification, from the cache if a probe
    already made it. Returns `(model, was_cached)`."""
    if cache is not None:
        return cache.fold_fit(data, formula, family, folds, column, mstop,
                              nu, env)
    from mboostrs import gamboost

    fit = gamboost(formula, data=data, family=family, env=env,
                   control=_control(mstop, nu),
                   weights=np.asarray(folds, dtype=float)[:, column],
                   **_offset_kwargs())
    return fit, False


#: Budget ladder for the zero-inflation count scan (#202): a candidate that
#: leaves its risk curve falling at the cap has not been compared at all, so
#: the ladder has to reach well past a single 300-step rung. The top rung costs
#: about a minute of scanning on a 1,500-row linear specification; the
#: ladder only climbs while the ranking has not turned.
_ZERO_SCAN_BUDGETS = (300, 1200, 4800, 19200)


#: LSS families whose scan win means the zeros need their own component (#202).
_ZERO_CAPABLE_LSS = frozenset(
    {"ZIPoLSS", "ZINBLSS", "ZeroAdjustedPoissonLSS"})


#: LSS scan names that map back to the single-parameter NBinomial: the counts
#: are overdispersed but the zeros need no separate component, so the
#: glmboost path (and every downstream probe) keeps working unchanged.
_NB_LSS_NAMES = frozenset(
    {"NBinomialLSS", "NegativeBinomialLSS", "GeometricLSS"})


#: Smooth learners the family scan linearizes: glmboostLSS fits one linear
#: term per predictor, and the scan compares families, not shapes.
_LEARNER_RE = re.compile(r"\b(bbs|btree|bns)\(")


def _linearize_formula(formula):
    """Map smooth terms to ``bols`` for the family scan.

    ``glmboostLSS`` fits one linear term per predictor, so a ``bbs`` formula
    fails every candidate. The scan compares families, not shapes, so smooth
    terms become linear here; the recommended shape is untouched. Anything
    unrecognized is left verbatim — the scan records per-family errors rather
    than raising, and the caller falls back when the Poisson baseline itself
    cannot fit.
    """
    lhs, _, rhs = partition_tilde(formula)
    out = []
    i = 0
    while i < len(rhs):
        m = _LEARNER_RE.match(rhs, i)
        if not m:
            out.append(rhs[i])
            i += 1
            continue
        # Consume the argument list, splitting top-level commas so nested
        # calls (bbs(log(x), df=4)) keep their first argument intact.
        j = m.end()
        depth = 1
        args, cur = [], []
        while j < len(rhs) and depth > 0:
            c = rhs[j]
            if c == "(":
                depth += 1
                cur.append(c)
            elif c == ")":
                depth -= 1
                if depth > 0:
                    cur.append(c)
            elif c == "," and depth == 1:
                args.append("".join(cur))
                cur = []
            else:
                cur.append(c)
            j += 1
        args.append("".join(cur))
        first = args[0].strip() if args and args[0].strip() else "x"
        out.append(f"bols({quote_name(first)})")
        i = j
    return f"{lhs}~{''.join(out)}"


def _route_zero_inflated(data, response, formula, folds, observed, zero_share):  # noqa: ARG001
    """Run the count-family scan when exact zeros dominate the response (#202).

    Called from :func:`probe_family` when more than half the response is
    exactly zero. Runs ``scan_lss_families(..., support="counts")`` with
    cross-validated risk, escalating the step budget while the leading
    family or the ``PoissonLSS`` baseline still has its out-of-bag risk
    falling at the cap, and adopts a zero-capable winner only once both
    curves have an interior minimum: a comparison whose risk curves are
    still falling has not actually turned, whatever the provisional ranking
    says. When even the largest budget leaves a curve at the cap the probe
    declines: Poisson is reported as the dtype-inferred family, not as a
    measured verdict, and the sentence names the budget that ran out.

    Returns a :class:`FamilyEvidence`, or ``None`` when the scan agrees with
    Poisson (or could not run) so the caller falls back to the dispersion
    rule. Never raises: a failed scan must not crash the caller, and a native
    panic from the scan's LSS fits surfaces here as a `BaseException` that
    declines to the dtype-inferred Poisson rather than aborting (#319).
    """
    from mboostrs import NBinomial, Poisson, boost_control
    from mboostrs.model_selection import scan_lss_families

    n = int(observed.size)
    n_folds = int(np.asarray(folds).shape[1]) if folds is not None else 5

    def _ok(rows):
        return [r for r in rows
                if r.get("status") == "ok" and r.get("cvrisk") is not None]

    def _interior(row, budget):
        step = row.get("cvrisk_mstop")
        return step is not None and step < budget

    rows, budget, spent = None, _ZERO_SCAN_BUDGETS[0], 0
    for step_budget in _ZERO_SCAN_BUDGETS:
        try:
            scanned = scan_lss_families(
                _linearize_formula(formula), data, support="counts",
                metric="cvrisk", fit_func="glmboostLSS",
                control=boost_control(step_budget, 0.1), folds=folds)
        except BaseException as exc:
            # The scan fits LSS candidates, so a native panic (#319) surfaces
            # here as a `BaseException`; a failed scan declines to a Poisson
            # verdict rather than aborting the caller.
            return FamilyEvidence(
                recommended=Poisson(), dispersion=float("nan"),
                spread_tracks_mean=float("nan"), n_scored=n, fits=0,
                sentence=(
                    f"{zero_share:.0%} exact zeros: the zero-inflation count "
                    f"scan could not run ({exc}); Poisson stands as the "
                    "dtype-inferred family"),
                declined=False)
        ok = _ok(scanned)
        base = next((r for r in ok if r["family"] == "PoissonLSS"), None)
        if not ok or base is None:
            return None
        rows, budget = scanned, step_budget
        spent += len(ok) * (1 + n_folds)
        if _interior(ok[0], budget) and _interior(base, budget):
            # The ranking has turned: both curves the adoption decision
            # rests on have left the cap, so a larger budget cannot
            # reorder them.
            break
    ok = _ok(rows)
    base = next((r for r in ok if r["family"] == "PoissonLSS"), None)
    best = ok[0]  # scan_lss_families sorts best-first
    winner = best["family"]
    if winner == "PoissonLSS" or best["cvrisk"] >= base["cvrisk"]:
        # The scan agrees with the dtype guess; let the dispersion rule and
        # its standard sentence speak.
        return None
    if winner not in _NB_LSS_NAMES | _ZERO_CAPABLE_LSS:
        return None
    if not (_interior(best, budget) and _interior(base, budget)):
        # Still at the cap at the largest budget: no ranking among the
        # count families has turned. Report Poisson as the dtype-inferred
        # family rather than adopting a provisional winner, and say what
        # ran out (#202: the tuned ZIP fit needed ~3,200 updates per
        # parameter, past every fixed budget a probe may assume).
        return FamilyEvidence(
            recommended=Poisson(), dispersion=float("nan"),
            spread_tracks_mean=float("nan"), n_scored=n, fits=spent,
            sentence=(
                f"{zero_share:.0%} exact zeros: the count scan's "
                f"cross-validated risk was still falling at the {budget}-step "
                f"cap ({winner} first at {best['cvrisk']:.3f} vs PoissonLSS "
                f"{base['cvrisk']:.3f}, a provisional ranking), so the probe "
                "declines to choose: Poisson stands as the dtype-inferred "
                "family, and scan_lss_families with a larger boost_control "
                "is the way to settle it"),
            declined=True)
    # The zeros need their own component. The downstream probes are
    # gamboost machinery, so the recommendation stays
    # single-parameter: NBinomial is materially better than Poisson on
    # zero-inflated counts, and the sentence names the scan's actual winner
    # with its margin for a caller who fits it directly with glmboostLSS.
    # (Adopting the LSS winner itself needs LSS-aware mstop/shape/interaction
    # probes — a separate enhancement.)
    return FamilyEvidence(
        recommended=NBinomial(), dispersion=float("nan"),
        spread_tracks_mean=float("nan"), n_scored=n, fits=spent,
        sentence=(
            f"{zero_share:.0%} exact zeros: the count scan (cvrisk, {budget} "
            f"steps) ranks {winner} first at {best['cvrisk']:.3f} vs "
            f"PoissonLSS {base['cvrisk']:.3f}, its held-out risk minimum "
            f"interior at {best['cvrisk_mstop']} steps, so the zeros get "
            "their own component; recommending NBinomial, the best "
            "single-parameter family — fit "
            f"{winner} directly with glmboostLSS for the scan winner"),
        declined=False)


def probe_family(data, response, formula, inferred, *, folds, mstop, nu,
                 env=None, validate=False, cache=None, judge=None,
                 fold_scheme=None):
    """Measure whether the response's spread matches the assumed family.

    Returns `None` when the response shape leaves nothing to choose between
    (a 0/1 response has one candidate), so the report can say the choice was
    not measured rather than implying a comparison happened.

    A measurement within sampling noise of the decision line does not
    choose: the probe declines, keeps the dtype-inferred family, and states
    both sides of the line, because the same data could have produced the
    other verdict. The standard errors are the ones the estimators carry at
    that sample size -- sqrt(2/n) for a Pearson dispersion under the Poisson
    it tests, 1/sqrt(n) for the correlation under independence -- times
    `_FAMILY_DECISION_SES`.

    A count response whose held-out dispersion is clearly below
    `_UNDERDISPERSION` varies less than a Poisson mean allows (a percentage
    or a rating stored as whole numbers), and Gaussian is recommended.

    When the spread of a positive response grows with its level, GammaReg is
    the family its variance calls for, but boosting it can still predict
    worse. Its gradient is multiplied by the shape parameter, which is
    recalibrated at every step and grows as the fit improves, so a fixed step
    length overshoots and the held-out Gamma risk stops being a guide to where
    to stop. With `validate`, GammaReg and Gaussian are compared on held-out
    squared error, each at its own cross-validated step count, and GammaReg is
    replaced when its squared error is worse by 2% and by two paired
    standard errors, or by half again. A count family (Poisson or NBinomial)
    is checked the same way.
    """
    from mboostrs import GammaReg, Gaussian, NBinomial, Poisson
    from mboostrs._frame import read_column

    if type(inferred).__name__ in ("Multinomial", "PropOdds"):
        # A class family follows from the response's labels; there is no
        # spread to measure. Its label codes read as numbers look like a count,
        # and a mean probe of a Multinomial returns one column per class.
        return None
    observed = _finite(np.asarray(read_column(data, response).values))
    if observed.size == 0:
        return None
    unique = np.unique(observed)
    is_binary = unique.size <= 2 and set(unique.tolist()) <= {0.0, 1.0}
    if is_binary:
        return None
    from mboostrs._screen import _large_whole_numbers

    is_count = bool(np.all(observed >= 0) and np.all(observed == np.round(observed))
                    and not _large_whole_numbers(observed))
    is_positive = bool(np.all(observed > 0))
    if not (is_count or is_positive):
        if validate and np.all(observed >= 0) and np.mean(observed == 0) < 0.5:
            # A non-negative measurement with zeros (an occupation count
            # scaled to a rate, a spend) is neither a count nor positive. A
            # log link fits effects that multiply; quasi-Poisson has that link
            # and a variance proportional to the mean, and needs no integers.
            evidence = FamilyEvidence(
                recommended=Poisson(), dispersion=float("nan"),
                spread_tracks_mean=float("nan"), n_scored=int(observed.size), fits=0,
                sentence=(
                    f"non-negative with {np.mean(observed == 0):.0%} zeros and "
                    f"not whole numbers: a log link (quasi-Poisson) was tried "
                    f"against Gaussian"))
            return _validate_against_gaussian(
                Poisson(), data, response, formula, folds, nu, env, evidence,
                cache=cache, judge=judge, fold_scheme=fold_scheme,
                require_better=True)
        return None

    if is_positive and not is_count:
        from mboostrs._screen import NARROW_POSITIVE_CV, _narrow_positive

        if np.all(observed <= 1):
            evidence = FamilyEvidence(
                recommended=Gaussian(), dispersion=float("nan"),
                spread_tracks_mean=float("nan"), n_scored=int(observed.size),
                fits=0,
                sentence=(
                    "every response lies in (0, 1). GammaReg's support "
                    "continues past 1, so the mean candidate is Gaussian"
                    + (" and BetaLSS, the proportion family, is scored "
                       "against it on held-out log score"
                       if validate else
                       ". BetaLSS is the proportion family and is not in "
                       "this search")))
            if validate:
                return _validate_lss(
                    "BetaLSS", data, response, formula, folds, mstop, nu,
                    env, evidence, mean_mstop=mstop, cache=cache,
                    judge=judge, fold_scheme=fold_scheme)
            return evidence
        if _narrow_positive(observed):
            cv = float(np.std(observed) / np.mean(observed))
            return FamilyEvidence(
                recommended=Gaussian(), dispersion=float("nan"),
                spread_tracks_mean=float("nan"), n_scored=int(observed.size), fits=0,
                sentence=(
                    f"the response's standard deviation is {cv:.1%} of its mean, "
                    f"below {NARROW_POSITIVE_CV:.0%}: a Gamma's spread would change "
                    f"by as little across the range of means, which the data cannot "
                    f"tell from constant variance, and boosting a Gamma that narrow "
                    f"diverges, so Gaussian"))
        # The spread is read against a Gaussian mean. A Gamma mean fit on a
        # response it does not suit can diverge, and residuals from a diverging
        # fit grow with its fitted value whatever the data's variance is.
        mean_family = Gaussian()
    else:
        mean_family = inferred

    predicted, fits = _out_of_fold_mean_or_search(
        data, response, formula, mean_family, folds, mstop, nu, env=env,
        cache=cache, judge=judge)
    scored = np.isfinite(predicted)
    if scored.sum() < 8:
        return None
    y = np.asarray(read_column(data, response).values, dtype=float)[scored]
    mu = predicted[scored]
    residual = y - mu
    n_scored = int(scored.sum())

    declined = False
    if is_count:
        zero_share = float(np.mean(observed == 0.0))
        if zero_share > 0.5:
            # More exact zeros than a Poisson mean explains: run the count
            # scan and let a zero model compete for the recommendation,
            # rather than reporting Poisson from the dispersion rule (#202).
            routed = _route_zero_inflated(
                data, response, formula, folds, observed, zero_share)
            if routed is not None:
                return routed
        # A held-out mean near zero would make one row's term enormous (hours
        # worked, mostly zero, gave a dispersion of 1e11): floor it at a
        # thousandth of the mean response.
        safe = np.maximum(mu, max(1e-3 * float(np.mean(y)), 1e-8))
        dispersion = float(np.mean(residual ** 2 / safe))
        se = float(np.sqrt(2.0 / n_scored))
        declined = (abs(dispersion - _OVERDISPERSION)
                    < _FAMILY_DECISION_SES * se)
        under = dispersion + _FAMILY_DECISION_SES * se < _UNDERDISPERSION
        if under:
            recommended = Gaussian()
            sentence = (
                f"held-out Pearson dispersion {dispersion:.2f}, below the "
                f"{_UNDERDISPERSION:.2f} line by more than sampling noise "
                f"(standard error {se:.2f} on {n_scored} scored rows): the "
                "counts vary far less than a Poisson mean allows, as bounded "
                "scores and percentages do, so a constant-variance Gaussian")
        elif declined:
            recommended = inferred
            sentence = (
                f"held-out Pearson dispersion {dispersion:.2f} is within "
                f"sampling noise of the {_OVERDISPERSION:g} line that "
                f"separates Poisson from NBinomial (standard error {se:.2f} "
                f"on {n_scored} scored rows), so the probe declines to "
                f"choose: {type(inferred).__name__} stands as the "
                "dtype-inferred family, and `cvrisk` on both is the way to "
                "separate them")
        else:
            recommended = NBinomial() if dispersion > _OVERDISPERSION else Poisson()
            sentence = (
                f"held-out Pearson dispersion {dispersion:.2f}: "
                + ("the counts are more spread than a Poisson mean allows, so "
                   "NBinomial carries the extra variance"
                   if dispersion > _OVERDISPERSION else
                   "consistent with Poisson, whose variance equals its mean"))
        tracks = float("nan")
    else:
        variance = float(np.var(residual)) or 1.0
        dispersion = float(np.mean(residual ** 2) / variance)
        absolute = np.abs(residual)
        if absolute.std() > 0 and mu.std() > 0:
            tracks = float(np.corrcoef(absolute, mu)[0, 1])
        else:
            tracks = 0.0
        se = float(1.0 / np.sqrt(n_scored))
        declined = abs(tracks - _SPREAD_TRACKS) < _FAMILY_DECISION_SES * se
        # Choose, rather than defer to the dtype guess: a positive response
        # is inferred as GammaReg, so "keep what was inferred" would leave a
        # constant-variance response on a family that models a constant
        # coefficient of variation.
        grows = tracks > _SPREAD_TRACKS
        if declined:
            recommended = inferred
            sentence = (
                f"spread against level: correlation {tracks:+.2f} between the "
                f"absolute residual and the fitted mean is within sampling "
                f"noise of the ±{_SPREAD_TRACKS:g} line that separates a "
                f"constant-variance Gaussian from a spread-that-grows Gamma "
                f"(standard error {se:.2f} on {n_scored} scored rows), so the "
                f"probe declines to choose: {type(inferred).__name__} stands "
                "as the dtype-inferred family, and `cvrisk` on both is the "
                "way to separate them")
        elif grows:
            recommended = GammaReg()
            sentence = (
                f"spread against level: correlation {tracks:+.2f} between the "
                f"absolute residual and the fitted mean — "
                "the spread grows with the level, which is what a Gamma "
                "models and a Gaussian does not")
        else:
            recommended = Gaussian()
            sentence = (
                f"spread against level: correlation {tracks:+.2f} between the "
                f"absolute residual and the fitted mean — "
                "the spread does not grow with the level, so a constant-"
                "variance Gaussian fits it and Gamma's growing spread does not")

    evidence = FamilyEvidence(
        recommended=recommended, dispersion=dispersion,
        spread_tracks_mean=tracks, n_scored=n_scored,
        fits=fits, sentence=sentence, declined=declined)
    if validate and not is_count and type(recommended).__name__ == "GammaReg":
        evidence = _validate_gamma(data, response, formula, folds, nu, env,
                                   evidence, cache=cache, judge=judge,
                                   fold_scheme=fold_scheme)
        # The spread grows with the level; whether the shape itself moves
        # with the covariates is what a second predictor would add (#228).
        # Asked against whichever mean family survived the squared-error
        # check: a boosted GammaReg whose fixed step overshoots and loses
        # to Gaussian is the pathology GammaLSS's stabilized gradient
        # exists for, so the distributional question is still live.
        evidence = _validate_lss(
            "GammaLSS", data, response, formula, folds, mstop, nu, env,
            evidence, mean_mstop=mstop, cache=cache, judge=judge,
            fold_scheme=fold_scheme)
    elif validate and is_count and type(recommended).__name__ in ("Poisson", "NBinomial"):
        evidence = _validate_against_gaussian(
            recommended, data, response, formula, folds, nu, env, evidence,
            cache=cache, judge=judge, fold_scheme=fold_scheme)
    return evidence


#: A non-Gaussian candidate is replaced by Gaussian when its held-out squared
#: error is worse by this share and by two paired standard errors ...
_GAMMA_MSE_MARGIN = 0.02


#: ... or by this ratio, whatever the standard error.
_RUNAWAY_MSE_RATIO = 1.5


def _tuned_fold_mse(data, response, formula, family, folds, nu, env, *,
                    is_candidate=False, cache=None, judge=None, fold_scheme=None):
    """Per-fold held-out squared error of a mean family at its own
    cross-validated step count.

    Returns `(per-fold errors, step count, fits, status)`; `status` is
    `None` on success, `"invalid"` when the tuning rejected the inputs, and
    `"diverged"` when a candidate's risk went non-finite under every step
    rule.

    A candidate whose fixed-step fit diverges is refitted with the line
    search before it is judged: a log link on a response with a wide range
    overflows in the first fixed steps, which says nothing about how well
    the family predicts.
    """
    from mboostrs._errors import MboostrsRuntimeError
    from mboostrs._frame import read_column
    from mboostrs.explore import tune_mstop

    y = np.asarray(read_column(data, response).values, dtype=float)
    steps = ((_STEP.get(), "line_search")
             if is_candidate and _STEP.get() == "fixed" else (_STEP.get(),))
    tuning, step_used, fits = None, steps[0], 0
    for step_used in steps:
        try:
            with warnings.catch_warnings():
                # A search cut short here is weighed by this probe itself.
                warnings.filterwarnings("ignore", message=_SEARCH_ENDED_FALLING)
                tuning = tune_mstop(
                    formula, data, family,
                    folds=fold_scheme if fold_scheme is not None else folds,
                    start=200, nu=nu, extensions=1, env=env, step=step_used)
            break
        except MboostrsRuntimeError as exc:
            if not is_candidate or "non-finite" not in str(exc):
                raise
            tuning = None
        except ValueError:
            return np.asarray([]), 0, fits, "invalid"
    if tuning is None:
        return np.asarray([]), 0, fits, "diverged"
    fits += tuning.fits
    token = _STEP.set(step_used)
    try:
        predicted, used = _out_of_fold_mean(
            data, response, formula, family, folds,
            max(1, tuning.mstop), nu, env=env,
            cache=cache if step_used == steps[0] else None, judge=judge)
    finally:
        _STEP.reset(token)
    fits += used
    return (_per_fold_mse(y, predicted, folds), int(max(1, tuning.mstop)),
            fits, None)


def _per_fold_mse(y, predicted, folds):
    """Mean squared error of `predicted` on each fold's held-out rows (the
    rows with a finite prediction), one value per fold that has any."""
    per_fold = []
    for column in range(folds.shape[1]):
        ok = (folds[:, column] == 0) & np.isfinite(predicted)
        if ok.any():
            per_fold.append(float(np.mean((y[ok] - predicted[ok]) ** 2)))
    return np.asarray(per_fold)


def _mse_worse(candidate_mse, base_mse, se):
    """True when `candidate_mse` is worse than `base_mse` by
    `_GAMMA_MSE_MARGIN` and two paired standard errors, or by
    `_RUNAWAY_MSE_RATIO`.

    A fit that runs away in one fold makes the standard error large enough
    to excuse anything (energy_efficiency: 26 against 2.66, standard error
    22), while a genuine Poisson count can trail Gaussian by 6% at one
    standard error from noise alone.
    """
    excess = candidate_mse - base_mse
    return bool((excess > _GAMMA_MSE_MARGIN * base_mse
                 and (not np.isfinite(se) or excess > 2.0 * se))
                or candidate_mse > _RUNAWAY_MSE_RATIO * base_mse)


def _validate_gamma(data, response, formula, folds, nu, env, evidence,
                    cache=None, judge=None, fold_scheme=None):
    """Keep GammaReg only if it predicts the response about as well as Gaussian."""
    from mboostrs import GammaReg

    return _validate_against_gaussian(
        GammaReg(), data, response, formula, folds, nu, env, evidence,
        cache=cache, judge=judge, fold_scheme=fold_scheme)


def _validate_against_gaussian(candidate, data, response, formula, folds, nu, env,
                               evidence, cache=None, judge=None, fold_scheme=None,
                               require_better=False):
    """Replace `candidate` (GammaReg, Poisson or NBinomial) by Gaussian when
    its held-out squared error, each at its own cross-validated step count,
    is worse by `_GAMMA_MSE_MARGIN` and two paired standard errors, or by
    `_RUNAWAY_MSE_RATIO`.

    The spread measurements pick the family whose variance matches the data;
    this asks whether the boosted fit of that family predicts the mean as
    well. A count family on a whole-number measurement with a mass at zero
    (hours worked per week) and a Gamma whose recalibrated shape makes the
    fixed step overshoot both fit the variance and predict the mean worse.
    """
    from dataclasses import replace

    from mboostrs import Gaussian
    from mboostrs.explore import _paired_se, _partitions

    label = type(candidate).__name__
    folds = np.asarray(folds, dtype=float)
    fits = evidence.fits
    fold_mse, tuned = {}, {}
    for name, family in (("candidate", candidate), ("gaussian", Gaussian())):
        per_fold, tuned_mstop, used, status = _tuned_fold_mse(
            data, response, formula, family, folds, nu, env,
            is_candidate=name == "candidate", cache=cache, judge=judge,
            fold_scheme=fold_scheme)
        fits += used
        if status == "invalid":
            return evidence
        if status == "diverged":
            # A fit that diverges under every step rule has lost the comparison.
            return replace(
                evidence, recommended=Gaussian(), fits=fits,
                sentence=evidence.sentence + f"; but boosted, {label} diverged "
                "(the risk became non-finite along the path), so Gaussian")
        fold_mse[name] = per_fold
        tuned[name] = tuned_mstop
    candidate_mse = float(np.mean(fold_mse["candidate"]))
    gaussian_mse = float(np.mean(fold_mse["gaussian"]))
    se = _paired_se(fold_mse["candidate"], fold_mse["gaussian"], _partitions(folds))
    excess = candidate_mse - gaussian_mse
    worse = _mse_worse(candidate_mse, gaussian_mse, se)
    if require_better:
        # A family the response's shape does not call for (a log link for a
        # non-negative measurement with zeros) must earn its place: it is
        # kept only when it predicts better by the same margin.
        better = (-excess > _GAMMA_MSE_MARGIN * gaussian_mse
                  and np.isfinite(se) and -excess > 2.0 * se)
        if not better:
            return replace(
                evidence, recommended=Gaussian(), fits=fits,
                candidate_mse=candidate_mse, gaussian_mse=gaussian_mse,
                mse_difference_se=se, gamma_mse=float("nan"),
                sentence=(
                    f"{evidence.sentence}; boosted, {label} does not predict "
                    f"clearly better (held-out squared error {candidate_mse:.3g} "
                    f"against {gaussian_mse:.3g}, standard error of the "
                    f"difference {se:.2g}), so Gaussian"))
        return replace(
            evidence, fits=fits, candidate_mse=candidate_mse,
            gaussian_mse=gaussian_mse, mse_difference_se=se, gamma_mse=float("nan"),
            sentence=(
                f"{evidence.sentence}; boosted, {label} predicts better: held-out "
                f"squared error {candidate_mse:.3g} against {gaussian_mse:.3g} "
                f"for Gaussian (standard error of the difference {se:.2g})"))
    if worse:
        why = (". GammaReg's gradient is scaled by its shape parameter, which "
               "grows as the fit improves, and a fixed step length overshoots"
               if label == "GammaReg" else "")
        sentence = (
            evidence.sentence + f"; but boosted, {label} predicts worse: held-out "
            f"squared error {candidate_mse:.3g} against {gaussian_mse:.3g} for "
            f"Gaussian (standard error of the difference {se:.2g}), each at its "
            f"own cross-validated step count, so Gaussian{why}")
        recommended = Gaussian()
    else:
        sentence = (
            evidence.sentence + f"; boosted, {label} predicts as well as Gaussian "
            f"within sampling noise (held-out squared error {candidate_mse:.3g} "
            f"against {gaussian_mse:.3g}, standard error of the difference "
            f"{se:.2g})")
        recommended = evidence.recommended
    gamma = candidate_mse if label == "GammaReg" else float("nan")
    kept = "candidate" if type(recommended).__name__ == label else "gaussian"
    return replace(evidence, recommended=recommended, sentence=sentence, fits=fits,
                   candidate_mse=candidate_mse, gamma_mse=gamma,
                   gaussian_mse=gaussian_mse, mse_difference_se=se,
                   mean_mstop=tuned[kept])


#: An LSS family replaces the mean family only when its held-out log score
#: is better than the mean family's by this share and by two paired
#: standard errors — the same margins `_validate_against_gaussian` uses on
#: squared error, on the one scale both families share: nats per row.
_LSS_LOGSCORE_MARGIN = _GAMMA_MSE_MARGIN


def _unit_free_log_score(score, data, response, lss_family):
    """A mean log score (nats per row) on the scale of ``y / sd(y)``.

    The adoption bar is a share of the mean family's log score, and a log
    score shifts by ``log(c)`` when the response is measured in units ``c``
    times smaller: the same data in dollars and in thousands of dollars would
    face different bars. Read on the response divided by its SD the score,
    and so the bar, is the same in any units; differences between two scores
    are unchanged. A family whose response has no units (proportions,
    counts) is left as it is.
    """
    from mboostrs import _rust
    from mboostrs._frame import read_column

    y = np.asarray(read_column(data, response).values, dtype=float)
    y = y[np.isfinite(y)]
    if y.size < 2:
        return score
    scale = _rust.lss_auto_response_scale(
        lss_family._rust_name, int(lss_family.n_params), np.ascontiguousarray(y),
        np.ones(y.size))
    return score if scale is None else score - float(np.log(scale))


def _gaussian_fold_nll(fit, y, held, weights):
    """Held-out Gaussian log score at a sigma the fold's own rows estimate."""
    mu = np.asarray(fit.predict(type="response"), dtype=float)
    in_bag = weights > 0
    sigma2 = float(np.average((y[in_bag] - mu[in_bag]) ** 2,
                              weights=weights[in_bag])) or 1.0
    rows = held & np.isfinite(mu)
    return float(np.mean(
        0.5 * np.log(2.0 * np.pi * sigma2)
        + (y[rows] - mu[rows]) ** 2 / (2.0 * sigma2)))


def _family_fold_logscores(data, response, formula, family, folds, mstop, nu,
                           env=None, cache=None, judge=None):
    """Per-fold held-out log score, in nats per row, of a mean family.

    A Gaussian is scored at a sigma each fold estimates on its own training
    rows; a family with a nuisance parameter (GammaReg's shape) at the fold
    fit's own nuisance value, the same rule `family_held_out_score` applies.
    """
    from mboostrs._frame import read_column
    from mboostrs.explore import _fitted_family_score

    folds = np.asarray(folds, dtype=float)
    y = np.asarray(read_column(data, response).values, dtype=float)
    scores, folds_used, fits = [], [], 0
    for column in range(folds.shape[1]):
        weights = folds[:, column]
        held = weights == 0
        if judge is not None:
            held &= np.asarray(judge, dtype=bool)[:, column]
        if not held.any():
            continue
        with warnings.catch_warnings():
            # A fold fit whose step length is too large for the loss's
            # curvature warns about its own path; this probe weighs the
            # scores, not the paths.
            warnings.simplefilter("ignore")
            fit, hit = _shared_fold_fit(
                cache, data, formula, family, folds, column, mstop, nu, env)
        if not hit:
            fits += 1
        if type(family).__name__ == "Gaussian":
            score = _gaussian_fold_nll(fit, y, held, weights)
        else:
            mu = np.asarray(fit.predict(type="response"), dtype=float)
            rows = held & np.isfinite(mu)
            score = _fitted_family_score(
                fit, family, y[rows], mu[rows], np.ones(int(rows.sum())))
        scores.append(score)
        folds_used.append(column)
    return np.asarray(scores, dtype=float), folds_used, fits


class _LSSMu:
    """A distributional family with every parameter but the first fixed.

    The shape, pair and residual-tree probes vary the formula of one
    predictor and score each variant by held-out risk. For a distributional
    family that predictor is `mu`; this object carries the family and the
    formula of the other parameter, which the probes leave as the family
    probe chose it, so a probe passes a `mu` formula and the scorers here
    cross-validate the family's own held-out loss (`_lss_fold_logscores`).
    `optimal` records, for each `mu` formula scored, the per-parameter step
    counts at its optimum and the step length it was scored at.
    """

    def __init__(self, family, other_formula):
        self.family = family
        self.other_formula = other_formula
        self.param_names = tuple(family.param_names)
        self.optimal = {}

    def formula(self, mu_formula):
        """The multi-parameter formula with `mu_formula` as the first entry."""
        return {self.param_names[0]: mu_formula,
                self.param_names[1]: self.other_formula}


def _lss_mu_scan(view, data, response, mu_formula, folds, largest, nu, env,
                 fold_scheme):
    """`(risk, fits, per-fold risks, at_cap)` of a `mu` formula under the
    distributional family's held-out loss (nats per row for the log score the
    family probe reports), the shape `_path_held_out_scan` returns."""
    n_folds = int(np.asarray(folds).shape[1])
    out = _lss_fold_logscores(
        data, response, view.formula(mu_formula), view.family, folds,
        fold_scheme, largest, nu, env)
    if out is None:
        return float("nan"), n_folds, (), False
    mean, per_fold, _, optimal, fits, at_boundary, used = out
    view.optimal[(mu_formula, float(nu))] = (tuple(int(m) for m in optimal), int(used))
    return float(mean), int(fits), tuple(float(v) for v in per_fold), bool(at_boundary)


#: Gradient stabilization every distributional candidate is fitted with.
#: The cyclic LSS fit updates the location and the shape in turn; the
#: unstabilized gradient of the shape grows with the fitted spread, and at
#: the step length the probes use (nu = 0.3) the path becomes unstable after
#: about ten cycles on a positive response with a wide range.
_LSS_STABILIZATION = "L2"


#: Points on the diagonal step-count grid. The cyclic engine reads every
#: point off one fitted path per fold, so a longer grid costs no fits.
_LSS_GRID_POINTS = 10


#: Times the largest step count is doubled while the optimum sits at the top
#: of the grid. Each doubling refits one path per fold.
_LSS_EXTENSIONS = 3


def _lss_candidate(lss_name):
    """The distributional family `lss_name`, with `_LSS_STABILIZATION`."""
    from importlib import import_module

    return getattr(import_module("mboostrs"), lss_name)(
        stabilization=_LSS_STABILIZATION)


def _lss_fold_logscores(data, response, formula, lss_family, folds,  # noqa: ARG001
                        fold_scheme, mstop, nu, env):
    """Per-fold held-out log score of a distributional family, nats/row.

    The cyclic engine reads a whole diagonal grid off one fitted path per
    fold, so this costs one fit per fold whatever the grid length. When the
    optimum is the largest step count, that count is doubled (at most
    `_LSS_EXTENSIONS` times, and not past `_MSTOP_EXTENSION_CAP`) and the
    grid is read again, so the reported optimum is an interior minimum
    unless the cap is reached. Returns `(mean score, per-fold scores, fold
    columns, per-parameter mstop at the optimum, fits, at_boundary,
    largest)` or `None` when the family cannot be fitted on these folds at
    all. `at_boundary` is True when the score was still improving at the
    largest step count tried, `largest`.
    """
    from mboostrs import boost_control
    from mboostrs.gamlss import cvrisk_gamboostLSS, diagonal_grid

    kept, largest = None, max(1, int(mstop))
    fits = 0
    for _ in range(_LSS_EXTENSIONS + 1):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = cvrisk_gamboostLSS(
                    formula, data, families=lss_family,
                    control=boost_control(largest, nu),
                    folds=(fold_scheme if fold_scheme is not None
                           else np.asarray(folds, dtype=float)),
                    grid=diagonal_grid(largest, len(lss_family.param_names),
                                       length_out=_LSS_GRID_POINTS),
                    env=env,
                )
        except BaseException:
            # #319: a failed candidate must never abort the whole search. The
            # native layer reports some failures as a PyO3 `PanicException`,
            # which derives from `BaseException`, not `Exception` (e.g.
            # `digamma(0)` on the GammaLSS path); catching only `Exception`
            # let those escape and killed the caller instead of declining the
            # family.
            result = None
        risk = (np.asarray(result.risk_matrix, dtype=float)
                if result is not None else np.empty(0))
        if risk.size == 0 or not np.all(np.isfinite(risk)):
            # A longer path that breaks down leaves the shorter, finite one
            # as the answer, flagged as not having reached its minimum.
            if kept is not None:
                kept = (*kept[:5], True, kept[6])
            return kept
        best = int(np.argmin(np.nanmean(risk, axis=0)))
        n_folds = int(risk.shape[0])
        at_edge = best == risk.shape[1] - 1
        fits += n_folds
        kept = (float(np.nanmean(risk[:, best])), risk[:, best],
                list(range(n_folds)), list(result.optimal_mstop), fits,
                at_edge, largest)
        if not at_edge or 2 * largest > _MSTOP_EXTENSION_CAP:
            break
        largest *= 2
    return kept


def _lss_fold_mean_mse(data, response, formula, lss_family, folds, mstop,
                       nu, env, judge=None):
    """Per-fold held-out squared error of a distributional family's mean
    (mu on the response scale), each fold fitted at `mstop` steps per
    parameter. Returns `(errors, fits)`, or `None` when a fit fails."""
    from mboostrs import boost_control, gamboostLSS
    from mboostrs._frame import read_column

    folds = np.asarray(folds, dtype=float)
    y = np.asarray(read_column(data, response).values, dtype=float)
    predicted = np.full(len(y), np.nan)
    fits = 0
    for column in range(folds.shape[1]):
        weights = folds[:, column]
        held = weights == 0
        if judge is not None:
            held &= np.asarray(judge, dtype=bool)[:, column]
        if not held.any():
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = gamboostLSS(
                    formula, data=data, families=lss_family,
                    control=boost_control(int(mstop), nu), weights=weights,
                    env=env)
                mu = np.asarray(
                    fit.predict(parameter="mu", type="response"), dtype=float)
        except BaseException:
            return None
        fits += 1
        predicted[held] = mu[held]
    return _per_fold_mse(y, predicted, folds), fits


def _validate_lss(lss_name, data, response, formula, folds, mstop, nu, env,
                  evidence, mean_mstop, cache=None, judge=None,
                  fold_scheme=None, lss_formula=None):
    """Offer the distributional family the response's support points at, and
    adopt it only when it passes two held-out checks against the mean family.

    The log-score check: its held-out log score is better than the mean
    family's by `_LSS_LOGSCORE_MARGIN` (a share of the mean family's score
    read on the response divided by its SD, `_unit_free_log_score`) and two
    paired standard errors. The
    mean check: its held-out squared error of the mean (mu on the response
    scale) is no worse than the mean family's by `_GAMMA_MSE_MARGIN` and two
    paired standard errors (the rule `_validate_against_gaussian` applies).
    Both checks are adoption gates, so a paired standard error that cannot
    be computed from the folds given -- one fold, or a non-finite fold
    difference -- fails the check it belongs to: an uncomputable proof is a
    refusal, never a waiver.
    The mean family is tuned by cross-validation and both checks score it at
    that step count; `mean_mstop` is the fallback when it cannot be tuned.
    The distributional candidate is fitted with `_LSS_STABILIZATION` on a
    step-count grid that is extended while its optimum sits at the top.

    `lss_formula` is the multi-parameter formula to score; it defaults to the
    mean's single `formula` (BetaLSS and GammaLSS fit both parameters from the
    same right-hand side). The heteroscedasticity probe passes a mapping that
    gives `sigma` its own covariate terms (#322).

    The support says a response inside (0, 1) is beta-shaped and a positive
    response whose spread grows is gamma-shaped; what this comparison
    measures is whether modelling the second parameter buys anything, and
    whether it does so without giving up accuracy of the mean. A
    constant-shape truth leaves the mean family within the margin, and the
    mean family stands: its one nuisance parameter is estimated while
    boosting, and a second predictor that says nothing new should not be
    adopted (#228). A log score can be won by the spread model while the
    mean is fitted worse than the mean family fits it; the mean check
    refuses that. Without `validate` the probe never reaches here, and
    the support sentence alone names the family it did not search.
    """
    from dataclasses import replace

    from mboostrs.explore import _paired_se, _partitions

    lss_family = _lss_candidate(lss_name)
    mean_family = evidence.recommended
    mean_label = type(mean_family).__name__
    folds = np.asarray(folds, dtype=float)
    lss = _lss_fold_logscores(
        data, response,
        lss_formula if lss_formula is not None else formula,
        lss_family, folds, fold_scheme, mstop, nu, env)
    if lss is None:
        return replace(
            evidence, sentence=(
                evidence.sentence + f"; boosted, {lss_name} could not be "
                f"fitted on these folds, so {mean_label} stands"))
    lss_mean, lss_scores, lss_folds, optimal, lss_fits, at_boundary, largest = lss
    stab = lss_family.stabilization
    boundary = (f"; its held-out score was still improving at {largest} steps, "
                "the largest tried" if at_boundary else "")

    # The mean family at its own cross-validated step count, for both checks.
    from mboostrs import Gaussian
    from mboostrs._frame import read_column

    y = np.asarray(read_column(data, response).values, dtype=float)
    fits = evidence.fits + lss_fits
    tuned_mstop = (evidence.mean_mstop
                   if evidence.mean_mstop and isinstance(mean_family, Gaussian)
                   else 0)
    if tuned_mstop:
        predicted, used = _out_of_fold_mean(
            data, response, formula, mean_family, folds, tuned_mstop, nu,
            env=env, cache=cache, judge=judge)
        mean_mse, fits = _per_fold_mse(y, predicted, folds), fits + used
    else:
        mean_mse, tuned_mstop, used, status = _tuned_fold_mse(
            data, response, formula, mean_family, folds, nu, env,
            is_candidate=not isinstance(mean_family, Gaussian), cache=cache,
            judge=judge, fold_scheme=fold_scheme)
        fits += used
        if status is not None:
            mean_mse, tuned_mstop = None, max(1, int(mean_mstop))
    mean_scores, mean_folds, mean_fits = _family_fold_logscores(
        data, response, formula, mean_family, folds, tuned_mstop, nu,
        env=env, cache=cache, judge=judge)
    fits += mean_fits
    paired = [(score, column) for score, column in zip(lss_scores, lss_folds,
                                                      strict=True)
              if column in mean_folds and np.isfinite(score)]
    mean_by_fold = dict(zip(mean_folds, mean_scores, strict=True))
    firsts = np.asarray([score for score, _ in paired], dtype=float)
    seconds = np.asarray([mean_by_fold[column] for _, column in paired])
    se = (_paired_se(firsts, seconds, _partitions(folds))
          if paired else float("nan"))
    improvement = float(np.mean(seconds) - lss_mean) if paired else 0.0
    # Adoption needs the paired proof itself: a standard error that cannot
    # be computed from these folds (one fold, or a non-finite fold
    # difference) is a refusal, never a waiver -- the rule
    # `_validate_against_gaussian`'s `require_better` path already applies.
    bar_score = (_unit_free_log_score(float(np.mean(seconds)), data, response, lss_family)
                 if paired else 0.0)
    better = bool(
        paired
        and improvement > _LSS_LOGSCORE_MARGIN * abs(bar_score)
        and np.isfinite(se) and improvement > 2.0 * se)
    mean_score = float(np.mean(seconds)) if paired else float("nan")
    score_text = (
        f"{lss_name}'s held-out log score is {lss_mean:.3f} nats/row against "
        f"{mean_score:.3f} for {mean_label}"
        + (f" (standard error of the difference {se:.2g})"
           if np.isfinite(se) else ""))
    common = dict(
        fits=fits, lss_score=lss_mean, mean_log_score=mean_score,
        score_difference_se=se, mean_mstop=tuned_mstop,
        lss_stabilization=stab, lss_at_boundary=at_boundary,
        lss_largest=largest)
    if not better:
        return replace(
            evidence, **common,
            sentence=(
                evidence.sentence + f"; boosted with {stab} stabilization, "
                + score_text + boundary
                + f", not clearly better, so {mean_label}"))

    # The mean check: a better log score does not say the mean is fitted as
    # well as the mean family fits it.
    lss_mse = None
    if mean_mse is not None:
        lss_mse = _lss_fold_mean_mse(
            data, response,
            lss_formula if lss_formula is not None else formula,
            lss_family, folds, max(optimal), nu, env, judge=judge)
    if lss_mse is None or mean_mse is None or lss_mse[0].size != mean_mse.size:
        return replace(
            evidence, **common, lss_mean_check="failed",
            sentence=(
                evidence.sentence + f"; boosted with {stab} stabilization, "
                + score_text + boundary + f"; but the squared error of "
                f"{lss_name}'s mean could not be compared with {mean_label}'s, "
                f"so {mean_label}"))
    lss_mse_folds, mse_fits = lss_mse
    fits += mse_fits
    common["fits"] = fits
    mse_se = _paired_se(lss_mse_folds, mean_mse, _partitions(folds))
    lss_error, mean_error = float(np.mean(lss_mse_folds)), float(np.mean(mean_mse))
    mse_text = (
        f"the squared error of its mean is {lss_error:.3g} against "
        f"{mean_error:.3g} for {mean_label} at its tuned {tuned_mstop} steps"
        + (f" (standard error of the difference {mse_se:.2g})"
           if np.isfinite(mse_se) else ""))
    common.update(lss_mse=lss_error, mean_family_mse=mean_error,
                  lss_mse_se=mse_se)
    if not np.isfinite(mse_se):
        # The mean check is an adoption gate, so it follows the adoption
        # rule, not the veto rule: with no computable standard error it has
        # no proof and cannot pass. (`_mse_worse`'s own non-finite clause
        # serves its veto callers, where waiving can only refuse a
        # candidate, never adopt one.)
        return replace(
            evidence, **common, lss_mean_check="failed",
            sentence=(
                evidence.sentence + f"; boosted with {stab} stabilization, "
                + score_text + boundary + f"; but {mse_text}, and the "
                f"standard error of that difference cannot be computed "
                f"from these folds, so the mean check has no proof and "
                f"{mean_label} stands"))
    if _mse_worse(lss_error, mean_error, mse_se):
        return replace(
            evidence, **common, lss_mean_check="failed",
            sentence=(
                evidence.sentence + f"; boosted with {stab} stabilization, "
                + score_text + boundary + f"; but {mse_text}, a worse mean "
                f"by more than {_GAMMA_MSE_MARGIN:.0%} and two standard "
                f"errors, so {mean_label}"))
    return replace(
        evidence, recommended=lss_family, **common, lss_mean_check="passed",
        mean_family=mean_family,
        lss_mstop=tuple(int(m) for m in optimal), lss_formula=lss_formula,
        sentence=(
            evidence.sentence + f"; boosted with {stab} stabilization, "
            + score_text + boundary + f"; {mse_text}, not worse by more "
            f"than {_GAMMA_MSE_MARGIN:.0%} and two standard errors, "
            f"so {lss_name} carries both parameters"))


#: A shape replaces the incumbent when its mean held-out gain over the folds
#: exceeds this many paired fold standard errors, the rule the specification
#: search uses for every change.
_SHAPE_SE = 2.0


#: Without per-fold risks, a shape must beat the incumbent by this fraction
#: of its risk to replace it.
_SHAPE_MARGIN = 0.02


def _paired_gain(incumbent, candidate):
    """`(mean, standard error)` of the incumbent's minus the candidate's
    per-fold risk, or None when either lacks per-fold risks."""
    a, b = np.asarray(incumbent.fold_risk, float), np.asarray(candidate.fold_risk, float)
    if a.size < 2 or a.size != b.size or not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return None
    d = a - b
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(d.size))


#: Families whose risk is a negative log-likelihood with no lower bound at
#: zero: the risk of a good fit can be negative, so a share "of the risk"
#: needs the saturated model's risk subtracted first.
_LOG_LINK_FAMILIES = ("poisson", "nbinomial", "gammasreg")


def _risk_floor(family, data, response) -> float:
    """Mean risk per row of the saturated model (fitted value equal to the
    observation), the floor any held-out risk sits above.

    A relative gain ``(a - b) / a`` presumes a risk bounded below by zero,
    as squared error and the binomial loss are (their saturated risk is 0).
    Poisson, negative binomial and Gamma risks are negative log-likelihoods
    that go below zero, and near zero the ratio inflates a noise-level
    difference into tens of percent. Measured from this floor, the risk is
    half the deviance, and the shares mean what they mean for squared error.
    The family's own risk (with its default nuisance parameter) is evaluated
    at ``f = log(y)``; the floor is 0 for every other family.
    """
    from mboostrs._frame import read_column
    from mboostrs._rust import family_diagnostics
    from mboostrs.families import _family_params, _family_rust_name

    name = _family_rust_name(family)
    if name not in _LOG_LINK_FAMILIES:
        return 0.0
    y = np.asarray(read_column(data, response).values, dtype=float)
    y = y[np.isfinite(y)]
    if y.size == 0:
        return 0.0
    f = np.log(np.maximum(y, 1e-10))
    _, _, risk = family_diagnostics(name, _family_params(family),
                                    np.ascontiguousarray(y), f, np.ones(y.size))
    return float(risk) / y.size


def _relative_gain(worse, better, floor=0.0):
    """`(worse - better)` as a share of `worse` measured from `floor`."""
    scale = worse - floor
    return (worse - better) / scale if scale > 0 else 0.0


def _path_held_out_evidence(data, response, formula, family, folds, largest, nu,  # noqa: ARG001
                            env=None, fold_scheme=None):
    """The existing fold paths with their selected step and full-data replay.

    Keeping this evidence does not fit another model. The legacy risk/scan
    helpers retain their return shapes and fold-path budget accounting.
    """
    from mboostrs import gamboost
    from mboostrs.cvrisk import is_at_boundary

    fit = gamboost(formula, data=data, family=family, env=env,
                   control=_control(int(largest), nu), **_offset_kwargs())
    cv = fit.cvrisk(folds=fold_scheme if fold_scheme is not None
                    else np.asarray(folds, dtype=float), _inner=True)
    risk = tuple(float(v) for v in cv.aggregate)
    if not np.any(np.isfinite(risk[1:])):
        return None, ()
    chosen = int(cv.optimal_mstop)
    grid = tuple(int(v) for v in cv.grid)
    index = grid.index(chosen)
    per_fold = tuple(float(v) for v in np.asarray(cv.risk_matrix)[:, index])
    stopping = MstopEvidence(
        chosen=chosen, grid=grid, risk=risk,
        at_boundary=is_at_boundary(chosen, grid[-1]),
        fits=int(np.asarray(folds).shape[1]),
        sentence=f"mstop={chosen} — the adopted form's shared-fold path (cap {grid[-1]})",
        _fit=fit)
    return stopping, per_fold


@dataclass(frozen=True)
class CoordinateScore:
    """One candidate learner set for a coordinate pair, scored on shared folds.

    ``risk`` is the lowest mean held-out risk along the candidate's path (its
    own best step count), and ``fold_risk`` the per-fold risks at that step,
    which the paired comparison reads. ``risk`` is NaN when the path failed.
    """

    name: str
    formula: str
    risk: float
    fold_risk: tuple[float, ...]
    stopping: MstopEvidence | None = field(default=None, repr=False, compare=False)


def score_coordinate_candidates(data, response, candidates, family, folds, largest, nu,
                                *, env=None, fold_scheme=None):
    """``({name: CoordinateScore}, fits)`` for each formula in ``candidates``.

    Every candidate runs the same cross-validated path (`_path_held_out_risk`)
    on the same folds, so the per-fold differences are paired. A candidate
    whose path raises is scored NaN and cannot win a comparison.
    """
    from mboostrs._errors import MboostrsRuntimeError

    scores, fits = {}, 0
    for name, formula in candidates.items():
        if isinstance(family, _LSSMu):
            risk, n_fits, fold_risk, _ = _lss_mu_scan(
                family, data, response, formula, folds, largest, nu, env,
                fold_scheme)
            fits += n_fits
            scores[name] = CoordinateScore(
                name, formula, float(risk), tuple(fold_risk), None)
            continue
        try:
            stopping, fold_risk = _path_held_out_evidence(
                data, response, formula, family, folds, largest, nu,
                env=env, fold_scheme=fold_scheme)
            risk = float("nan") if stopping is None else stopping.risk[stopping.chosen]
        except (MboostrsRuntimeError, ValueError):
            risk, stopping, fold_risk = float("nan"), None, ()
        n_fits = int(np.asarray(folds).shape[1])
        fits += n_fits
        scores[name] = CoordinateScore(name, formula, float(risk), tuple(fold_risk), stopping)
    return scores, fits


def coordinate_beats(current, challenger, floor=0.0, *, margin=True):
    """``(beats, gain, z)``: whether ``challenger`` has less held-out risk than ``current``.

    ``gain`` is the relative reduction of the mean held-out risk, measured from
    ``floor`` (`_relative_gain`), and ``z`` the mean paired fold difference over
    its standard error (`_paired_gain`). The challenger beats the current
    learner when its paired difference is positive and at least two standard
    errors, or, when ``margin`` is True, when the reduction is at least 2% of
    the held-out risk. This is the rule `probe_shapes` applies to every shape
    alternative.
    """
    if not (np.isfinite(current.risk) and np.isfinite(challenger.risk)):
        return False, 0.0, 0.0
    gain = _relative_gain(current.risk, challenger.risk, floor)
    paired = _paired_gain(current, challenger)
    if paired is None:
        return bool(margin and gain >= _SHAPE_MARGIN), float(gain), 0.0
    mean, se = paired
    z = mean / se if se > 0 else (float("inf") if mean > 0 else 0.0)
    consistent = mean > 0 and z >= _SHAPE_SE
    return bool(consistent or (margin and gain >= _SHAPE_MARGIN)), float(gain), float(z)


@dataclass(frozen=True)
class MstopEvidence:
    """Where the cross-validated risk turned, and whether it turned at all."""

    chosen: int
    grid: tuple[int, ...]
    risk: tuple[float, ...]
    at_boundary: bool
    fits: int
    sentence: str
    #: The full-data fit of the last grid the sweep walked, at `largest`
    #: iterations -- the same specification, family and step length the
    #: recommendation settled on. The interaction screen truncates this path
    #: instead of fitting the main-effect model again. Carried privately: it
    #: is an optimisation input, not part of the evidence.
    _fit: object = field(default=None, repr=False, compare=False)
    #: Per-fold out-of-fold risk at `chosen`, carried so downstream comparisons
    #: (such as the residual-tree gate) do not have to re-run the incumbent CV.
    fold_scores: tuple[float, ...] = field(default=(), repr=False, compare=False)


#: The mstop grid is never extended past this many iterations.
#: `tune_mstop`'s warning when its search ends with the risk still falling.
_SEARCH_ENDED_FALLING = "the cross-validated risk was still falling"


_MSTOP_EXTENSION_CAP = 10_000
