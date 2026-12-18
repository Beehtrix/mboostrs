"""#81: a factor ``by=`` term without its main term leaves the first level flat.

``bbs(x, by=f)`` codes each level of ``f`` after the first as a difference from
the first, so with no ``bbs(x)`` (or other main term over ``x``) the first
level's curve is fixed at zero. Every frontend that lowers a factor ``by=``
must say so at fit time, naming the reference level, and stay quiet when the
main term is there.
"""

import warnings

import numpy as np
import polars as pl
import pytest

import mboostrs as mb
from mboostrs.interactions import warn_factor_by_without_main


@pytest.fixture(scope="module")
def data():
    # The #81 reproduction: the same sine in both groups.
    rng = np.random.default_rng(42)
    n = 2000
    x1 = rng.uniform(-3, 3, n)
    group = rng.choice(["A", "B"], n)
    y = 10 + 2 * np.sin(1.5 * x1) + rng.normal(0, 1.5, n)
    return pl.DataFrame({"y": y, "x1": x1, "x2": rng.normal(size=n), "group": group})


GRID = pl.DataFrame({"x1": [-3.0, -1.5, 0.0, 1.5, 3.0] * 2,
                     "group": ["A"] * 5 + ["B"] * 5})

FITTERS = {
    "gam": lambda f, d: mb.gam(f, d),
    "gamlss": lambda f, d: mb.gamlss({"mu": f, "sigma": "y ~ 1"}, d,
                                     family=mb.GaussianLSS()),
    "gamboost": lambda f, d: mb.gamboost(f, d, control=mb.boost_control(100, 0.1)),
    "gamboostLSS": lambda f, d: mb.gamboostLSS({"mu": f, "sigma": "y ~ bols(x2)"}, d,
                                               families=mb.GaussianLSS(),
                                               control=mb.boost_control(100, 0.1)),
}


def _by_warnings(caught):
    return [w for w in caught if "difference from the first level" in str(w.message)]


def _fit(name, formula, data):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = FITTERS[name](formula, data)
    return fit, _by_warnings(caught)


def _mu(fit, name):
    if name in ("gamlss", "gamboostLSS"):
        return np.asarray(fit.predict(GRID, parameter="mu", type="response"), dtype=float)
    return np.asarray(fit.predict(GRID, type="response"), dtype=float)


@pytest.mark.parametrize("name", sorted(FITTERS))
def test_by_alone_warns_and_names_the_flat_level(data, name):
    fit, caught = _fit(name, "y ~ bbs(x1, by=group)", data)
    assert len(caught) == 1
    message = str(caught[0].message)
    assert "'A'" in message and "group == 'A'" in message
    assert "Add bbs(x1)" in message
    # The warning describes what the fit did: group A is flat, group B is not.
    mu = _mu(fit, name)
    assert np.ptp(mu[:5]) < 1e-9
    assert np.ptp(mu[5:]) > 1.0


@pytest.mark.parametrize("name", sorted(FITTERS))
def test_main_term_present_is_quiet(data, name):
    fit, caught = _fit(name, "y ~ bbs(x1) + bbs(x1, by=group)", data)
    assert caught == []
    assert np.ptp(_mu(fit, name)[:5]) > 1.0


def test_the_warning_points_at_the_callers_line(data):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        mb.gam("y ~ bbs(x1, by=group)", data)
    (warning,) = _by_warnings(caught)
    assert warning.filename == __file__


def test_reference_level_follows_the_coding_not_the_dtype_order(data):
    """An Enum whose declared order puts B first is still coded against the
    first level in sorted order, which is the level that comes out flat."""
    enum = data.with_columns(pl.col("group").cast(pl.Enum(["B", "A"])))
    fit, caught = _fit("gam", "y ~ bbs(x1, by=group)", enum)
    assert "group == 'A'" in str(caught[0].message)
    mu = np.asarray(fit.predict(GRID.with_columns(pl.col("group").cast(enum["group"].dtype)),
                                type="response"))
    assert np.ptp(mu[:5]) < 1e-9


@pytest.mark.parametrize("formula, expected", [
    ("y ~ bbs(x1, by=group)", ["bbs(x1, by=group)"]),
    ("y ~ bbs(x1, df=6, by=group)", ["bbs(x1, df=6, by=group)"]),
    ("y ~ bols(x1, by=group)", ["bols(x1, by=group)"]),
    # Any main term over the covariate gives the first level an effect.
    ("y ~ bols(x1) + bbs(x1, by=group)", []),
    ("y ~ bbs(x1) + bbs(x1, by=group)", []),
    # A main term over another covariate does not.
    ("y ~ bbs(x2) + bbs(x1, by=group)", ["bbs(x1, by=group)"]),
    # A numeric by= is a varying coefficient, not a difference coding.
    ("y ~ bbs(x1, by=x2)", []),
    # A factor covariate lowers to the cell design: no reference level.
    ("y ~ bols(group, by=group)", []),
    ("y ~ bbs(x1)", []),
])
def test_which_terms_are_flagged(data, formula, expected):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert warn_factor_by_without_main(formula, data) == expected


def _staged_warnings(first, second, data):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = mb.staged(data, "y", first, folds=3)
        model = model.boost(second, name="pairs", gate=None)
    return model, _by_warnings(caught)


def test_a_staged_fit_counts_a_main_term_from_an_earlier_stage(data):
    """Each stage is boosted on the earlier stages' fit, so the main term for a
    factor ``by=`` stage may be in an earlier stage."""
    _, caught = _staged_warnings("bbs(x1)", "bbs(x1, by=group)", data)
    assert caught == []


def test_a_staged_fit_warns_once_when_no_stage_has_the_main_term(data):
    _, caught = _staged_warnings("bbs(x2)", "bbs(x1, by=group)", data)
    assert len(caught) == 1
    assert "group == 'A'" in str(caught[0].message)
    assert caught[0].filename == __file__


def test_autofit_does_not_warn_about_formulas_it_wrote():
    """autofit writes its pair stage's ``bbs(x, by=f)`` terms itself, so a
    warning about one would point at nothing the caller wrote."""
    rng = np.random.default_rng(0)
    n = 240
    x1 = rng.uniform(-1.5, 1.5, n)
    grade = rng.choice(["a", "b", "c"], n)
    y = 0.7 * x1 + np.where(grade == "b", 0.8 * x1, 0.0) + rng.normal(0, 0.4, n)
    frame = pl.DataFrame({"x1": x1, "grade": grade, "y": y})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        mb.autofit(frame, "y", surrogate="none", folds=3, seed=0, max_mstop=300)
    assert _by_warnings(caught) == []


def test_the_earlier_terms_count_as_main_terms_and_are_not_checked(data):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert warn_factor_by_without_main("bbs(x1, by=group)", data,
                                           earlier="bbs(x1) + bols(group)") == []
        assert warn_factor_by_without_main("bbs(x2)", data,
                                           earlier="bbs(x1, by=group)") == []
        assert warn_factor_by_without_main("bbs(x1, by=group)", data,
                                           earlier="bbs(x2)") == ["bbs(x1, by=group)"]
