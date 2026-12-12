"""The family constructors and the core family parser accept the same values.

Each parametric constructor checks its arguments itself, so the error names
the argument the caller wrote, and then passes what the binding will receive
through the core parser (``FamilyConfig::parse``), which is also what checks a
family read back from a saved model. These tests pin the two to the same
accepted ranges, so neither can drift looser or stricter than the other.
"""
import math

import pytest

import mboostrs as mb
from mboostrs._rust import check_family
from mboostrs.families import _family_params, _family_rust_name

CANDIDATES = [-1.0, 0.0, 1e-9, 0.1, 0.5, 0.9, 1.0 - 1e-9, 1.0, 2.0, 2.5, 3.0, 4.0, 50.0,
              math.inf, -math.inf, math.nan]

CASES = [
    # (constructor, keyword, binding name, binding key)
    (mb.Quantile, "tau", "quantreg", "tau"),
    (mb.Expectile, "tau", "expectreg", "tau"),
    (mb.Huber, "delta", "huber", "delta"),
    (mb.HingeLoss, "alpha_cost", "hingeloss", "alpha_cost"),
    (mb.Cindex, "sigma", "cindex", "sigma"),
    (mb.PropOdds, "n_levels", "propodds", "n_levels"),
    (mb.Multinomial, "n_classes", "multinomial", "n_classes"),
]


def _core_accepts(name, params):
    try:
        check_family(name, params)
    except ValueError:
        return False
    return True


def _python_accepts(constructor, keyword, value):
    if keyword in ("n_levels", "n_classes") and math.isfinite(value) and value == int(value):
        value = int(value)
    try:
        constructor(**{keyword: value})
    except (ValueError, TypeError):
        return False
    return True


@pytest.mark.parametrize(("constructor", "keyword", "name", "key"), CASES,
                         ids=[case[2] for case in CASES])
def test_constructor_and_core_parser_accept_the_same_values(constructor, keyword, name, key):
    for value in CANDIDATES:
        python = _python_accepts(constructor, keyword, value)
        core = _core_accepts(name, {key: value})
        assert python == core, (
            f"{constructor.__name__}({keyword}={value!r}): constructor "
            f"{'accepts' if python else 'rejects'}, core parser "
            f"{'accepts' if core else 'rejects'}")


@pytest.mark.parametrize("family", [
    mb.Gaussian(), mb.Binomial(), mb.Poisson(), mb.Laplace(), mb.Laplace(response_scale=None),
    mb.Laplace(response_scale=2.0), mb.GammaReg(), mb.GaussReg(), mb.AdaExp(), mb.Quantile(0.9),
    mb.Quantile(0.9, qoffset=0.5), mb.Expectile(0.2), mb.Huber(), mb.Huber(1.5), mb.NBinomial(),
    mb.Hurdle(), mb.PropOdds(), mb.PropOdds(4), mb.CoxPH(), mb.Weibull(), mb.Loglog(),
    mb.Lognormal(), mb.HingeLoss(0.3), mb.Multinomial(), mb.Multinomial(4), mb.AUC(), mb.Gehan(),
    mb.Cindex(0.2),
], ids=repr)
def test_every_family_the_package_builds_parses_in_core(family):
    check_family(_family_rust_name(family), _family_params(family))


def test_core_parser_rejects_an_unknown_family_by_name():
    with pytest.raises(ValueError, match=r"^unknown family: zipolss\. Families are compiled"):
        check_family("zipolss", {})


def test_constructor_message_names_the_argument_not_the_binding():
    with pytest.raises(ValueError, match=r"^tau must be in \(0, 1\), got 1\.5$"):
        mb.Quantile(tau=1.5)
    with pytest.raises(ValueError, match=r"^n_classes must be at least 3, got 2$"):
        mb.Multinomial(n_classes=2)
