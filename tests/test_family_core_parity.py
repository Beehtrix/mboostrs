"""The family constructors and the core family parser accept the same values.

Each parametric constructor checks its arguments itself, so the error names
the argument the caller wrote. The core parser (``FamilyConfig::parse``)
checks the same values again when a family reaches the engine, which is also
how a family read back from a saved model is checked. The constructors do not
call the parser themselves; these tests pin the two to the same accepted
ranges instead, so neither can drift looser or stricter than the other.
"""
import math

import pytest

import mboostrs as mb
from mboostrs._rust import _check_family as check_family
from mboostrs.families import _family_params, _family_rust_name

CANDIDATES = [-1.0, 0.0, 1e-9, 0.1, 0.5, 0.9, 1.0 - 1e-9, 1.0, 2.0, 2.5, 3.0, 4.0, 50.0,
              math.inf, -math.inf, math.nan]

CASES = [
    # (constructor, keyword, binding name, binding key)
    (mb.Quantile, "tau", "quantreg", "tau"),
    (mb.Quantile, "qoffset", "quantreg", "qoffset"),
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


# `response_scale` is sent encoded: absent for "none", 0 for "auto", the
# number otherwise. A typed 0 is not "auto", so it is left out of the numbers
# and the two strings are checked through the encoding instead.
SCALE_CANDIDATES = [v for v in CANDIDATES if v != 0.0] + ["auto", "none", None]


@pytest.mark.parametrize(("constructor", "name"), [(mb.Laplace, "laplace"),
                                                   (mb.Quantile, "quantreg")],
                         ids=["laplace", "quantreg"])
def test_response_scale_is_accepted_by_both_or_neither(constructor, name):
    from mboostrs.families import _response_scale_param

    for value in SCALE_CANDIDATES:
        python = _python_accepts(constructor, "response_scale", value)
        encoded = value if isinstance(value, str) or value is None else float(value)
        if isinstance(encoded, str) or encoded is None:
            params = _response_scale_param("none" if encoded is None else encoded)
        else:
            params = {"response_scale": encoded}
        core = _core_accepts(name, params)
        assert python == core, (
            f"{constructor.__name__}(response_scale={value!r}): constructor "
            f"{'accepts' if python else 'rejects'}, core parser "
            f"{'accepts' if core else 'rejects'}")


@pytest.mark.parametrize("value", [-1.0, math.nan, math.inf, -math.inf])
def test_core_parser_rejects_a_bad_response_scale(value):
    with pytest.raises(ValueError, match="laplace: response_scale must be"):
        check_family("laplace", {"response_scale": value})


@pytest.mark.parametrize(("name", "params", "message"), [
    ("quantreg", {"taau": 0.3}, "quantreg: unknown parameter taau; it takes tau, qoffset, "
                                "response_scale"),
    ("gaussian", {"delta": 1.0}, "gaussian: unknown parameter delta; it takes no parameters"),
])
def test_core_parser_rejects_a_key_the_family_does_not_read(name, params, message):
    with pytest.raises(ValueError, match="^" + message.replace("(", r"\(") + "$"):
        check_family(name, params)
