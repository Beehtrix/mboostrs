"""Names that 0.3.0 moved from the top level into mboostrs.agent, .causal and
.results: the old spelling still works for one release, with a FutureWarning
that names the new one."""

import warnings

import pytest

import mboostrs as mb
from mboostrs._compat import MOVED_IN_0_3_0

#: Names added to a submodule after the move, which never had a top-level
#: spelling to deprecate.
ADDED_AFTER_THE_MOVE = {
    "AttritionBounds": "causal",
    "BunchingResult": "causal",
    "CauseSpecificCox": "results",
    "CumulativeIncidence": "results",
    "DiDResult": "causal",
    "ITSResult": "causal",
    "MeasurementErrorResult": "causal",
    "RDResult": "causal",
    "SampleSelectionResult": "results",
    "SaturationEffects": "causal",
    "ScoreAudit": "results",
    "ShrunkEffects": "results",
    "SubgroupEffects": "causal",
    "TransportResult": "causal",
    "attrition_bounds": "causal",
    "bunching": "causal",
    "did": "causal",
    "its": "causal",
    "rd_effect": "causal",
    "regression_calibration": "causal",
    "saturation_effects": "causal",
    "subgroup_effects": "causal",
}


@pytest.mark.parametrize("name", sorted(MOVED_IN_0_3_0))
def test_old_name_warns_and_returns_the_moved_object(name):
    home = getattr(mb, MOVED_IN_0_3_0[name])
    assert name in home.__all__
    assert name not in mb.__all__
    with pytest.warns(FutureWarning, match=rf"mboostrs\.{name} is deprecated since mboostrs 0\.3\.0"):
        old = getattr(mb, name)
    assert old is getattr(home, name)


def test_the_warning_names_the_new_spelling_and_the_removal_release():
    with pytest.warns(FutureWarning) as caught:
        mb.CvRiskResult  # noqa: B018
    message = str(caught[0].message)
    assert "Write mboostrs.results.CvRiskResult." in message
    assert "removed in 0.4.0" in message


def test_from_import_warns_once_at_the_callers_line():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        from mboostrs import aipw  # noqa: F401
    moved = [w for w in caught if "mboostrs.aipw" in str(w.message)]
    assert len(moved) == 1
    assert moved[0].filename == __file__


def test_names_shared_with_a_submodule_still_give_the_function():
    # `mboostrs.api_card` and `mboostrs.effect_modifiers` are also module
    # names; the old top-level spelling must keep returning the function.
    with pytest.warns(FutureWarning):
        assert mb.api_card is mb.agent.api_card
    with pytest.warns(FutureWarning):
        assert mb.effect_modifiers is mb.causal.effect_modifiers
    assert callable(mb.agent.api_card) and callable(mb.causal.effect_modifiers)


def test_the_submodules_hold_exactly_the_moved_names():
    for home in ("agent", "causal", "results"):
        assert set(getattr(mb, home).__all__) == {
            name for name, module in {**MOVED_IN_0_3_0, **ADDED_AFTER_THE_MOVE}.items()
            if module == home}
        assert home in mb.__all__


def test_public_api_lists_every_name_once():
    api = mb._public_api()
    assert len(api) == len(mb.__all__) + len(MOVED_IN_0_3_0) + len(ADDED_AFTER_THE_MOVE)
    assert api["causal.aipw"] is mb.causal.aipw
