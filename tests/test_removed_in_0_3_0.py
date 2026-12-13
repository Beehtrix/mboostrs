"""Every public name that 0.3.0 removed says so, and names what to use instead.

`mb.report`, the function that read `mb.fit`'s trail, is not listed: the name
now finds the `mboostrs.report` module, which holds `ExecutionReport`.
"""

import pytest

import mboostrs as mb

REMOVED = [
    "autospec", "fit", "Fit", "reproduce", "DecisionTrail",
    "ReproductionResult", "open_search", "SearchSession", "SearchEvidence",
    "modeler_loop", "auto_policy", "OrderedCategoryWarning", "CostBudget",
    "Spent", "FitCache", "PairedTest", "PolicyResult", "ModelerResult",
    "SpecificationJudgment", "Transcript",
]


@pytest.mark.parametrize("name", REMOVED)
def test_a_removed_name_raises_with_its_replacement(name):
    assert name not in mb.__all__
    with pytest.raises(AttributeError, match=rf"mboostrs\.{name} was removed in 0\.3\.0\. \S"):
        getattr(mb, name)


def test_the_removal_table_lists_exactly_the_removed_names():
    assert sorted(mb._REMOVED_IN_0_3_0) == sorted(REMOVED)
