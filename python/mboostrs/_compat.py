"""The schedule that says when each transitional form goes.

A shim with no removal date is not a migration, it is a second API. Every
entry in :data:`DEPRECATIONS` names the release that introduced it and the
release that removes it, and :func:`warn_deprecated` puts both in the message
the caller sees, so "when does this stop working?" is answered where the
warning is read rather than in a changelog the caller has to go find.

The warnings are ``FutureWarning``, not ``DeprecationWarning``: Python hides
``DeprecationWarning`` outside ``__main__``, and the callers here are library
users writing analysis code, who should be told the first time rather than
after they upgrade and the call disappears.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

__all__ = ["DEPRECATIONS", "MOVED_IN_0_3_0", "Deprecation", "warn_deprecated"]


@dataclass(frozen=True)
class Deprecation:
    """One transitional form, and when it stops working."""

    #: What the caller wrote, e.g. ``"fit.control()"``.
    old: str
    #: What to write instead, e.g. ``"fit.control"``.
    new: str
    #: Why the two forms existed, in one clause.
    reason: str
    #: Release that introduced the shim.
    since: str
    #: Release that removes it.
    removed_in: str

    def message(self) -> str:
        return (
            f"{self.old} is deprecated since mboostrs {self.since} and will be "
            f"removed in {self.removed_in}. Write {self.new}. {self.reason}"
        )


#: Top-level names that 0.3.0 moved into a submodule, and the submodule.
#: ``mboostrs.__getattr__`` still answers the old name, with a warning.
MOVED_IN_0_3_0: dict[str, str] = {
    **dict.fromkeys((
        "AdaptiveConformalStream", "AicResult", "ALE1DResult", "CapacitySelection",
        "ColumnKind", "CompareReport", "ConformalInterval", "ContrastResult",
        "CvReport", "CvRiskResult", "DeclarationCheck", "Deselection",
        "DiscontinuityHit", "DiscoveryResult", "DistributionEvaluationResult",
        "EffectContrast", "ElasticityResult", "EquivalenceSets", "EvaluationResult",
        "ExecutionReport", "FamilySelectionEvidence", "Finding", "FittedStage",
        "GamlssRefit", "GamRefit", "InfluenceFinding", "LabelEvidence",
        "LearnerDesign", "LssCvRiskResult", "LssStabSelResult",
        "MarginalEffectResult", "MstopTuning", "PathRow", "PredictionProfileResult",
        "Probing", "RearrangedQuantiles", "ReferenceGapResult", "RevisionFinding",
        "RevisionReport", "SameFamilyGap", "ScaleAbsorption", "ScreenedPair",
        "SelectionReport", "SpecificationCurve", "SplitRefitResult",
        "StabSelResult", "StoppingBudget", "SubstitutionSets", "Suggestion",
        "Summary", "SummaryTable", "SurvivalEvaluationResult", "TermReport",
    ), "results"),
    **dict.fromkeys((
        "aipw", "AIPWResult", "BLPProjection", "causal_trap_report", "CausalSpec",
        "ci_test", "CITest", "confounding_benchmark", "confounding_sensitivity",
        "effect_model", "effect_modifiers", "EffectModel", "EffectModifiers",
        "iv_effect", "IVResult", "negative_control", "NegativeControlResult",
        "overlap_report", "OverlapRanking", "OverlapReport", "rank_by_effect",
        "TrapFinding", "TrapReport",
    ), "causal"),
    **dict.fromkeys((
        "agent_guide", "api_card", "Assumption", "AssumptionLedger", "CausalDraft",
        "elicit_causal_spec", "install_skill", "llm_describe",
        "llm_explain_prompt", "LLMJudge",
    ), "agent"),
}

_WHY_MOVED = {
    "results": "The classes that functions return moved to mboostrs.results.",
    "causal": "Causal estimation moved to mboostrs.causal.",
    "agent": "Helpers for AI agents moved to mboostrs.agent.",
}

#: The 0.3.0 accessor call forms (``fit.control()``, ``fit.offset()``,
#: ``fit.selected(...)``) were removed; what is left are the moved names.
DEPRECATIONS: dict[str, Deprecation] = {
    f"mboostrs.{name}": Deprecation(
        old=f"mboostrs.{name}",
        new=f"mboostrs.{home}.{name}",
        reason=_WHY_MOVED[home],
        since="0.3.0",
        removed_in="0.4.0",
    )
    for name, home in MOVED_IN_0_3_0.items()
}


def warn_deprecated(key: str, stacklevel: int = 3) -> None:
    """Emit the ``FutureWarning`` registered under ``key``."""
    warnings.warn(DEPRECATIONS[key].message(), FutureWarning,
                  stacklevel=stacklevel)
