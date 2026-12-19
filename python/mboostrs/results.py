"""The objects that mboostrs functions and fitted models return.

Each class lives in the module of the function that returns it; this module
collects them in one place for type annotations and ``isinstance`` checks.
Nothing here needs to be constructed by hand.
"""

from __future__ import annotations

from mboostrs._model_api import StoppingBudget
from mboostrs._results import AicResult
from mboostrs._same_family import SameFamilyGap
from mboostrs.absorption import ScaleAbsorption
from mboostrs.capacity import CapacitySelection
from mboostrs.compare import CompareReport
from mboostrs.competing import CauseSpecificCox, CumulativeIncidence
from mboostrs.conformal import (
    AdaptiveConformalStream,
    ConformalInterval,
)
from mboostrs.cvrisk import (
    CvReport,
    CvRiskResult,
)
from mboostrs.declarations import DeclarationCheck
from mboostrs.discover import DiscoveryResult
from mboostrs.distribution_evaluation import DistributionEvaluationResult
from mboostrs.effects import (
    ALE1DResult,
    ContrastResult,
    ElasticityResult,
    MarginalEffectResult,
    PredictionProfileResult,
)
from mboostrs.equivalence import (
    EquivalenceSets,
    SelectionReport,
    SubstitutionSets,
)
from mboostrs.evaluation import EvaluationResult
from mboostrs.explore import (
    MstopTuning,
    Suggestion,
    TermReport,
)
from mboostrs.gamlss import (
    LssCvRiskResult,
    LssStabSelResult,
)
from mboostrs.insights import Finding
from mboostrs.interactions import LearnerDesign
from mboostrs.rearrange import RearrangedQuantiles
from mboostrs.reference_gap import ReferenceGapResult
from mboostrs.report import (
    ExecutionReport,
    PathRow,
)
from mboostrs.residual_checks import (
    InfluenceFinding,
    RevisionFinding,
    RevisionReport,
)
from mboostrs.sample_selection import SampleSelectionResult
from mboostrs.score_audit import ScoreAudit
from mboostrs.selection import (
    Deselection,
    EffectContrast,
    GamlssRefit,
    GamRefit,
    Probing,
)
from mboostrs.shrinkage import ShrunkEffects
from mboostrs.specification_curve import SpecificationCurve
from mboostrs.split_refit import SplitRefitResult
from mboostrs.stabsel import StabSelResult
from mboostrs.staged import (
    FamilySelectionEvidence,
    FittedStage,
)
from mboostrs.summary import (
    Summary,
    SummaryTable,
)
from mboostrs.survival_evaluation import SurvivalEvaluationResult
from mboostrs.terms import (
    ColumnKind,
    DiscontinuityHit,
    LabelEvidence,
    ScreenedPair,
)

__all__ = [
    "AdaptiveConformalStream",
    "AicResult",
    "ALE1DResult",
    "CapacitySelection",
    "CauseSpecificCox",
    "ColumnKind",
    "CompareReport",
    "ConformalInterval",
    "ContrastResult",
    "CvReport",
    "CumulativeIncidence",
    "CvRiskResult",
    "DeclarationCheck",
    "Deselection",
    "DiscontinuityHit",
    "DiscoveryResult",
    "DistributionEvaluationResult",
    "EffectContrast",
    "ElasticityResult",
    "EquivalenceSets",
    "EvaluationResult",
    "ExecutionReport",
    "FamilySelectionEvidence",
    "Finding",
    "FittedStage",
    "GamlssRefit",
    "GamRefit",
    "InfluenceFinding",
    "LabelEvidence",
    "LearnerDesign",
    "LssCvRiskResult",
    "LssStabSelResult",
    "MarginalEffectResult",
    "MstopTuning",
    "PathRow",
    "PredictionProfileResult",
    "Probing",
    "RearrangedQuantiles",
    "ReferenceGapResult",
    "RevisionFinding",
    "RevisionReport",
    "SameFamilyGap",
    "SampleSelectionResult",
    "ScaleAbsorption",
    "ScoreAudit",
    "ScreenedPair",
    "SelectionReport",
    "ShrunkEffects",
    "SpecificationCurve",
    "SplitRefitResult",
    "StabSelResult",
    "StoppingBudget",
    "SubstitutionSets",
    "Suggestion",
    "Summary",
    "SummaryTable",
    "SurvivalEvaluationResult",
    "TermReport",
]
