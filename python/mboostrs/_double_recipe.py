"""Editable refit inputs for a distributional autofit result."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl

from mboostrs._refit import RefitSpec

if TYPE_CHECKING:
    from mboostrs.double_model import DoubleModel


@dataclass(frozen=True)
class DoubleModelRecipe:
    """Build a distributional fit from its training rows and chosen formulas.

    `mean` and `spread` are staged fit recipes. Their weights and the spread
    response are frozen at the final alternation. If a joint refit was
    selected, `joint` carries its full formulas, controls and prior weights.
    Use `dataclasses.replace` on the recipe or one of its fit specifications
    to edit a formula. Serialize the recipe with pickle to replay it in
    another process using the same training data and package versions.
    """

    target: str
    family: Any
    mean: RefitSpec
    spread: RefitSpec
    joint: RefitSpec | None
    spread_target: str
    spread_rows: tuple[int, ...]
    spread_response: np.ndarray
    training_hashes: np.ndarray
    metadata: dict[str, Any]

    def build(self, data: Any) -> DoubleModel:
        """Refit the edited recipe on the original training rows in order."""
        from mboostrs._double_search import JointFit, _joint_frame
        from mboostrs.double_model import DoubleModel
        from mboostrs.staged import _to_polars

        frame = _to_polars(data)
        if not np.array_equal(frame.hash_rows().to_numpy(), self.training_hashes):
            raise ValueError("This recipe uses the original training rows in their original order.")
        training = frame
        if type(self.family).__name__ == "LogNormalLSS":
            training = frame.with_columns(pl.col(self.target).cast(pl.Float64).log())
        mean = self.mean.build(data=training)
        spread_frame = frame[list(self.spread_rows)].drop(self.target).with_columns(
            pl.Series(self.spread_target, self.spread_response))
        spread = self.spread.build(data=spread_frame)
        result = DoubleModel(family=self.family, target=self.target, mean_model=mean, spread_model=spread,
                             rounds=self.metadata["rounds"], converged=self.metadata["converged"],
                             weighted=self.metadata["weighted"])
        result.family_selection = self.metadata["family_selection"]
        result.spread_evidence = self.metadata["spread_evidence"]
        result._df = self.metadata["df"]
        result.joint_refit = self.metadata["joint_refit"]
        result._spread_rows = self.spread_rows
        result._spread_response = self.spread_response
        result._spread_target = self.spread_target
        result._training_hashes = self.training_hashes
        if self.joint is not None:
            joint_frame = _joint_frame(result, frame, self.joint.formula)
            result._joint = JointFit(self.joint.build(data=joint_frame), self.joint)
        return result
