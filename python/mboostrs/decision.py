"""Asymmetric-cost decisions from fitted predictive distributions (#204).

Computes the exact critical fractile ``q* = underage_cost / (underage_cost + overage_cost)``,
the per-row optimal commitment quantity, expected asymmetric loss at the optimal
quantity versus the predictive mean and median, and optional empirical subgroup
exceedance diagnostics so heteroscedastic or tail miscalibration cannot hide
behind a single pooled average.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from statistics import NormalDist
from typing import Any

import numpy as np
import polars as pl

from mboostrs.staged import _to_polars

_SQRT2 = math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_STD_NORMAL = NormalDist()


def _as_1d(arr: Any, name: str) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float64)
    if out.ndim != 1:
        raise ValueError(f"{name} must be 1-dimensional; got shape {out.shape}")
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must contain only finite values")
    return out


def _asymmetric_loss(actual: np.ndarray, commit: np.ndarray, c_u: float, c_o: float) -> np.ndarray:
    diff = actual - commit
    return np.where(diff > 0.0, c_u * diff, c_o * (-diff))


def _gaussian_expected_loss(
    mean: np.ndarray, std: np.ndarray, commit: np.ndarray, c_u: float, c_o: float
) -> np.ndarray:
    safe_std = np.maximum(std, 1e-12)
    z = (commit - mean) / safe_std
    phi = np.exp(-0.5 * z * z) * _INV_SQRT_2PI
    cdf = np.fromiter(
        (0.5 * (1.0 + math.erf(float(v) / _SQRT2)) for v in z),
        dtype=np.float64,
        count=z.size,
    )
    e_over = (commit - mean) * cdf + safe_std * phi
    e_under = (mean - commit) * (1.0 - cdf) + safe_std * phi
    return np.where(std <= 0.0, _asymmetric_loss(mean, commit, c_u, c_o), c_o * e_over + c_u * e_under)


def _eval_family_quantiles(
    source: Any, newdata: Any, probs: np.ndarray, *, unseen_levels: str | None = None
) -> np.ndarray:
    """Return quantile matrix of shape ``(len(probs), n_rows)`` from DoubleModel or LSSModel."""
    if hasattr(source, "params") and hasattr(source, "family") and hasattr(source.family, "quantile"):
        params = source.params(newdata)
        return np.asarray(source.family.quantile(probs[:, None], params), dtype=np.float64)
    fam = getattr(source, "_family", None)
    if fam is not None and hasattr(fam, "quantile") and hasattr(source, "predict_parameters"):
        kwargs = {"unseen_levels": unseen_levels} if unseen_levels is not None else {}
        params = source.predict_parameters(newdata, **kwargs)
        return np.asarray(fam.quantile(probs[:, None], params), dtype=np.float64)
    if hasattr(source, "family") and hasattr(source.family, "quantile") and hasattr(source, "predict"):
        params = source.predict(newdata, type="response")
        if not isinstance(params, Mapping):
            raise TypeError(
                "Expected model.predict(newdata, type='response') to return a parameter mapping."
            )
        return np.asarray(source.family.quantile(probs[:, None], params), dtype=np.float64)
    raise TypeError(
        "Unsupported distribution source; pass a DoubleModel, LSSModel, "
        "Mapping[float, array], (mean, std) tuple, or DataFrame with 'mean' and 'std' columns."
    )


@dataclass
class DecisionReport:
    """Result of :func:`decision_from_distribution`."""

    underage_cost: float
    overage_cost: float
    critical_fractile: float
    quantity: np.ndarray
    mean: np.ndarray
    median: np.ndarray
    expected_loss: np.ndarray
    expected_loss_at_mean: np.ndarray
    expected_loss_at_median: np.ndarray
    unit: str | None = None
    source_kind: str = "distribution"
    realized_loss: np.ndarray | None = None
    realized_loss_at_mean: np.ndarray | None = None
    realized_exceedance_rate: float | None = None
    subgroup_summary: pl.DataFrame | None = None
    warnings: tuple[str, ...] = ()

    def to_frame(self, output: str = "auto") -> Any:
        """Per-row decision table; ``output`` is ``"auto"`` (the default,
        polars when available), ``"polars"``, ``"pandas"``, or ``"records"``,
        matching the other result classes."""
        from mboostrs._output import output_frame

        cols: dict[str, np.ndarray] = {
            "mean": self.mean,
            "median": self.median,
            "optimal_quantity": self.quantity,
            "expected_loss": self.expected_loss,
            "expected_loss_at_mean": self.expected_loss_at_mean,
            "expected_loss_at_median": self.expected_loss_at_median,
            "savings_vs_mean": self.expected_loss_at_mean - self.expected_loss,
        }
        if self.realized_loss is not None:
            cols["realized_loss"] = self.realized_loss
        if self.realized_loss_at_mean is not None:
            cols["realized_loss_at_mean"] = self.realized_loss_at_mean
        records = [
            {name: float(values[i]) for name, values in cols.items()}
            for i in range(self.quantity.size)
        ]
        return output_frame(records, output, columns=tuple(cols))

    def digest(self) -> str:
        u = f" {self.unit}" if self.unit else ""
        c_u, c_o, q = self.underage_cost, self.overage_cost, self.critical_fractile
        target_exc = 1.0 - q
        lines = [
            f"DecisionReport ({self.source_kind}, n={self.quantity.size})",
            f"  critical fractile: c_u / (c_u + c_o) = {c_u:g} / ({c_u:g} + {c_o:g}) = {q:.4f} "
            f"(target exceedance {target_exc:.4f})",
            f"  mean optimal quantity: {float(np.mean(self.quantity)):.3f}{u} "
            f"vs mean forecast: {float(np.mean(self.mean)):.3f}{u} "
            f"(median: {float(np.mean(self.median)):.3f}{u}) — do not substitute mean for optimal quantity",
            f"  expected loss per row: optimal {float(np.mean(self.expected_loss)):.4f} | "
            f"at mean {float(np.mean(self.expected_loss_at_mean)):.4f} | "
            f"at median {float(np.mean(self.expected_loss_at_median)):.4f} "
            f"(savings vs mean: {float(np.mean(self.expected_loss_at_mean - self.expected_loss)):.4f}/row)",
        ]
        if (
            self.realized_loss is not None
            and self.realized_loss_at_mean is not None
            and self.realized_exceedance_rate is not None
        ):
            lines.append(
                f"  realized loss per row: optimal {float(np.mean(self.realized_loss)):.4f} | "
                f"at mean {float(np.mean(self.realized_loss_at_mean)):.4f} | "
                f"exceedance {self.realized_exceedance_rate:.4f} (target {target_exc:.4f})"
            )
        for msg in self.warnings:
            lines.append(f"  WARNING: {msg}")
        return "\n".join(lines)


def _subgroup_diagnostics(
    actual: np.ndarray,
    commit: np.ndarray,
    loss: np.ndarray,
    groups: Sequence[Any],
    target_exc: float,
    tol: float = 0.08,
) -> tuple[pl.DataFrame, list[str]]:
    g_arr = np.asarray(groups, dtype=object)
    if g_arr.shape[0] != actual.shape[0]:
        raise ValueError(f"groups length ({g_arr.shape[0]}) must match rows ({actual.shape[0]})")
    rows = []
    warns = []
    seen = sorted({str(g) for g in g_arr})
    g_str = np.array([str(g) for g in g_arr])
    for name in seen:
        mask = g_str == name
        n_g = int(mask.sum())
        exc = float(np.mean(actual[mask] > commit[mask]))
        mean_l = float(np.mean(loss[mask]))
        gap = exc - target_exc
        flagged = n_g >= 20 and abs(gap) > tol
        rows.append({
            "group": name,
            "n": n_g,
            "exceedance_rate": exc,
            "target_exceedance": target_exc,
            "exceedance_gap": gap,
            "mean_realized_loss": mean_l,
            "miscalibrated": flagged,
        })
        if flagged:
            warns.append(
                f"subgroup {name!r} (n={n_g}) exceedance {exc:.3f} vs target {target_exc:.3f} "
                f"(gap {gap:+.3f})"
            )
    return pl.DataFrame(rows), warns


def decision_from_distribution(
    source: Any,
    newdata: Any = None,
    *,
    underage_cost: float,
    overage_cost: float,
    actual: Any = None,
    groups: Any = None,
    unit: str | None = None,
    n_quad: int = 199,
    exceedance_alert_tol: float = 0.08,
    unseen_levels: str | None = None,
) -> DecisionReport:
    """Compute optimal asymmetric-loss commitments from a predictive distribution.

    The cost-minimizing commitment under linear underage cost ``c_u`` per unit
    of ``max(0, actual - commit)`` and overage cost ``c_o`` per unit of
    ``max(0, commit - actual)`` is the ``q* = c_u / (c_u + c_o)`` predictive
    quantile.

    Supported ``source`` types:
    - Fitted ``DoubleModel`` or ``LSSModel`` (pass ``newdata``).
    - Mapping ``{prob: array_like}`` of predicted quantiles spanning ``q*`` and ``0.5``.
    - Tuple ``(mean, std)`` for a Gaussian predictive distribution.
    - Polars/pandas DataFrame containing ``mean`` and ``std`` columns (such as
      ``StagedBoostModel.predict_uncertainty`` output).

    A quantile mapping must bracket both ``q*`` and ``0.5``: outside the
    supplied range the optimal quantity and the median would be clamped to
    the nearest supplied quantile rather than interpolated, so such a map
    raises ``ValueError`` instead of reporting a clamped value under either
    name. ``groups=`` requires ``actual=`` — subgroup exceedance diagnostics
    compare realized outcomes against the optimal quantity — and passing
    ``groups=`` alone raises ``ValueError`` rather than being ignored.
    """
    c_u = float(underage_cost)
    c_o = float(overage_cost)
    if not (np.isfinite(c_u) and c_u > 0.0):
        raise ValueError(f"underage_cost must be finite and > 0, got {underage_cost!r}")
    if not (np.isfinite(c_o) and c_o > 0.0):
        raise ValueError(f"overage_cost must be finite and > 0, got {overage_cost!r}")
    if n_quad < 25:
        raise ValueError(f"n_quad must be >= 25, got {n_quad!r}")
    if groups is not None and actual is None:
        raise ValueError(
            "groups= requires actual=: subgroup exceedance diagnostics compare "
            "realized outcomes against the optimal quantity, so pass actual= "
            "alongside groups= or drop groups=."
        )

    q_star = c_u / (c_u + c_o)
    target_exc = 1.0 - q_star
    warns: list[str] = []

    if isinstance(source, tuple) and len(source) == 2:
        mean = _as_1d(source[0], "mean")
        std = _as_1d(source[1], "std")
        if mean.shape != std.shape:
            raise ValueError("mean and std must have the same length")
        if np.any(std < 0.0):
            raise ValueError("std must be non-negative")
        median = mean.copy()
        qty = mean + std * _STD_NORMAL.inv_cdf(q_star)
        el_opt = _gaussian_expected_loss(mean, std, qty, c_u, c_o)
        el_mean = _gaussian_expected_loss(mean, std, mean, c_u, c_o)
        el_med = el_mean.copy()
        source_kind = "gaussian(mean, std)"
    elif isinstance(source, Mapping):
        if not source:
            raise ValueError("quantile mapping cannot be empty")
        ps = np.array(sorted(float(k) for k in source.keys()), dtype=np.float64)
        if not np.all((0.0 < ps) & (ps < 1.0)):
            raise ValueError("quantile probabilities must be strictly in (0, 1)")
        if q_star < ps[0] or q_star > ps[-1]:
            raise ValueError(
                f"critical fractile q*={q_star:.4f} lies outside supplied quantile range "
                f"[{ps[0]:.4f}, {ps[-1]:.4f}]; include bounding quantiles to avoid extrapolation."
            )
        if ps[0] > 0.5 or ps[-1] < 0.5:
            raise ValueError(
                f"quantile map [{ps[0]:.4f}, {ps[-1]:.4f}] does not cover the median "
                "(0.5); include quantiles bracketing 0.5 so the reported median is "
                "interpolated, not clamped to the nearest supplied quantile."
            )
        rows_q = np.vstack([_as_1d(source[k], f"quantile[{k}]") for k in sorted(source.keys(), key=float)])
        n_rows = rows_q.shape[1]
        # Piecewise-linear quantile function interpolation (monotone-sorted per row).
        rows_q = np.sort(rows_q, axis=0)
        qty = np.array([np.interp(q_star, ps, rows_q[:, i]) for i in range(n_rows)], dtype=np.float64)
        median = np.array([np.interp(0.5, ps, rows_q[:, i]) for i in range(n_rows)], dtype=np.float64)
        # Midpoint Riemann quadrature over the supplied quantile span.
        if ps[0] > 0.005 or ps[-1] < 0.995:
            warns.append(
                f"quantile map covers [{ps[0]:.3f}, {ps[-1]:.3f}]; expected loss omits "
                f"tail mass outside that range (especially important for skewed/heavy tails)."
            )
        grid_p = np.linspace(float(ps[0]), float(ps[-1]), n_quad)
        grid_y = np.vstack([np.interp(grid_p, ps, rows_q[:, i]) for i in range(n_rows)]).T
        mean = np.mean(grid_y, axis=0)
        el_opt = np.mean(_asymmetric_loss(grid_y, qty[None, :], c_u, c_o), axis=0)
        el_mean = np.mean(_asymmetric_loss(grid_y, mean[None, :], c_u, c_o), axis=0)
        el_med = np.mean(_asymmetric_loss(grid_y, median[None, :], c_u, c_o), axis=0)
        source_kind = f"quantile_map({len(ps)} levels)"
    elif hasattr(source, "columns") and "mean" in source.columns and "std" in source.columns:
        df = _to_polars(source)
        mean = _as_1d(df["mean"].to_numpy(), "mean")
        std = _as_1d(df["std"].to_numpy(), "std")
        if np.any(std < 0.0):
            raise ValueError("std must be non-negative")
        median = mean.copy()
        qty = mean + std * _STD_NORMAL.inv_cdf(q_star)
        el_opt = _gaussian_expected_loss(mean, std, qty, c_u, c_o)
        el_mean = _gaussian_expected_loss(mean, std, mean, c_u, c_o)
        el_med = el_mean.copy()
        source_kind = "uncertainty_frame(gaussian)"
    else:
        if newdata is None:
            raise ValueError("newdata is required when source is a fitted model.")
        probs = (np.arange(n_quad, dtype=np.float64) + 0.5) / float(n_quad)
        q_draws = _eval_family_quantiles(source, newdata, probs, unseen_levels=unseen_levels)
        if q_draws.ndim != 2 or q_draws.shape[0] != n_quad:
            raise ValueError(
                f"Expected quantile matrix ({n_quad}, n_rows); got {q_draws.shape}"
            )
        special = _eval_family_quantiles(
            source, newdata, np.array([0.5, q_star], dtype=np.float64), unseen_levels=unseen_levels
        )
        median = np.asarray(special[0], dtype=np.float64)
        qty = np.asarray(special[1], dtype=np.float64)
        mean = np.mean(q_draws, axis=0)
        el_opt = np.mean(_asymmetric_loss(q_draws, qty[None, :], c_u, c_o), axis=0)
        el_mean = np.mean(_asymmetric_loss(q_draws, mean[None, :], c_u, c_o), axis=0)
        el_med = np.mean(_asymmetric_loss(q_draws, median[None, :], c_u, c_o), axis=0)
        source_kind = f"{type(source).__name__}"

    realized_loss = None
    realized_loss_at_mean = None
    realized_exc = None
    subgroup_df = None
    if actual is not None:
        y = _as_1d(actual, "actual")
        if y.shape != qty.shape:
            raise ValueError(f"actual length ({y.shape[0]}) must match predictions ({qty.shape[0]})")
        realized_loss = _asymmetric_loss(y, qty, c_u, c_o)
        realized_loss_at_mean = _asymmetric_loss(y, mean, c_u, c_o)
        realized_exc = float(np.mean(y > qty))
        if y.size >= 30 and abs(realized_exc - target_exc) > exceedance_alert_tol:
            warns.append(
                f"overall exceedance {realized_exc:.3f} deviates from target {target_exc:.3f} "
                f"by {realized_exc - target_exc:+.3f}"
            )
        if groups is not None:
            subgroup_df, sg_warns = _subgroup_diagnostics(
                y, qty, realized_loss, groups, target_exc, tol=exceedance_alert_tol
            )
            warns.extend(sg_warns)

    return DecisionReport(
        underage_cost=c_u,
        overage_cost=c_o,
        critical_fractile=q_star,
        quantity=qty,
        mean=mean,
        median=median,
        expected_loss=el_opt,
        expected_loss_at_mean=el_mean,
        expected_loss_at_median=el_med,
        unit=unit,
        source_kind=source_kind,
        realized_loss=realized_loss,
        realized_loss_at_mean=realized_loss_at_mean,
        realized_exceedance_rate=realized_exc,
        subgroup_summary=subgroup_df,
        warnings=tuple(warns),
    )
