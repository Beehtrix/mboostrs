"""Read-only evidence from an optional Kumo specification."""
from __future__ import annotations

import contextlib
import importlib
import os
import warnings

_RECOVERABLE = (ImportError, OSError, RuntimeError, ValueError, ArithmeticError)


class SurrogateUnavailable(RuntimeError):
    """The Kumo route cannot run; ``reason`` states why, for the record."""

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


@contextlib.contextmanager
def _hub_offline():
    """Forbid Hub downloads while Kumo loads.

    ``surrogate="auto"`` is a default, so it must not fetch model weights
    unprompted: it uses Kumo only when the add-on is installed and its
    weights are already in the local cache. ``surrogate="kumo"`` is the
    explicit request and may download on first use.
    """
    previous = os.environ.get("HF_HUB_OFFLINE")
    os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = previous


def load_kumo_model(mode, task="regression"):
    """Load ``onceover_kumo.KumoModel`` for ``mode`` in {"auto", "kumo"}.

    Raises :class:`SurrogateUnavailable` with a recorded reason when the
    add-on is missing, and under ``"auto"`` also when its weights are not
    cached or the model cannot load. Under ``"kumo"`` a load failure other
    than a missing add-on propagates as itself, so a download or
    environment error is never reported as a missing install.
    """
    try:
        module = importlib.import_module("onceover_kumo")
    except ImportError as exc:
        raise SurrogateUnavailable("onceover_kumo is not installed") from exc
    if mode == "kumo":
        return module.KumoModel(task=task)
    try:
        with _hub_offline():
            return module.KumoModel(task=task)
    except Exception as exc:
        if type(exc).__name__ == "LocalEntryNotFoundError":
            reason = ("onceover_kumo is installed but its model weights are not "
                      "downloaded; pass surrogate='kumo' once to fetch them")
        else:
            reason = f"onceover_kumo could not load its model ({type(exc).__name__}: {exc})"
        raise SurrogateUnavailable(reason) from exc


def find_surrogate_spec(surrogate, frame, target, seed, *, features=None):
    if isinstance(surrogate, str):
        mode = surrogate.strip().lower()
        if mode == "none":
            return None, "none", None
        if mode not in ("auto", "kumo"):
            raise ValueError("surrogate must be 'none', 'auto', 'kumo', a Kumo model or a DgpSpec")
        if features is not None and not features:
            raise ValueError("Kumo needs at least one candidate predictor")
        try:
            if frame.width - 1 > 500 and (features is None or len(features) > 500):
                raise ValueError("Kumo accepts at most 500 candidate predictors")
            model = load_kumo_model(mode)
            kwargs = {} if features is None else {"features": list(features)}
            return model.discover_dgp_spec(frame, target, seed=seed, **kwargs), "kumo", None
        except SurrogateUnavailable as exc:
            if mode == "kumo":
                raise ImportError(
                    "surrogate='kumo' requires `onceover_kumo` to be installed."
                ) from exc
            warnings.warn(
                f"surrogate='auto': Kumo not used: {exc.reason}; "
                "pass surrogate='kumo' to raise the error.",
                RuntimeWarning, stacklevel=3)
            return None, "none", exc.reason
        except _RECOVERABLE as exc:
            if mode == "kumo":
                raise
            warnings.warn(
                f"surrogate='auto': Kumo not used: the Kumo route failed "
                f"({type(exc).__name__}: {exc}); pass surrogate='kumo' to raise the error.",
                RuntimeWarning, stacklevel=3)
            return None, "none", str(exc)
    if hasattr(surrogate, "discover_dgp_spec"):
        kwargs = {} if features is None else {"features": list(features)}
        return surrogate.discover_dgp_spec(frame, target, seed=seed, **kwargs), "kumo", None
    if hasattr(surrogate, "to_mboostrs_formula") or hasattr(surrogate, "to_dict"):
        if getattr(surrogate, "target", target) != target:
            raise ValueError(f"the supplied specification must name target {target!r}")
        return surrogate, "precomputed", None
    raise ValueError("surrogate must be 'none', 'auto', 'kumo', a Kumo model or a DgpSpec")


def describe_surrogate(spec, mean_effects, interactions, *, family=None, spread_drivers=()):
    """Compare Kumo's shortlist with the columns and pairs discover adopted."""
    if hasattr(spec, "to_dict"):
        raw = spec.to_dict()
    else:
        raw = {name: getattr(spec, name, None) for name in
               ("features", "interactions", "fidelity", "distribution", "selected_features")}
    features = raw.get("features")
    features = features.to_dicts() if hasattr(features, "to_dicts") else features or []
    pairs = raw.get("interactions")
    pairs = pairs.to_dicts() if hasattr(pairs, "to_dicts") else pairs or []
    selected = set(raw.get("selected_features") or ())
    if not selected:
        selected = {r["feature"] for r in features}
    ours = {var: term for term in mean_effects for var in term["variables"]}
    expert_pairs = {tuple(sorted((p["var1"], p["var2"]))): p for p in pairs}
    own_pairs = {tuple(sorted(p["variables"])): p for p in interactions}
    distribution = raw.get("distribution") or {}
    return {"features": features, "interactions": pairs, "distribution": distribution,
            "fidelity": raw.get("fidelity") or {}, "spread_drivers": list(spread_drivers),
            "main_comparison": [{"variable": name, "kumo": name in selected,
                                 "mboostrs": ours.get(name)}
                                for name in sorted(selected | set(ours))],
            "pair_comparison": [{"variables": list(pair), "kumo": expert_pairs.get(pair),
                                 "mboostrs": own_pairs.get(pair)}
                                for pair in sorted(expert_pairs.keys() | own_pairs.keys())],
            "family_comparison": {"kumo": distribution.get("recommended_family"), "mboostrs": family}}
