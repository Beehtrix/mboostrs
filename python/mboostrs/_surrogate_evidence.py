"""Read-only evidence from an optional Kumo specification."""
from __future__ import annotations

import importlib

_RECOVERABLE = (ImportError, OSError, RuntimeError, ValueError, ArithmeticError)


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
            model = importlib.import_module("onceover_kumo").KumoModel(task="regression")
            kwargs = {} if features is None else {"features": list(features)}
            return model.discover_dgp_spec(frame, target, seed=seed, **kwargs), "kumo", None
        except _RECOVERABLE as exc:
            if mode == "kumo":
                raise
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
