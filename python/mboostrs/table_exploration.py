"""Explore row structure and recurring associations before naming an outcome."""
from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import polars as pl


def _encode(frame):
    encoded, categorical = [], []
    for values in frame.iter_columns():
        dtype = values.dtype
        is_category = not (dtype.is_numeric() or dtype.is_temporal())
        if is_category:
            values = values.cast(pl.String).cast(pl.Categorical).to_physical()
        elif dtype.is_temporal():
            values = values.cast(pl.Int64)
        encoded.append(values.cast(pl.Float64).to_numpy())
        categorical.append(is_category)
    return np.asarray(encoded), categorical


def _data_quality(frame):
    try:
        from onceover import profile
    except ImportError:
        return None
    result = profile(frame, budget="quick", detectors=[
        "column_profile", "row_duplicates", "keys", "functional_dependencies",
        "duplicate_encodings", "missingness", "identities"])
    return json.loads(result.to_json())


def _kumo_predictability(frame, assignment, categorical, seed, surrogate):
    from onceover_kumo import KumoModel

    engines = {"regression": KumoModel() if isinstance(surrogate, str) else surrogate}
    records = []
    for column, is_category in zip(frame.columns, categorical, strict=True):
        started = time.perf_counter()
        if is_category:
            engine = "classification"
            if engine not in engines:
                engines[engine] = KumoModel(task="classification")
        else:
            engine = "regression"
        columns = [c for c in frame.columns if c != column]
        errors, references, rows = [], [], 0
        note = None
        for fold in range(5):
            train = frame.filter(pl.Series(assignment != fold)).drop_nulls(column)
            test = frame.filter(pl.Series(assignment == fold)).drop_nulls(column)
            if not train.height or not test.height or train[column].n_unique() < 2:
                continue
            try:
                if is_category:
                    scores = engines[engine].classify(
                        train.with_columns(pl.col(column).cast(pl.String)), test.select(columns),
                        target=column, features=columns, seed=seed + fold, num_estimators=1)
                    labels = [s.removeprefix("probability::") for s in scores.columns if s.startswith("probability::")]
                    probs = scores.select([f"probability::{label}" for label in labels]).to_numpy()
                    y = test[column].cast(pl.String).to_numpy()
                    predicted = np.asarray(labels)[probs.argmax(axis=1)]
                    major = train[column].cast(pl.String).mode().sort()[0]
                    errors.extend((predicted != y).astype(float))
                    references.extend((y != major).astype(float))
                else:
                    if frame[column].dtype.is_temporal():
                        train = train.with_columns(pl.col(column).cast(pl.Int64))
                        test = test.with_columns(pl.col(column).cast(pl.Int64))
                    scores = engines[engine].predict(train, test.select(columns), target=column, features=columns,
                                                     seed=seed + fold, num_estimators=1)
                    y = test[column].cast(pl.Float64).to_numpy()
                    predicted = scores["mean"].to_numpy()
                    errors.extend(((predicted - y) ** 2).tolist())
                    references.extend(((y - float(train[column].mean())) ** 2).tolist())
                rows += test.height
            except (TypeError, RuntimeError, ValueError, pl.exceptions.PolarsError) as exc:
                note = str(exc)
                break
        value = float(np.mean(errors)) if errors else None
        reference = float(np.mean(references)) if references else None
        records.append(dict(column=column, held_out_rows=rows,
                            metric="classification_error" if is_category else "mse", error=value,
                            skill=1 - value / reference if reference and value is not None and note is None else None,
                            seconds=round(time.perf_counter() - started, 3), note=note))
    return records


def explore_table(data: Any, *, seed: int = 0, surrogate: Any = "none",
                  min_correlation: float = .3) -> dict:
    """Audit keys, ordering, redundancy and replicated associations before choosing a target.

    Two independent halves must show the same sign and a material
    correlation. Group demeaning and adjustment for a third field can reveal
    alternative explanations. The predictability audit predicts each field
    from the remaining fields in held-out folds. A high score is a lead to
    investigate for leakage, shared measurement or a derived field.
    """
    from mboostrs._rust import explore_table_predictability, explore_table_structure
    from mboostrs.staged import _to_polars

    frame = _to_polars(data)
    encoded, categorical = _encode(frame)
    order = np.random.default_rng(seed).permutation(frame.height)
    half = np.empty(frame.height, dtype=int)
    half[order] = np.arange(frame.height) % 2
    assignment = np.empty(frame.height, dtype=int)
    assignment[order] = np.arange(frame.height) % 5
    result = json.loads(explore_table_structure(
        frame.columns, encoded.tolist(), categorical, half.tolist(), min_correlation))
    started = time.perf_counter()
    fits = explore_table_predictability(np.ascontiguousarray(encoded.T), [int(value) for value in categorical],
                                        assignment.tolist(), seed)
    result["predictability"] = [
        {"column": name, "held_out_rows": stats[0], "error": stats[1], "skill": stats[2],
         "metric": "classification_error" if is_category else "rmse"}
        if stats is not None else {"column": name, "held_out_rows": 0, "error": None, "skill": None}
        for name, is_category, stats in zip(frame.columns, categorical, fits, strict=True)
    ]
    result["predictability_seconds"] = round(time.perf_counter() - started, 3)
    result["data_quality"] = _data_quality(frame)
    result["partition"] = {"association_halves": half.tolist(), "predictability_folds": assignment.tolist()}
    if isinstance(surrogate, str) and surrogate not in ("none", "auto", "kumo"):
        raise ValueError("surrogate must be 'none', 'auto', 'kumo' or a Kumo predictor")
    if surrogate != "none":
        try:
            result["kumo_predictability"] = _kumo_predictability(frame, assignment, categorical, seed, surrogate)
        except (ImportError, OSError, RuntimeError) as exc:
            if surrogate != "auto":
                raise
            result["surrogate_note"] = str(exc)
    return result
