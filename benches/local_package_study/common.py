"""Data adapter and fixed development folds shared by the two package sets."""
from pathlib import Path
import json

import numpy as np
from sklearn.model_selection import KFold

DESCRIPTIONS = {
    "a": "first numeric measurement", "b": "second numeric measurement", "c": "a separate reading",
    "g": "integer code from the intake system", "t": "acquisition sequence", "p": "recorded rate",
    "w": "exposure used when collecting the rate", "j": "audit reading", "k": "quality-control reading",
    "z": "ambient reading", "v": "instrument reading",
}
ELIGIBLE = ["a", "b", "c", "g", "t", "k", "z", "v"]


def names():
    dictionary = json.loads(Path("dictionary.json").read_text())
    roles = {value: key for key, value in dictionary.items()}
    return {roles[description]: symbol for symbol, description in DESCRIPTIONS.items()}


def case_id():
    return "case-" + {"f5": "1", "f11": "2", "f6": "3"}[next(key for key, val in names().items() if val == "a")]


def splits(data):
    return KFold(5, shuffle=True, random_state=17).split(data)


def rmse(y, mean):
    return float(np.sqrt(np.mean((y - mean)**2)))
