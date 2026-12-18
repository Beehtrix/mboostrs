"""Target-free audit with the documented stock library set."""
from itertools import combinations
from pathlib import Path
import json

import numpy as np
import polars as pl
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, cross_val_predict

frame = pl.read_csv("predictors.csv")
data = frame.to_numpy()
half = np.random.default_rng(17).permutation(len(frame))
splits = np.array_split(half, 2)
pairs = []
for a, b in combinations(range(frame.width), 2):
    rho = [spearmanr(data[rows, a], data[rows, b]).statistic for rows in splits]
    if min(abs(rho[0]), abs(rho[1])) >= .3 and rho[0] * rho[1] > 0:
        pairs.append([frame.columns[a], frame.columns[b], *np.round(rho, 3)])
predictability = {}
for j, name in enumerate(frame.columns):
    target = data[:, j]
    pred = cross_val_predict(ExtraTreesRegressor(n_estimators=32, min_samples_leaf=5, random_state=17),
                             np.delete(data, j, axis=1), target,
                             cv=KFold(5, shuffle=True, random_state=17))
    predictability[name] = round(r2_score(target, pred), 3)
result = {"dictionary": json.loads(Path("dictionary.json").read_text()),
          "increasing_order_fields": [c for c in frame.columns if frame[c].is_sorted()],
          "replicated_pairs": pairs, "held_out_column_r2": predictability}
print(json.dumps(result, indent=2))
