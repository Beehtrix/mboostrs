"""Check the proposed conditional relationships with statsmodels and SciPy."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import KFold
import statsmodels.formula.api as smf

roles = {value: key for key, value in json.loads(Path("dictionary.json").read_text()).items()}
descriptions = ["first numeric measurement", "second numeric measurement", "a separate reading",
                "integer code from the intake system", "acquisition sequence", "recorded rate",
                "exposure used when collecting the rate", "audit reading"]
mapping = dict(zip("abcgtpwj", (roles[d] for d in descriptions), strict=True))
data = pd.read_csv("train.csv").rename(columns={v: k for k, v in mapping.items()})
base = "y ~ a+b+c+C(g)+t"
specs = {"linear": base,
         "spline": "y ~ bs(a,df=4)+b+c+C(g)+t",
         "group_interaction": base + "+b:c:C(g)"}
predictions = {}
rmse = {}
for name, formula in specs.items():
    pred = np.empty(len(data))
    for tr, va in KFold(5, shuffle=True, random_state=17).split(data):
        train, held = data.iloc[tr], data.iloc[va].copy()
        if name == "spline":
            held["a"] = held["a"].clip(train.a.min(), train.a.max())
        pred[va] = smf.ols(formula, train, eval_env=-1).fit().predict(held)
    predictions[name] = pred
    rmse[name] = round(float(np.mean((data.y-pred)**2)**.5), 4)
preferred = min(rmse, key=rmse.get)
resid = (data.y - predictions[preferred])**2
partial = smf.ols(base + "+j", data, eval_env=-1).fit()
pair = smf.ols("y~a+b", data, eval_env=-1).fit()
out = {
    "columns": mapping,
    "rate_times_exposure_max_error": float((data.p*data.w-data.y).abs().max()),
    "first_slope_pooled": float(smf.ols("y~a", data, eval_env=-1).fit().params.a),
    "first_slope_within_group": float(smf.ols("y~a+C(g)",data,eval_env=-1).fit().params.a),
    "first_adjusted_for_second": float(pair.params.a),
    "first_to_second": float(smf.ols("b~a",data,eval_env=-1).fit().params.a),
    "time_slope_adjusted": [float(partial.params.t), float(partial.pvalues.t)],
    "audit_slope_adjusted": [float(partial.params.j), float(partial.pvalues.j)],
    "development_fold_rmse": rmse,
    "outcome_by_first_quintile": data.groupby(pd.qcut(data.a,5),observed=True).y.mean().round(3).tolist(),
    "spread_rank_associations": {
        key: [round(v, 4) for v in spearmanr(np.abs(data[key]), resid)] for key in ("b","c")
    },
}
print(json.dumps(out, indent=2))
