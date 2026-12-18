"""Stock OLS, spline and XGBoost candidates and the selected replay."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from xgboost import XGBRegressor

from common import ELIGIBLE, case_id, names, rmse, splits

VARIANTS = {
    "case-1": {"additive": "y ~ a+C(g)", "pooled": "y ~ a+C(g)+b:c",
               "by_code": "y ~ a+C(g)+b:c:C(g)"},
    "case-2": {"linear": "y ~ a", "spline": "y ~ bs(a,df=4)", "hinge": "y ~ hinge"},
    "case-3": {"second_and_time": "y ~ b+t", "all_three": "y ~ a+b+t"},
}
SPREAD = {"case-1": "b", "case-2": "c"}


def fit_mean(data, variant):
    if variant == "xgb":
        model = XGBRegressor(n_estimators=180, max_depth=3, learning_rate=.04, subsample=.85,
                             colsample_bytree=.85, n_jobs=1, random_state=17).fit(data[ELIGIBLE], data.y)
        return lambda new: model.predict(new[ELIGIBLE])
    if variant == "hinge":
        candidates = [smf.ols("y~hinge", data.assign(hinge=np.maximum(data.a-knot, 0))).fit()
                      for knot in np.quantile(data.a, np.linspace(.2,.8,13))]
        j = int(np.argmin([fit.ssr for fit in candidates]))
        knot = np.quantile(data.a, np.linspace(.2,.8,13))[j]
        return lambda new: candidates[j].predict(new.assign(hinge=np.maximum(new.a-knot, 0)))
    formula = VARIANTS[case_id()][variant]
    model = smf.ols(formula, data, eval_env=-1).fit()
    if variant == "spline":
        return lambda new: model.predict(new.assign(a=new.a.clip(data.a.min(), data.a.max())))
    return model.predict


def oof_mean(data, name):
    prediction = np.empty(len(data))
    for tr, va in splits(data):
        prediction[va] = fit_mean(data.iloc[tr], name)(data.iloc[va])
    return prediction


def predict(data, new, choice):
    oof = oof_mean(data, choice)
    mean = fit_mean(data, choice)(new)
    squared = (data.y - oof)**2
    column = SPREAD.get(case_id())
    if column is None:
        variance = np.full(len(new), float(squared.mean()))
    else:
        target = np.maximum(squared, 1e-6*squared.mean())
        scale = smf.glm("squares ~ magnitude", data.assign(squares=target, magnitude=data[column].abs()),
                        family=sm.families.Gamma(link=sm.families.links.Log())).fit()
        variance = scale.predict(new.assign(magnitude=new[column].abs()))
    return {"mean": np.asarray(mean).tolist(), "sd": np.sqrt(variance).tolist()}


def main():
    data = pd.read_csv("train.csv").rename(columns=names())
    if Path("newdata.csv").exists():
        new = pd.read_csv("newdata.csv").rename(columns=names())
        choice = json.loads(Path(__file__).with_name("stock_choices.json").read_text())[case_id()]
        print(json.dumps(predict(data, new, choice)))
    else:
        options = [*VARIANTS[case_id()], "xgb"]
        results = {name: rmse(data.y, oof_mean(data, name)) for name in options}
        extra = {}
        if case_id() == "case-1":
            same_risk = smf.ols("y ~ a+C(g)+b:c", data, eval_env=-1).fit()
            group_risk = smf.ols("y ~ a+C(g)+b:c:C(g)", data, eval_env=-1).fit()
            extra["by_code_nested_f_pvalue"] = group_risk.compare_f_test(same_risk)[1]
            extra["by_code_slopes"] = {k: float(v) for k, v in group_risk.params.items() if "b:c:" in k}
        if case_id() == "case-2":
            candidates = [(float(smf.ols("y~hinge", data.assign(hinge=np.maximum(data.a-k, 0))).fit().ssr), k)
                          for k in np.quantile(data.a, np.linspace(.2, .8, 13))]
            extra["estimated_break"] = float(min(candidates)[1])
        print(json.dumps({"development_rmse": results, **extra}, indent=2))


if __name__ == "__main__":
    main()
