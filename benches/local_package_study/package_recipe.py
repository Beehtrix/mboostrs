"""Compare boosted recipes and replay the selected mean and spread."""
import json
from pathlib import Path

import mboostrs as mb
import numpy as np
import pandas as pd
import polars as pl
from scipy.stats import spearmanr

from common import case_id, names, rmse, splits
from stock_recipe import fit_mean as fit_stock_mean

FORMULAS = {
    "case-1": {
        "boosted_pooled": "y ~ bols(a) + bols(g) + bols(product)",
        "boosted_by_code": "y ~ bols(a) + bols(g) + bols(product, by=g)",
    },
    "case-2": {
        "boosted_spline": "y ~ bbs(a, df=4)",
        "boosted_tree": "y ~ btree(a, maxdepth=2)",
    },
    "case-3": {
        "boosted_second_and_time": "y ~ bols(b) + bols(t)",
        "boosted_all_three": "y ~ bols(a) + bols(b) + bols(t)",
    },
}
SPREAD = {"case-1": "b", "case-2": "c"}


def frame(data):
    return pl.from_pandas(data).with_columns(
        pl.col("g").cast(pl.String), (pl.col("b") * pl.col("c")).alias("product"),
    )


def fit_mean(data, choice, case):
    if not choice.startswith("boosted_"):
        return fit_stock_mean(data, choice)
    control = mb.boost_control(mstop=300)
    fit = mb.gamboost(FORMULAS[case][choice], frame(data), control=control)
    return lambda new: fit.predict(frame(new), extrapolation="clip")


def oof_mean(data, choice, case):
    prediction = np.empty(len(data))
    for train, valid in splits(data):
        prediction[valid] = fit_mean(data.iloc[train], choice, case)(data.iloc[valid])
    return prediction


def predict(data, new, choice, case):
    mean = fit_mean(data, choice, case)(new)
    squared = (data.y.to_numpy() - oof_mean(data, choice, case)) ** 2
    column = SPREAD.get(case)
    if column is None:
        variance = np.full(len(new), squared.mean())
    else:
        target = np.maximum(squared, 1e-6 * squared.mean())
        train = pl.DataFrame({"magnitude": data[column].abs().to_numpy(), "variance": target})
        spread = mb.gamboost(
            "variance ~ bols(magnitude)", train, family=mb.GammaReg(),
            control=mb.boost_control(mstop=120, nu=0.05),
        )
        variance = spread.predict(
            pl.DataFrame({"magnitude": new[column].abs().to_numpy()}), type="response",
        )
    return {"mean": np.asarray(mean).tolist(), "sd": np.sqrt(variance).tolist()}


def main():
    case = case_id()
    data = pd.read_csv("train.csv").rename(columns=names())
    if Path("newdata.csv").exists():
        choice = json.loads(Path(__file__).with_name("package_choices.json").read_text())[case]
        new = pd.read_csv("newdata.csv").rename(columns=names())
        print(json.dumps(predict(data, new, choice, case)))
        return

    stock = json.loads(Path(__file__).with_name("stock_choices.json").read_text())[case]
    oof = {name: oof_mean(data, name, case) for name in [*FORMULAS[case], stock]}
    risk = {name: rmse(data.y, mu) for name, mu in oof.items()}
    winner = min(risk, key=risk.get)
    squared = (data.y - oof[winner]) ** 2
    spread = {col: float(spearmanr(squared, data[col].abs()).statistic) for col in ("a", "b", "c")}
    print(json.dumps({"development_rmse": risk, "winner": winner, "spread_rank_correlation": spread}, indent=2))


if __name__ == "__main__":
    main()
