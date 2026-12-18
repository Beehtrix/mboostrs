"""Use the added packages to check proposed conditional relationships."""
import json

import mboostrs as mb
import numpy as np
import onceover
import polars as pl

from common import names, splits

df = pl.read_csv("train.csv").rename(names())
identities = json.loads(onceover.profile(
    df.select("p", "w", "y"), budget="quick", detectors=["identities"],
).to_json())
train = df.select("a", "b", "c", "g", "t", "y").with_columns(pl.col("g").cast(pl.String))
screen = mb.discover(train, "y", folds=5, seed=17, max_mstop=120)
train = train.with_columns((pl.col("b")*pl.col("c")).alias("product"))
control = mb.boost_control(mstop=160)
baseline = "y ~ bols(a) + bols(b) + bols(c) + bols(g) + bols(t)"
opts = {
    "linear": baseline,
    "spline": baseline.replace("bols(a)", "bbs(a, df=4)"),
    "varying_interaction": baseline + " + bols(product, by=g)",
}
risk = {}
for option, formula in opts.items():
    pred = np.empty(len(train))
    for tr, va in splits(train):
        fit = mb.gamboost(formula, train[tr.tolist()], control=control)
        pred[va] = fit.predict(train[va.tolist()], extrapolation="clip")
    risk[option] = float(np.mean((train["y"].to_numpy()-pred)**2)**.5)


def change(formula, variable, low=-.5, high=.5):
    fit = mb.gamboost(formula, train, control=mb.boost_control(mstop=270))
    left = train.with_columns(pl.lit(low).alias(variable))
    right = train.with_columns(pl.lit(high).alias(variable))
    return float(np.mean(fit.predict(right, extrapolation="clip")-fit.predict(left, extrapolation="clip")))


curve = mb.accumulated_local_effect(mb.gamboost(opts["spline"], train, control=control),
                                   train, "a", bins=6, extrapolation="clip")
# The group-specific product contrast can be compared across all six codes.
group_fit = mb.gamboost(opts["varying_interaction"], train, control=mb.boost_control(mstop=400))
group_slopes = {}
for level in train["g"].unique().sort():
    paired = train.filter(pl.col("g") == level)
    lo = paired.with_columns(pl.lit(-.5).alias("product"))
    hi = paired.with_columns(pl.lit(.5).alias("product"))
    group_slopes[level] = float(np.mean(group_fit.predict(hi) - group_fit.predict(lo)))
print(json.dumps({
    "identity_max_error": float((df["p"]*df["w"]-df["y"]).abs().max()),
    "onceover_findings": [
        {"kind": f.get("kind"), "title": f.get("title")} for f in identities.get("findings", [])
    ],
    "discover_formula": screen.formula,
    "discover_spread": screen.spread_formula,
    "spread_drivers": screen.spread_drivers,
    "development_fold_rmse": risk,
    "pooled_first_contrast": change("y ~ bols(a)", "a"),
    "within_code_first_contrast": change("y ~ bols(a) + bols(g)", "a"),
    "first_to_second": change("b ~ bols(a)", "a"),
    "first_adjusted_for_second": change("y ~ bols(a) + bols(b)", "a"),
    "adjusted_time": change(baseline, "t", low=0., high=.7),
    "area_curve_edges": curve.edges.tolist(),
    "curve_local_changes": curve.local_change.tolist(),
    "group_product_slopes": group_slopes,
}, indent=2))
