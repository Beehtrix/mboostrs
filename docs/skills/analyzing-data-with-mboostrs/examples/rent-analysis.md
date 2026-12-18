# Example 1 — Which claims about Munich rents hold up in new districts?

The response is monthly rent from the bundled 1999 survey. We want to
predict for districts with no training observations. Reserve whole
districts and keep district codes out of the formula. Check on training
rows that rent per square metre is derived from the outcome.

Compare three hypotheses on the same five development folds and at the
same boosting budget. Area raises expected rent, the increase slows as
apartments get larger, and the spread of rent varies with area. Use the
average negative log-likelihood (NLL) to choose a predictive distribution.
Use held-out RMSE, interval coverage, and the 100-to-110 m² contrast to
understand what that choice changes.

```python
import numpy as np
import polars as pl
import mboostrs as mb

survey = mb.datasets.munich_rent()
train, test = mb.holdout(survey, groups="district", fraction=0.2, seed=17)
assert set(train["district"]).isdisjoint(test["district"])
gap = (train["rent"] - train["area"] * train["rentsqm"]).abs().max()
assert gap < 0.01

def predictors(rows):
    return rows.select(
        "area", "yearc", "bath", "kitchen", "cheating",
        (pl.col("location") == 2).cast(pl.Int8).alias("good"),
        (pl.col("location") == 3).cast(pl.Int8).alias("top"),
    )

development = predictors(train).with_columns(train["rent"])
folds = mb.grouped_folds(train["district"].to_numpy(), B=5, seed=17)
controls = ("bbs(yearc, df=4) + bols(bath) + bols(kitchen) + "
            "bols(cheating) + bols(good) + bols(top)")
area = {
    "free": "bbs(area, df=4)",
    "increasing": 'bmono(area, df=4, constraint="increasing")',
    "concave": 'bmono(area, df=4, constraint="increasing_concave")',
}
specs = {
    "constant spread": {"mu": f"rent ~ {area['free']} + {controls}", "sigma": "rent ~ 1"},
    **{name: {"mu": f"rent ~ {term} + {controls}", "sigma": "rent ~ bbs(area, df=4)"}
       for name, term in area.items()},
}
control = mb.boost_control(mstop=240, nu=0.07)
family = mb.GaussianLSS()

def fit(spec, rows):
    return mb.gamboostLSS(spec, rows, family=family, control=control)

def scores(model, rows):
    y = rows["rent"].to_numpy()
    params = model.predict(rows, type="response", extrapolation="clip")
    lo, hi = (family.quantile(p, params) for p in (0.05, 0.95))
    nll = 0.5 * np.mean(((y - params["mu"]) / params["sigma"])**2
                        + 2*np.log(params["sigma"]) + np.log(2*np.pi))
    return np.array([nll, np.sqrt(np.mean((y - params["mu"])**2)),
                     np.mean((lo <= y) & (y <= hi))])

risk = {}
for name, spec in specs.items():
    risk[name] = np.array([
        scores(fit(spec, development.filter(pl.Series(weights > 0))), development.filter(pl.Series(held)))
        for weights, held in zip(np.asarray(folds).T, folds.held_out.T, strict=True)
    ])
    print(name, risk[name].mean(axis=0).round(4))

for name in ("constant spread", "increasing", "concave"):
    print("fold NLL difference", name, np.round(risk[name][:, 0] - risk["free"][:, 0], 4))
best = min(risk, key=lambda name: risk[name][:, 0].mean())
model = fit(specs[best], development)
prediction = model.predict(predictors(test), parameter="mu", type="response", extrapolation="clip")
print("chosen", best, "unseen districts", scores(model, predictors(test).with_columns(test["rent"])))
reference = development.with_columns(pl.lit(100.).alias("area"))
alternative = development.with_columns(pl.lit(110.).alias("area"))
for name in ("free", "increasing", "concave"):
    model = fit(specs[name], development)
    lower, upper = [model.predict(rows, parameter="mu", type="response", extrapolation="clip")
                    for rows in (reference, alternative)]
    print("100→110", name, float(np.mean(upper-lower)))
```

## What held up

| Mean and spread | Development NLL | RMSE (€) | 90% interval coverage |
| --- | ---: | ---: | ---: |
| Unrestricted area, constant spread | 6.3486 | 137.83 | 90.9% |
| Unrestricted area, area-dependent spread | 6.2456 | 139.27 | 90.2% |
| Increasing area, area-dependent spread | 6.2455 | 139.38 | 90.0% |
| Increasing and concave area, area-dependent spread | 6.2490 | 141.25 | 90.0% |

- **Increasing rent with area is compatible with the data.** The increasing
  fit had nearly the same development NLL as the unrestricted fit, and its
  average change from 100 to 110 m² was €40.19 versus €41.72.
- **Concavity stays unresolved.** Enforcing it worsened NLL in four of five
  folds and reduced the average 100-to-110 m² contrast to €25.25. The
  differences in predictive loss were small. Keep the increasing formula
  and report how sensitive the contrast was to the additional restriction.
- **Varying spread earned its place.** Adding area to the spread improved
  NLL in every fold. The constant-spread model had slightly lower RMSE,
  which measures the predicted mean alone.

The increasing, varying-spread recipe was chosen before assessing the
671 apartments in the reserved districts. Its test RMSE was €136.81 and
its 90% intervals covered 90.0% of those rows. The recipe consists of the
chosen formula dictionary, Gaussian location-scale family, development
rows and boosting control above. These are predictive associations for
this survey. Revisit the split and eligible predictors if the question
changes to apartments in already observed districts.
