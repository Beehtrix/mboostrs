# Bunching at a threshold

For a quantity that units choose (income, hours, a price, a reported age)
and a threshold where crossing it becomes costly: a tax notch, an
eligibility limit, a kink in a schedule. Some units move to just below the
threshold, so the distribution shows a spike there and, for a notch, a hole
above it. The size of the spike measures how many responded. A
discontinuity screen on bin counts finds the edge of the hole, not the
threshold, and gives no mass.

## bunching

`mb.causal.bunching(data, column, threshold, kind="notch", bin_width=None,
window=None, degree=7, excluded=None)` bins `column` with the threshold on a
bin edge, fits a polynomial to the counts outside an excluded region around
the threshold, and compares the counts inside it with the polynomial. It
returns a `BunchingResult`:

- `excess`: units above the counterfactual in the excluded bins below the
  threshold (around it, for `kind="kink"`).
- `missing`: units below the counterfactual in the excluded bins above the
  threshold, for a notch. The units in the spike came from there.
- `excess_ratio`: the excess divided by the counterfactual count of one bin
  at the threshold; `shifted_share`: the excess as a share of the units the
  counterfactual puts in the hole.
- `excluded`: the region left out of the fit. Its lower end is the run of
  bins just below the threshold that sit clearly above the counterfactual;
  for a notch its upper end is where the missing mass reaches the excess.
  Pass `excluded=(low, high)` to set it.
- `to_frame()`: every bin with its count and the counterfactual, to plot.

Each mass has a bootstrap interval over rows.

```python
import numpy as np
import mboostrs as mb

rng = np.random.default_rng(7)
n = 20000
latent = rng.lognormal(mean=np.log(45000), sigma=0.5, size=n)
shift = (latent >= 50000) & (latent <= 58000) & (rng.random(n) < 0.60)
income = latent.copy()
income[shift] = rng.uniform(48500, 49950, shift.sum())

bunch = mb.causal.bunching({"income": income}, "income", 50000, bin_width=500,
                           window=(25000, 85000))
print(bunch.describe())
```

Of 20,000 incomes, 1,344 moved below the notch. The excess is 1,352 (95%
interval 1,279 to 1,431), the region runs from 48,500 to 61,000, and the
missing mass above the notch is 1,370. Over 100 draws of this design the
excess averaged 1.01 times the true count, with a spread of 6%.

## Reading it

The counterfactual is the polynomial's shape carried across the excluded
region, so the estimates depend on the degree, the bin width and the
window; report a few. Units that would have crossed the threshold but
cannot adjust (frictions) leave some mass in the hole, so the hole can look
shallower than the spike suggests. A notch's missing mass that never
reaches the excess is noted in the result: some bunchers may come from
beyond the window, or the lower end of the region may be set too low.
