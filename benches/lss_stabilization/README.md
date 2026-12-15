# Gradient stabilization for distributional families: none, MAD and L2

Every gamboostLSS family takes `stabilization="none" | "MAD" | "L2"`, which
sets how each parameter's negative gradient is scaled before a base learner
is fitted to it. `"none"` uses the raw gradient. `"MAD"` divides it by its
median absolute deviation. `"L2"` divides it by its root mean square.
R's gamboostLSS 2.2-0 defaults to `"none"`, as mboostrs did when this was
run; on these results mboostrs now defaults to `"L2"`.

## Why this was measured

GammaLSS with `stabilization="none"` gets worse with boosting on the Dutch
boys BMI data (`bmi ~ bbs(age, df=4)` for both parameters). R's gamboostLSS
2.2-0 does the same on the same data: the training negative log-likelihood
per row is 2.441 at the offset and 2.751 after 200 steps of each parameter,
and its minimum over the path is the offset itself. mboostrs gives 2.44 and
2.75. With MAD R reaches 2.071, and with L2 it reaches 2.066. So this is how the
algorithm behaves with unscaled gradients, not a defect of the port.

## Design

Fifteen data set and family pairs: GammaLSS, LogNormalLSS and GaussianLSS on
Dutch boys BMI (7294 rows), Munich rent (3082) and bodyfat (71). GammaLSS and
LogNormalLSS on a simulated gamma response whose shape changes with `x`
(1500). GaussianLSS on the motorcycle data (133) and a simulated
heteroscedastic Gaussian response (1500). NBinomialLSS on the polio counts
(168) and a simulated negative binomial response (1500). Every parameter
gets the same smooth formula.

Five outer folds with a fixed seed. On each outer training set:

- `run.py` fits up to 3000 steps (ν = 0.1), chooses the stopping iteration
  with the model's own 5-fold `cvrisk` on a 40-point grid over those rows
  only, and scores the outer held-out rows;
- `fixed_mstop.py` fits 100 steps, `boost_control()`'s default, with no tuning.

The score is the mean held-out negative log-likelihood per row
(`evaluate_distribution(..., data_role="external")`); lower is better. CRPS
is in the result files. Differences below are L2 minus the other option,
the mean over the five folds with its standard error.

## Results with the stopping iteration tuned

| data | family | none | MAD | L2 | L2 − none | L2 − MAD |
|---|---|---|---|---|---|---|
| bodyfat | GammaLSS | 3.069 | 2.929 | 3.049 | −0.019 ± 0.113 | +0.120 ± 0.083 |
| dutchboys | GammaLSS | 2.500 | 2.076 | 2.052 | −0.447 ± 0.006 | −0.024 ± 0.002 |
| munichrent | GammaLSS | 6.272 | 6.273 | 6.272 | +0.001 ± 0.001 | −0.001 ± 0.001 |
| simulated_gamma | GammaLSS | 1.730 | 1.731 | 1.731 | +0.001 ± 0.001 | +0.000 ± 0.000 |
| bodyfat | GaussianLSS | 3.191 | 3.864 | 3.086 | −0.105 ± 0.115 | −0.778 ± 0.697 |
| dutchboys | GaussianLSS | 2.085 | 2.085 | 2.088 | +0.003 ± 0.000 | +0.003 ± 0.001 |
| mcycle | GaussianLSS | 4.501 | 4.485 | 4.424 | −0.077 ± 0.035 | −0.060 ± 0.012 |
| munichrent | GaussianLSS | 6.274 | 6.275 | 6.274 | +0.000 ± 0.000 | −0.001 ± 0.000 |
| simulated_gauss | GaussianLSS | 0.440 | 0.470 | 0.437 | −0.003 ± 0.002 | −0.033 ± 0.009 |
| bodyfat | LogNormalLSS | 3.021 | 3.187 | 2.987 | −0.034 ± 0.094 | −0.200 ± 0.161 |
| dutchboys | LogNormalLSS | 2.558 | 2.061 | 2.041 | −0.517 ± 0.007 | −0.020 ± 0.002 |
| munichrent | LogNormalLSS | 6.307 | 6.308 | 6.307 | +0.000 ± 0.001 | −0.001 ± 0.002 |
| simulated_gamma | LogNormalLSS | 1.767 | 1.768 | 1.768 | +0.001 ± 0.001 | +0.000 ± 0.002 |
| polio | NBinomialLSS | 1.600 | fails | 1.597 | −0.003 ± 0.009 | MAD fails |
| simulated_nb | NBinomialLSS | 2.514 | 2.515 | 2.515 | +0.001 ± 0.001 | −0.000 ± 0.000 |

MAD fails on every polio fold: the risk overflows within the first 1700
cycles, or during the inner cross-validation.

## Results at mstop 100, untuned

| data | family | none | MAD | L2 |
|---|---|---|---|---|
| bodyfat | GammaLSS | 3.682 | 3.245 | 3.373 |
| dutchboys | GammaLSS | 2.755 | 2.090 | 2.077 |
| munichrent | GammaLSS | 6.271 | 6.272 | 6.271 |
| simulated_gamma | GammaLSS | 1.730 | 1.731 | 1.730 |
| bodyfat | GaussianLSS | 4.176 | 4.619 | 4.454 |
| dutchboys | GaussianLSS | 2.114 | 2.113 | 2.117 |
| mcycle | GaussianLSS | 4.736 | 4.632 | 4.677 |
| munichrent | GaussianLSS | 6.273 | 6.274 | 6.274 |
| simulated_gauss | GaussianLSS | 0.547 | 0.506 | 0.438 |
| bodyfat | LogNormalLSS | 3.622 | 3.296 | 3.312 |
| dutchboys | LogNormalLSS | 2.802 | 2.066 | 2.065 |
| munichrent | LogNormalLSS | 6.307 | 6.307 | 6.307 |
| simulated_gamma | LogNormalLSS | 1.768 | 1.769 | 1.767 |
| polio | NBinomialLSS | 1.559 | 1.609 | 1.584 |
| simulated_nb | NBinomialLSS | 2.516 | 2.514 | 2.515 |

## What the results show

- `"none"` fails on one data set, Dutch boys, for two families. There it is
  worse than L2 by 0.45 (GammaLSS) and 0.52 (LogNormalLSS) per row. Those
  gaps are about 75 standard errors, and they persist at mstop 100.
  Elsewhere it is within noise of L2, apart from mcycle (L2 better by
  0.077 ± 0.035).
- `"MAD"` fails outright on polio counts, and on bodyfat it is the worst
  option for GaussianLSS and LogNormalLSS.
- `"L2"` never fails. Tuned, its largest loss to `"none"` is 0.003 per row
  (GaussianLSS on Dutch boys, where all three options stop at the 3000-step
  cap), and its largest loss to MAD is 0.12 ± 0.08 (GammaLSS on bodyfat,
  71 rows).
- L2 takes smaller steps and often needs more of them: its tuned stopping
  iteration is at or past 3000 on Dutch boys. At mstop 100 it is still
  better than `"none"` wherever `"none"` fails, and worse on bodyfat
  GaussianLSS (all options overfit there at 100 steps) and on polio.

## Limits

Fifteen pairs, one formula per pair, every parameter with the same smooth
term, ν = 0.1 and cyclic fitting only. Three data sets have fewer than 200
rows, and their fold-to-fold spread is large. Families other than these
four were not run. The comparison says nothing about noncyclic fitting.

## Files

- `run.py`, `results.jsonl`: tuned stopping, one line per data set, family,
  option and outer fold.
- `fixed_mstop.py`, `results_fixed_mstop.jsonl`: mstop 100.
