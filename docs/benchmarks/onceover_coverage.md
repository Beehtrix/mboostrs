# What onceover already reports of mboostrs' data hygiene

Before mboostrs stops raising its own data-hygiene findings and leans on
onceover instead, this checks that onceover reports each of them.
`benches/check_onceover_coverage.py` runs both on every bundled dataset, on
`kinked_threshold`, and on five small planted tables built so that each kind
the bundled data never raises is raised at least once. The script fails if a
planted kind stops firing. The full result is in `onceover_coverage.json`
(mboostrs 0.2.15, onceover 0.1.13).

A finding counts as covered when onceover raises a finding of a matching type
on the same column (`finding`), or when onceover's column profile carries the
fact behind the mboostrs check, read with the same threshold mboostrs uses
(`profile`). A finding about several columns needs an onceover finding that
names all of them. Kinds the profile can't decide, such as skewness or a change in
slope, have no profile rule.

| mboostrs kind | raised | onceover finding | in profile only | missed |
|---|---:|---:|---:|---:|
| right-skewed predictor | 33 | 9 | 0 | 24 |
| unique-integer | 25 | 20 | 5 | 0 |
| missing | 22 | 7 | 15 | 0 |
| kink | 21 | 0 | 0 | 21 |
| response-sibling | 6 | 6 | 0 | 0 |
| identifier | 3 | 2 | 1 | 0 |
| duplicate-encoding | 3 | 3 | 0 | 0 |
| constant | 2 | 2 | 0 | 0 |
| zero-inflated | 2 | 0 | 2 | 0 |
| discrete-under-float | 2 | 0 | 2 | 0 |
| discontinuity | 2 | 0 | 0 | 2 |
| empty | 1 | 1 | 0 | 0 |
| right-skewed (response) | 1 | 1 | 0 | 0 |
| few-valued | 1 | 1 | 0 | 0 |
| integer-labels | 1 | 0 | 0 | 1 |

`kink` is a flagged hit of `screen_discontinuities` that is not a typed jump;
`discontinuity` is one that is.

Four kinds are not covered, so mboostrs keeps its own checks for them until
onceover has an equivalent:

- **right-skewed predictor**: onceover flags an extreme value on 9 of 33
  skewed predictors and has no skewness in its profile, so the rest are missed
  (most in `hip_county` and `hip_cz`).
- **kink and discontinuity**: onceover raised no `step_discontinuity` or
  `slope_break` on any table, including the planted step of 3 noise standard
  deviations. Its `level_shift` findings are changes over time in one
  column, so they don't cover a kink between two predictors.
- **integer-labels**: onceover profiles the 20-level label column as numeric
  and gives no hint to treat it as categorical.

Three kinds (missing, zero-inflated, discrete-under-float) are covered only by
onceover's profile, so when mboostrs drops its own checks it has to read those
profile fields itself to keep the same advice. One identifier (`czname` in
`hip_cz`, 550 labels in 595 rows) onceover calls free text, not an identifier;
the advice is the same either way.

`treatment` and `large frame` describe the call, not the data, and stay in
mboostrs.
