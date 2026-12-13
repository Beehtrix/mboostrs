# What onceover reports of mboostrs' data hygiene

Before mboostrs retired its own `autospec` data-hygiene checks in 0.3.0 and
leaned on onceover for first-look profiling, this checked that onceover covers
each finding kind. `benches/check_onceover_coverage.py` compares the frozen
0.2.15 `autospec` hygiene rows plus live `screen_discontinuities` hits against
`onceover.profile(data, target=response)` on every bundled dataset, on
`kinked_threshold`, and on five small planted tables built so that each kind
the bundled data never raises is raised at least once. The script fails if a
planted kind stops firing. The full result is in `onceover_coverage.json`
(mboostrs 0.2.15, onceover 0.1.14).

A finding counts as covered when onceover raises a finding of a matching type
or `specification.form` on the same column (`finding`), or when onceover's
column profile carries the fact behind the mboostrs check, read with the same
threshold mboostrs uses (`profile`). A finding about several columns needs an
onceover finding that names all of them.

| mboostrs kind | raised | onceover finding | in profile only | missed |
|---|---:|---:|---:|---:|
| right-skewed predictor | 33 | 9 | 24 | 0 |
| unique-integer | 25 | 20 | 5 | 0 |
| missing | 22 | 7 | 15 | 0 |
| kink | 22 | 2 | 0 | 20 |
| response-sibling | 6 | 6 | 0 | 0 |
| identifier | 3 | 2 | 1 | 0 |
| duplicate-encoding | 3 | 3 | 0 | 0 |
| constant | 2 | 2 | 0 | 0 |
| zero-inflated | 2 | 0 | 2 | 0 |
| discrete-under-float | 2 | 2 | 0 | 0 |
| discontinuity | 2 | 0 | 0 | 2 |
| empty | 1 | 1 | 0 | 0 |
| right-skewed (response) | 1 | 1 | 0 | 0 |
| few-valued | 1 | 1 | 0 | 0 |
| integer-labels | 1 | 1 | 0 | 0 |

`kink` is a flagged hit of `screen_discontinuities` that is not a typed jump;
`discontinuity` is one that is.

With `onceover 0.1.14`, **all 13 first-look data-hygiene kinds are covered
with zero misses**:

- **right-skewed predictor** (was 24/33 missed in 0.1.13): covered 33/33 now
  that `onceover 0.1.14` publishes population moment `skewness` in
  `numeric_stats` (9 direct `extreme_value` findings + 24 via `skewness > 2.0`).
- **integer-labels** (was 1/1 missed in 0.1.13): covered via
  `predictive` with `specification.form == "unordered_levels"`.
- **discrete-under-float** (was profile-only in 0.1.13): now raised directly as
  `categorical_role` (2/2).
- **1D steps and hinges**: `onceover 0.1.14` now raises directed
  `step_discontinuity` / `step_shape` on `planted_step` (`x -> y`) and
  `hinge_shape` on `dutchboys` (`age -> bmi`), plus `curved_shape` on
  `motorcycle` (`times -> accel`).

The only remaining misses in the table (`discontinuity` 2/2 and `kink` 20/22)
are from `screen_discontinuities`—predominantly **two-predictor diagonal
boundaries** (`x,z`, `labels,x`, `x0,x2`, `DEPI,OFFDOM`, `rentsqm,area`, etc.)
and smooth non-hinge 1D curves. Because `screen_discontinuities` also scans
**post-fit response residuals** and oblique 2D boundaries—which `onceover`
intentionally does not—`screen_discontinuities` stays in `mboostrs` as a
model-diagnostic tool, while first-look table hygiene belongs in `onceover`.

Three hygiene kinds (`missing`, `zero-inflated`, and the 24 non-extreme
`right-skewed predictor` cases) are covered via onceover's column profile
fields rather than standalone findings. `treatment` and `large frame` describe
the call, not the data, and stay in mboostrs.
