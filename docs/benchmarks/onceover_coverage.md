# What onceover already reports of mboostrs' data hygiene

Refactoring plan, Phase 0 step 6 (decision 5): before mboostrs stops raising
its own data-hygiene findings and leans on onceover instead, check that
onceover reports each of them. `benches/check_onceover_coverage.py` runs both
on every bundled dataset plus one planted table, and the full result is in
`onceover_coverage.json` (onceover 0.1.13).

A finding counts as covered when onceover raises a finding of a matching type
on the same column (`finding`), or when onceover's column profile carries the
fact the mboostrs check reads, one comparison away (`profile`).

| mboostrs kind | raised | onceover finding | in profile only | missed |
|---|---:|---:|---:|---:|
| unique-integer | 25 | 20 | 5 | 0 |
| right-skewed predictor | 34 | 9 | 25 | 0 |
| missing | 22 | 7 | 15 | 0 |
| response-sibling | 6 | 6 | 0 | 0 |
| identifier | 3 | 2 | 1 | 0 |
| duplicate-encoding | 3 | 3 | 0 | 0 |
| constant | 2 | 2 | 0 | 0 |
| zero-inflated | 1 | 0 | 1 | 0 |
| empty | 1 | 1 | 0 | 0 |
| discrete-under-float | 1 | 0 | 1 | 0 |
| right-skewed (response) | 1 | 1 | 0 | 0 |

Nothing has to be ported into onceover as a new finding type. Four kinds
(missing, right-skewed predictor, zero-inflated, discrete-under-float) are
only in onceover's profile, so when mboostrs drops its own checks it has to
read those profile fields itself to keep the same advice. One identifier
(`czname` in `hip_cz`, 550 labels in 595 rows) onceover calls free text, not
an identifier; the advice is the same either way.

Not checked: `few-valued`, `integer-labels`, `discontinuity`, `treatment` and
`large frame` were never raised on this data, so the check says nothing about
them. `treatment` and `large frame` describe the call, not the data, and stay
in mboostrs.
