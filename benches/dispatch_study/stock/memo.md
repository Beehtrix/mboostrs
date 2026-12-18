# Dispatch recommendation

Staff from the predicted arithmetic mean. Reserve the fitted conditional 90th percentile in all three portfolios. Each unused minute costs one credit and each overrun minute costs nine, giving the target 9/(9+1). The selected SciPy and scikit-learn fits supply both reservation columns.

## Later-date results

Train through April 16 for April 17–23, then through April 23 for April 24–30. Pool validation jobs within portfolio, then average portfolios equally. Entries show credits per job / percent completed within reservation. Add the training portfolio's 90th percentile of elapsed minus navigation minutes for the simple rule. The tree challenger fits the 90th percentile of log elapsed/navigation with histogram gradient boosting. Mean RMSE compares raw navigation to fitted staffing minutes.

| Portfolio | Jobs | Simple | Tree | Selected | Mean RMSE |
|---|---:|---:|---:|---:|---:|
| Central | 2,349 | 19.95 / 89.6 | 14.06 / 88.6 | 13.01 / 89.8 | 9.95 → 8.41 |
| East | 2,380 | 16.02 / 88.0 | 13.74 / 84.3 | 11.87 / 91.1 | 8.90 → 6.84 |
| West | 2,364 | 22.72 / 89.8 | 17.70 / 88.3 | 16.79 / 90.4 | 10.35 → 9.47 |
| Equal weight | | 19.56 / 89.1 | 15.17 / 87.1 | **13.89 / 90.5** | |

A fixed portfolio multiplier from the training elapsed/navigation 90th percentile also cost more at 18.20 overall. The additive rule covered just 72%, 81% and 83% for navigation estimates ≥30 minutes in table order. The selected rules covered 90%, 92% and 90%.

## What changes the buffer

* **Central.** Fit lognormal durations using miles, navigation, traffic, local time and weekend. Let log spread vary with squared distance from 50% fleet utilization and curb occupancy. Holding spread fixed raised cost to 14.38. At utilization ≤20%, between 20% and 80%, and ≥80%, actual/forecast mean ratios averaged 0.99, 0.99 and 1.02, but average absolute relative deviations were 38%, 22% and 44%. Selected coverage was 89%, 90% and 87%. Watch the 96 extreme-utilization jobs with curb occupancy ≥60%, still only 84% covered.
* **West.** Fit two lognormal components with miles, traffic and provider 6, allowing the probability of a long delay to rise when utilization and curb occupancy are both high. Holding that probability constant raised cost to 22.21. At utilization ≥60% and occupancy ≥45% together (349 jobs), simple cost/coverage was 55.85 / 66%, versus 32.77 / 89% selected. With only one threshold reached, simple coverage was 91–93%.
* **East.** Robust log-duration ridge uses travel estimates, local clock, traffic, weekend, provider and categorical origin, destination and route effects. Calibrate the upper tail on five internal training folds, allowing spread to vary by miles, provider and same-zone status. The mean uses an approximate lognormal correction. Removing zone and route indicators raised cost to 12.79. Unknown categories contribute zero. On 601 unseen pairs cost was 18.92 versus 9.49 on familiar pairs, with 89% versus 92% coverage. Additional telemetry and passenger fields gave 11.92 overall. A pre-April-14 indicator captures a shift in average log elapsed/navigation from −0.178 to −0.089. Omitting it reduced coverage to 87%. Future jobs assume the later regime persists.

## Records to check

The biggest selection risk is dropping incomplete jobs. All 1,719 provider 6 jobs lack passengers, accounting for most of 2,215 blanks. GPS error and signal are missing exactly on all 3,343 legacy rows. Complete-case filtering would lose 4,097 jobs including every provider 6 dispatch. Missing-passenger jobs average 30.0 navigation minutes versus 16.4 otherwise. Keep all rows, omit incomplete fields, and use provider 6 directly in East and West. In East its 229 validation jobs improved from 43.77 / 63% simple to 23.39 / 90% fitted. Refitting without provider gave 25.86 / 78%. East legacy coverage improved from 80% to 89%, versus 92% selected on current feeds. Recheck provider mix and missingness after feed changes.

* All 15,000 dispatch keys link once after taking maximum revision. For 1,200 revised jobs the old duration is just 45% of final. Taking last file row would keep 596 stale labels. Four same-time, same-zone-pair and provider pairs differ in mileage. Retain distinct keys and review the near matches, including J000408893 and J000408894.
* Verify 168 zero passenger counts (161 from provider 1), two nine-seat loads of nine, and extreme planned-distance versus elapsed combinations such as J000428157 (4.19 miles in one minute). No known load exceeds seats. These flags alone do not establish errors. Feet duplicate miles ×5,280 and queue depth correlates with utilization (0.65), so omit both redundant inputs.

These are exploratory development comparisons. April patterns informed feature choices and tuning. Two weeks of validation cannot establish future calibration or causality. Monitor cost and coverage by feed, route novelty and joint load. Replay refits all April jobs. Preview verified the output contract on 120 historical jobs only.
