# Dispatch reservations

Use the fitted mean for staffing and the conditional 90th percentile for reservations. With continuous minutes, one extra minute costs one credit on early finishes and saves nine on overruns. The optimum balances those at 90% coverage.

**Selected cost was 13.963 credits per job with 90.0% coverage**, weighting portfolios equally. The portfolio-specific fixed buffer cost 18.917. Train on April 1–22, select the lowest average cost per portfolio on April 23–30, then refit on all April. The table gives credits / percent finishing within the reservation. The last column is RMSE in minutes for the selected mean.

| Portfolio (validation jobs) | Navigation + buffer | Stock | mboostrs | Pick | Mean RMSE |
|---|---:|---:|---:|---|---:|
| Central (1,353) | 18.220 / 89.9 | 12.614 / 90.9 | 12.519 / 90.3 | mboostrs | 7.55 |
| East (1,375) | 17.050 / 86.8 | 12.176 / 89.5 | 12.405 / 89.5 | Stock | 7.14 |
| West (1,357) | 21.480 / 90.5 | 17.1967 / 90.2 | 17.1959 / 90.1 | mboostrs | 9.41 |

Buffers are the training 90th percentiles of elapsed minus navigation minutes (10.27, 5.97, 11.25 respectively). Multiplying navigation by the training 90th percentile of the duration ratio also lost, averaging 17.466. All-stock cost 13.995, all-mboostrs 14.040. West is effectively tied. Daily rankings change and these eight days informed model choices, so small gains need prospective confirmation.

## Audit and review

The onceover profiles identified unique dispatch IDs but a two-column ledger key. **Every one of the 1,200 revised jobs initially reported just 45% of its final duration.** Keeping first versions would understate these jobs by 10.56 minutes on average. I kept maximum revision before joining, checked unique job/revision pairs and matched all 15,000 jobs one-to-one from 16,200 ledger rows. Neither revision nor job ID predicts in the recipe. Repeated timestamps are legitimate candidates for separate jobs. No exact dispatch duplicates remained even ignoring job ID.

Onceover found GPS error and signal jointly absent on all 3,343 legacy rows and complete elsewhere. Passenger counts are missing for all 1,719 provider 6 jobs and 496 others. I kept these jobs, omitted the three sparse measures and feed, and used provider as a code where relevant. Planned feet exactly duplicate miles up to the 5,280 conversion. Navigation and miles correlate at 0.972. The fitted models use miles and scale duration by 5 + 4 × miles.

Check the 168 zero passenger counts (161 from provider 1), two nine-passenger records, seven jobs with planned miles exceeding elapsed minutes and 24 exceeding four times navigation. For example, J000428157 shows 4.19 planned miles in one minute and J000408621 shows 57.32 minutes for 0.37 planned miles. These are review flags, since routes can change. No observed passenger count exceeds seats. I retained all outcomes, clipping extreme log ratios only for East location and drift estimation. See `review.csv` for IDs.

## Where to vary the buffer

- **Central** uses mboostrs Gamma location and shape regression with smooth distance, traffic and local hour effects plus weekend. Stock uses iterated Gamma regressions with polynomial and Fourier terms. Relative spread increases at both fleet utilization extremes and with curb occupancy. The standard deviation of actual divided by fitted mean was 0.51 at least 0.30 from half utilization versus 0.23 within 0.15. Fixing shape raised cost to 13.784. For 69 jobs over four miles with traffic above 0.5, the fixed buffer covered 37.7% at 82.35 credits. The selected rule covered 88.4% at 29.65.
- **East** uses spline ridge regression on log ratios with provider, local time, weekday and pooled zone and route effects. Removing geography cost 12.97 and removing clock/calendar cost 13.49. The challenger fits mboostrs smooths then shrinks geographic residuals. Both use four training blocks for cross-fitted residual mean and percentile calibration, plus half the estimated log shift between training halves. Unseen route effects default to zero. On 344 unseen routes, coverage rose from 73.5% to 85.5% and cost fell from 30.32 to 19.86. Known routes reached 90.9%. Monitor new routes and drift.
- **West** uses two lognormal components with distance, traffic and provider effects. The probability of the slower component depends on utilization, curb occupancy, traffic and their interactions. Stock fits ridge and logistic models. The challenger starts there and refits both parts with mboostrs GAMs. Removing interactions cost 17.45. With utilization above 0.65 and occupancy above 0.50, 26.3% of 133 jobs exceeded twice navigation versus 2.9% of 656 jobs below both cutoffs. In the high group coverage rose from 66.9% to 91.0% and cost fell from 51.55 to 33.46. Its mean forecast still ran 3.53 minutes high.

These associations assume stable booking measurements and similar future conditions. The replay accepts `--validate` to repeat the comparison and `--review review.csv` to regenerate flags. The historical preview checks execution only.
