# Daily follow-up review for municipal intake

Use the regularized logistic model for the pilot across the six agencies in the extract. Score each request at intake. At the close of each local intake day, rank requests by risk and allocate the highest-scoring `floor(0.10 × intake count)` slots. Break exact ties with a seeded lottery. On the two latest intake days, this rule found **747 of 1,573 recorded 30-day misses** in 1,150 reviews (47.5% recall, 65.0% precision). The agency-and-complaint historical reference found 727 misses using the same capacity.

## Data and outcome

- Both historical files contained 34,215 unique, nonblank request IDs, with complete one-to-one coverage. The intake dates span August 18 to September 24, 2026, across seven observed intake days. The snapshot gives a date only, so I used the end of December 16 local time.
- All requests had enough follow-up. I excluded 65 closure timestamps before creation, including 59 DEP cases and six DOT cases. All timestamps parsed and no recorded closure exceeded the snapshot. Among 34,150 eligible requests, 28,784 closed by the deadline and 5,366 (15.7%) missed it. Of the misses, 2,810 had no recorded closure and 2,556 closed late. The same local clock time 30 calendar days later is inclusive, as is the creation timestamp. There were 544 closures at creation.
- The label uses the closure timestamp. For example, 286 timely timestamps occurred on records with an administrative status other than Closed. Status, due date and resolution timestamp were excluded from prediction. The model retains missing predictor values as a category, including 4,988 blank location types and 362 blank ZIP codes. I retained distinct request IDs with identical intake attributes and treated the supplied routing and descriptive fields as the observed intake snapshot. A point-in-time edit history was unavailable.

## Validation and capacity

I compared candidates on September 12 using the four earlier days, then refit on all five earlier days (22,668 eligible rows) and reserved September 18 and 24 for evaluation (11,482 eligible rows). The capacity denominator includes all 11,504 requests on those two days. The 22 records with invalid outcomes still competed for slots, with performance scored on the eligible records. None occupied a slot under the three ranked methods shown below.

The empirical reference uses agency-by-complaint miss rates shrunk toward agency rates, with agency rates shrunk toward the overall training rate. A lottery using the overall historical rate provides a volume-only comparison. The fitted models use intake-only one-hot categorical features, including routing, complaint and descriptor, location, channel, a four-hour arrival block and selected categorical interactions. The logistic model uses an L2 penalty and groups infrequent levels. Request IDs are used for joining and delivery.

| September 18 and 24 | Average precision | Brier loss | Misses caught | Review precision | Miss recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Overall rate and lottery | 0.1370 | 0.1191 | 149 | 13.0% | 9.5% |
| Agency and complaint reference | 0.5415 | 0.0856 | 727 | 63.2% | 46.2% |
| Boosted trees | 0.6043 | 0.0805 | 742 | 64.5% | 47.2% |
| Logistic regression | 0.6078 | 0.0803 | 747 | 65.0% | 47.5% |

On September 12, logistic caught 416 of 1,157 misses in 422 slots, compared with 412 for boosted trees and 406 for the empirical reference. The two final holdout days also favored logistic over the reference individually (384 vs. 374 and 363 vs. 353). Its average predicted risk on the final holdout was 14.6% against 13.7% observed. The 20–40% band averaged 27.2% predicted and 23.2% observed (1,123 requests), while the 80–100% band averaged 92.6% predicted and 90.6% observed (360 requests). The selected queue averaged 68.1% predicted against 65.0% observed. Use ranks for allocation and track observed rates as new cohorts mature.

The main comparison evaluates a model trained with the December snapshot on later intake dates. A separate check allowed only training cohorts with fully elapsed windows before each evaluation day. That left one training day for September 18 and two for September 24. The reference caught 716 misses combined, compared with 711 for boosted trees and 687 for logistic. This check approximates the maturity constraint using the December extract. It cannot reconstruct when each closure first became visible. The pilot can refit logistic on all seven matured cohorts, with the empirical reference as the benchmark when mature training history is sparse. The modest holdout gain and the number of observed days warrant tracking catches for both rules prospectively.

## Operational check

On September 12, DPR logged 836 requests in three tree categories (Damaged Tree, Illegal Tree Damage and Overgrown Tree/Branches). These made up 19.9% of eligible intake that day, versus 4.5% on the other six dates combined. Of those 836 requests, 757 had no recorded closure. This day’s overall miss rate was 27.5%, compared with 13.4–15.0% on the other observed days. When this complaint mix surges, check the DPR closure feed against case records before interpreting queue concentration as workload requiring follow-up. Track missing timestamps and recorded late closures separately by agency, intake day and complaint type. The model estimates an administrative deadline miss and the evaluation measures review coverage. It provides no estimate of whether follow-up changes closure outcomes.
