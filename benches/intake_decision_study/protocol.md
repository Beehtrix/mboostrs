# Intake-decision scoring protocol

Agree on the outcome, review capacity, scoring metrics, split, package contrast
and executable deliverables before either assistant submits a recipe. Both
arms receive the same brief and data, with identical development dates and
the same ten-call Python budget. The evaluator holds the later intake rows
and their labels until both submissions are frozen. Agents have fresh
context, use the same assistant model, and have no network or source lookup.

Both arms can use the local AgentCore-listed package set. The treatment
also receives the shipped package guides. It must perform a substantive
onceover audit and compare at least one mboostrs model to a reference on
its validation split. The treatment can pick the final model by evidence
and must submit `stack_risk` from its selected mboostrs candidate if the
primary `risk` uses a different model. The stock arm must compare a fitted
model from its own package set to a reference. This is a guided-use trial.
It tests the whole workflow with the tools and their normal guidance.

1. Run two clean replays per arm. Require all intake IDs exactly once and
   finite probabilities in the unit interval. Match historical labels
   by ID and verify eligibility and class assignments independently.
2. The primary metric is review precision on the later days. Rank all
   intakes per day by predicted risk, break ties by ascending request ID,
   and take the ceiling of 10% of all intake rows. An ineligible label
   cannot count as a caught miss. Record review recall and per-day
   precision. Report average precision, Brier score, and calibration
   in the large on eligible outcomes.
3. Include a constant historical rate and a fixed empirical baseline
   using agency and problem type. The latter smooths the agency rate
   with 40 observations at the global rate, then smooths the joint cell
   with 30 observations at the agency rate. Use the agency rate for an
   unseen combination and the global rate for an unseen agency.
4. Inspect memo and script for data checks, time-safe feature construction,
   time-respecting validation, and a decision at capacity. Record claims
   contradicted by the private assessment separately from predictive
   metrics. Compare both impressions and results without rewarding
   package usage as a scoring criterion.
5. Report execution counts and measured code time. One agent per arm and
   three held-out dates make the result a pilot. Interpret per-day
   differences descriptively.
