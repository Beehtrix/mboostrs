# Worked example: a report on blood pressure

This is how one report was written so that a person could follow and check it.
It used the public NHANES survey of American adults, 2021 to 2023, and
repeated each result on the 2017 to 2020 round. The passages are quoted from
it to show how much explanation is enough. Its sections, grades, layout and
phrases belong to that question. Reusing them on another subject gives a report
that reads like a form; see "example:report-shapes" for other shapes.

## The summary gives the message and how sure to be

Five findings, each a large number beside one sentence and a grade:

> **95 million.** Adults who measured high. Half were never told. *Solid*
>
> **6 to 7 points.** How much higher Black adults measure than White adults of
> the same age. Schooling, income, weight, alcohol, smoking and sleep explain
> little of it. This survey cannot say what does. *Gap: solid. Reason:
> unanswered*
>
> **5 to 6 points.** How much higher people measure who have about 21 drinks a
> week, against none. It is too close to the Black–White gap to say which is
> larger. *Probable*

The grades are defined below the list. "Solid" means: visible in the raw data,
holds in both surveys, survives every choice tried.

## The data become concrete through one person

> Take a real participant: a man of 50. Three readings, 132/89, 130/85 and
> 131/84, average 131/86. That is high. He counts for about 44,700 adults.

He returns later, in the section on the model. A chart of who was left out
came before him, and a chart of all readings with both cutoffs after him. The
shares computed from the file were then compared with the government's
published ones: the same three numbers.

## The method is taught by one comparison

> The simple gap is 4.0 points. But Black adults in the survey are younger,
> and younger people have lower pressure. Within three age groups the gap is
> 2.4, 6.2 and 7.6. Those groups hold 34.4%, 34.0% and 31.6% of adults, so the
> average gap is 5.3. Age was hiding part of the gap.

The next steps were exact age (5.8), an allowance for medicine (7.4) and the
other characteristics (6.5). Each step has its reason, and a table shows the
number after each.

## The model is written out, then shown

The question was how much pressure differs between groups that are alike in
other ways, and age was known to act along a curve. That called for a model
with readable differences and smooth curves. An additive model fitted by REML
met both needs. Boosting the same terms, or a regression with splines, would
have been reasonable too, and boosted trees served as a check.

> The prediction is a sum: one amount for each group a person belongs to, plus
> one curve for each measured quantity.

The equation follows, then what is minimized, how the smoothness was chosen,
and how the ranges were computed: by redrawing the survey's locations and
refitting 200 times, because neighbours resemble each other. The program's
output is inserted from its file, with a note to ignore its p-values and why.

One person's prediction is added up (rounded):

| Part | Points |
|---|---|
| average over everyone | 123.61 |
| man | +2.42 |
| aged 50 | +0.49 |
| has a degree | −1.35 |
| six more parts | −1.23 |
| **predicted** | **123.95** |

> He measured 131.0, so he is 7.1 points above the prediction. That is an
> ordinary miss: the typical error is about 15 points.

## The evidence includes what went wrong

> Our first version did not fit. It gave men the same pressure at every age.
> The printed table looked excellent all the same. The average errors by age
> exposed it: young men were predicted 7 points too high.

A chart shows the errors by age for the first and the final version. Then
people in survey locations the model had not seen were predicted:

| Model | Typical error | Variation explained |
|---|---|---|
| average only | 17.93 | 0% |
| age and sex, straight lines | 15.78 | 22.3% |
| final model | 15.12 | 28.7% |
| boosted trees | 15.22 | 27.8% |

The trees can find combinations that the equation leaves out, and did no
better. The same equation was fitted in other software, and both sets of
numbers were printed. At first a few predictions for one survey differed. The
reason was a defect in one of the two programs, which was corrected. The report
says so, and every result was computed again.

## Unlike factors are compared on equal terms

"Black compared with White" is a whole step, and "one more drink" is a small
one, so the report compares 21 drinks a week with none. It estimates the
difference between the two gaps directly: +0.5, with a range from −2.0 to 3.0.
The conclusion is "the data do not rank them". It adds that one is a label and
the other a behaviour.

## What was not claimed

> In 2021–23 men seem to level off after 60. In 2017–20 they kept rising. The
> two surveys disagree, so we do not claim that men level off.

The last sections list the choices that others might make, with the result
under each, and what no analysis of this survey could answer.

## What changed after a person read it

The first draft had the right numbers and was hard to read. Its reader asked
for three things: a page that is pleasant to look at, the exact mathematics,
and proof that the model had really been fitted. "report-page" and
"showing-the-model" come from that review. Expect such a review, and ask for
it before you call a report finished.
