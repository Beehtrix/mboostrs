# A report that a person can follow and check

A reader believes a finding when they can follow it from the data to the
number. State results together with the way they were reached. Plan the
analysis with "answering-a-question", and use "figures" and
"comparing-factors" for the parts they cover.

## Let the question shape the report

Start from what this reader will ask, in the order they will ask it, and write
the outline from that. A report about one decision may open with the
recommendation. One about a surprising number may follow the search for its
cause. One that found nothing explains what the data could have shown.
"example:report-shapes" sketches four that share no outline.

Whatever the shape, the reader must be able to find out:

- what was asked, what the answer is, and what could make it wrong, on the
  first page;
- who or what the data describe, how they were collected and who is missing,
  with one real record made concrete;
- what the data show before any model;
- how each comparison was made, and what else could have been chosen;
- what did not hold, and what the data cannot say;
- what follows for the decision;
- where to check: sources, versions, scripts.

These are questions to answer. They are not section headings. Join, split and
reorder them, and give most room to the one this reader doubts most.
"example:blood-pressure-report" shows the depth to aim for; its outline fits
its own question.

Put the message on one page that is complete on its own, and the evidence under
each finding, closed until the reader wants it. "report-page" shows how. The
reader then spends effort only where they have a doubt, and no detail is lost.

Explain in full the findings you choose, and tell the reader if there are
more. Name each remaining finding in a line and say that space did not allow
its explanation: "We also found differences by region and by income. There was
no room to explain them here; ask for the longer version." Never shorten an explanation
to fit another finding in, and never leave a finding out without saying so.

## One finding

A reader should be able to tell what is claimed and how large it is, see it in
the raw data, know what it was compared with and what was held equal, and know
how far to trust it. Start with whatever makes this finding clear: a chart, a
person, a surprise, the comparison that failed. Spend the words where the
doubt is. A gap that is obvious in the raw data needs a chart and a sentence.
One that appears only after adjustment needs the adjustment explained. One
that reverses in another year needs both years side by side.

Say what a reader could wrongly conclude when there is a real risk of it, and
leave it out when there is none.

## Explain the method by using it

Explain a method where it is first needed, through one case the reader can
recompute. For a weighted average: "This person stands for 21,000 adults and
that one for 9,000, so the first counts more than twice as much." For an
adjusted comparison: show the gap within each of three age bands, then the
average of the three, and say that the model does the same for many
characteristics at once. For a range: say what would vary if the data were
collected again.

Then show the model itself: why this method, what exactly was fitted, the
software's own output, and evidence that it ran and fits.
"showing-the-model" lists what that takes for different kinds of model.
Someone who reads the notation gets the exact model, and someone who skips it
loses nothing.

## Show the choices

List the choices that could change an answer in one table, and refer to it:

| Choice | What we did | Alternative | Finding with ours | With the alternative |
|---|---|---|---|---|
| missing income | left those rows out | filled in from other answers | +5.1 | +4.8 |

Include the choices that matter most to the result, and any that made it
weaker. A table in which nothing moves was usually filled with choices that
could not matter.

## Words

- Give sizes in units the reader uses, with something to compare them to:
  "5 points, about the difference between people ten years apart in age".
- Give counts with a base: "19 of every 100 adults, about 49 million".
- Say "goes with" or "is higher among" for a comparison. Keep "leads to",
  "reduces" and "effect" for designs that support a cause.
- Define a term at first use, and use one word for one thing throughout.
- Write "we found no clear link, and the data could have missed one as large
  as 3 points". "No effect" claims more than that.
- Rank two factors only after comparing them on equal terms.

## When it reads like a form

Repetition tells the reader that nobody chose the words. Look for:

- findings that all open the same way or have the same number of paragraphs;
- a label or bold lead-in that returns in every section;
- a section that is there because a guide listed it and that says nothing
  particular to these data;
- phrases, headings or figure types taken from an example.

Read the first sentence of every section in a row. If they could belong to a
report on another subject, rewrite them with what is particular here. Keep the
same terms and colors throughout: that repetition helps the reader.

## Before handing it over

Read it as someone who never saw the work.

- Does each number match the script output? Check them one by one.
- Do the text, the charts and the summary give the same numbers?
- After each paragraph, could the reader ask "how do you know?" or "compared
  with what?" Answer it there.
- Cover the text and read only the figures and their titles. Is the story
  still right?
- Name the finding you would bet least on. Does the report say so?

Then have it checked by someone who tries to prove it wrong: recompute the
main numbers from the raw data with separate code, repeat them on data the
analysis never used, and write down what each chart would make a reader
conclude, including any ranking it implies. Another AI model's approval, or a
preference between two reports, is weak evidence. Such a reader tends to
reward fluent text and confident numbers, and can pass a report whose figures
are each correct and whose message is wrong. Ask it for errors, with the
computation that shows each one.

The record for the next analyst (formula, folds, seeds, failed fits) is a
separate document: "closing-the-analysis".
