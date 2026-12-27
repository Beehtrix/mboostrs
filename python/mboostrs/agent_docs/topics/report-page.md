# A report page that is easy to read

Reading a report takes effort, and checking one takes more. A page that asks
for attention everywhere gets none. This topic is about spending the reader's
effort well while keeping every detail they may want. The aims matter; the
code is one way to meet them.

## Two layers

**The first layer is complete on its own.** It holds the answer, the few
findings that bear on it, the figure that shows it best, and the main reason
it could be wrong. Each finding is a claim and two or three plain sentences.
Someone who stops here has the right message, with its limits. Aim for one
page.

**The second layer holds the evidence, closed until it is wanted.** Under each
finding, one line says what is inside: "Counts, last year, and whether it is
the road or its users". Opening it gives the full explanation: figures,
tables, comparisons, the model, the checks. Nothing is shortened to fit,
because it takes no space until it is opened.

A limit that changes the message belongs in the first layer. A reader must not
need to open anything to avoid a wrong conclusion.

In a format that cannot fold, such as a printed document or slides, put the
first layer on the first page and the evidence behind it, in the same order.

## Aims for the look

- One column, 60 to 75 characters a line, text large enough to read easily.
- Choose the colors and typeface for this subject and this reader, or follow
  their house style. Give each color one meaning and keep it in every figure.
- Separate with space and thin lines. Use few boxes, badges and bold phrases:
  each asks for attention.
- Figures use the page's own font, readable labels, and SVG where possible.
- Tables hold exact values: numbers aligned right, equal decimals, units in
  the headings.
- Typeset equations. `pandoc --mathml` turns LaTeX into MathML, which browsers
  show without a script.
- One file that opens without a network connection.

## Folding in HTML

The `details` element folds without a script. The short script opens
everything before printing, so that a printed copy is complete.

```python
import html

PRINT = """<script>addEventListener("beforeprint", () =>
document.querySelectorAll("details").forEach(d => d.open = true))</script>"""


def finding(claim, text, inside, evidence):
    """`evidence` is HTML made by your own script; the rest is plain text."""
    return (f"<section><h2>{html.escape(claim)}</h2><p>{html.escape(text)}</p>"
            f"<details><summary>{html.escape(inside)}</summary>"
            f"{evidence}</details></section>")


part = finding("Do not choose sites from one bad year",
               "Sites with two serious cases last year were no more likely to "
               "have another than sites that were equally busy.",
               "The test, one year against the next",
               "<table><tr><td>71 of 242</td><td>294 of 1,017</td></tr></table>")
assert "<details>" in part and "71 of 242" in part
```

Build the page with a script that reads the saved results, so that a new fit
updates every number, table and figure together.

## Look at it

Render the page closed, with everything open, at phone width and in print.
Look for overlapping or cut-off text, sideways scrolling and figures too small
to read. Then read only the first layer. Is the message right, and does it
include what could make it wrong?
