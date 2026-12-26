# A report page that is comfortable to read

People judge a report by its look before they read it, and stop reading one
that is tiring. This page gives a plain starting point for an HTML report.
Change it to suit the reader, the house style or another format. The aims
matter more than the settings.

## Aims

- **One column of comfortable text**: 60 to 75 characters a line, 17 to 18
  pixels, generous line spacing. Let figures run a little wider.
- **The message first.** If it is a few numbers, set them large, each beside
  the sentence that explains it. If it is one chart, a map or a
  recommendation, lead with that.
- **Few colors, each with one meaning.** Dark ink for text, grey for
  secondary text, one strong color for the main data, a quiet one for the
  comparison. Use the same ones in every figure.
- **Space instead of boxes.** Separate sections by space and thin lines.
  Avoid nested boxes, heavy table grids and colored backgrounds.
- **Figures that belong to the page.** The same font and colors as the text,
  labels as large as the captions, and vector images (SVG) so they stay sharp.
- **Tables for exact values.** Numbers aligned right with equal decimals,
  ranges in a lighter tone, a unit in every heading.
- **Real mathematics.** Typeset equations. MathML works in browsers without
  any script: `pandoc --mathml` makes it from LaTeX.
- **One file** that opens without a network connection and prints cleanly.

## A starting point

```python
import html

CSS = """
:root{--ink:#1a2230;--grey:#5d6876;--line:#e3e7ec;--main:#9b2f3f}
body{margin:0;background:#fff;color:var(--ink);
 font:18px/1.62 Charter,"Iowan Old Style",Georgia,serif}
main{max-width:700px;margin:auto;padding:64px 22px}
h1,h2,h3,table,figcaption,.n{font-family:"Avenir Next","Segoe UI",system-ui,sans-serif}
h1{font-size:38px;line-height:1.15}
h2{font-size:27px;margin:80px 0 16px}
h3{font-size:19px;margin:40px 0 8px}
.finding{display:grid;grid-template-columns:168px 1fr;gap:22px;
 padding:18px 0;border-top:1px solid var(--line)}
.finding p{margin:0}
.n{font-size:24px;font-weight:600;color:var(--main)}
figure{margin:40px -40px}
figure svg,figure img{width:100%;height:auto}
figcaption{font-size:14px;color:var(--grey)}
.wide{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:14.5px}
th{text-align:left;color:var(--grey);border-bottom:1.5px solid var(--ink)}
th,td{padding:9px 14px 9px 0}
td{border-bottom:1px solid var(--line);font-variant-numeric:tabular-nums}
.num{text-align:right}  /* class for number cells and their headings */
pre{background:#f6f7f9;padding:18px;font-size:12.6px;overflow-x:auto}
@media(max-width:800px){figure{margin:32px 0}.finding{grid-template-columns:1fr}}
@media print{figure,table,pre{break-inside:avoid;margin-left:0;margin-right:0}}
"""


def finding(number, claim, detail):
    return (f'<div class="finding"><div class="n">{html.escape(number)}</div>'
            f"<p><b>{html.escape(claim)}</b> {html.escape(detail)}</p></div>")


def page(title, body):
    name = html.escape(title)
    return ('<!DOCTYPE html><html lang="en"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<title>{name}</title><style>{CSS}</style>"
            f"<main><h1>{name}</h1>{body}</main></html>")


text = page("Who waits longest?", "<h2>In one page</h2>" + finding(
    "12 days", "The typical wait in the north.", "It is 7 days elsewhere."))
assert "12 days" in text and "</main>" in text
# open("report.html", "w", encoding="utf-8").write(text)
```

Build the page with a script that reads the saved results, so that a new fit
updates every number, table and figure together.

## Look at it

Open the finished page, or render it to an image, and look at all of it at
desktop and phone width and as a print preview. Check for text that overlaps
or is cut off, figures that repeat their title in the caption, sideways
scrolling, a heading left alone at the foot of a page, and stretches of text
with no example or figure. Fix them and look again.

Someone may need the report in another form: a document, slides, a notebook.
The aims above still apply.
