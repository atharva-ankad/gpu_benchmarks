"""Run with Python 3 to refresh review.html from the assessment and CSV files.
To export, open the HTML in Chrome and print all pages to PDF at 100% with
background graphics on, headers and footers off, A4 and no margins.
"""
import csv
import re
from html import escape
from pathlib import Path

BASE = Path(__file__).resolve().parent


def read(name):
    with (BASE / (name + ".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.reader(f))[1:]


def inline(s):
    def link(m):
        title, href = m.groups()
        if href.startswith("https://"):
            return f'<a href="{href}">{title}</a>'
        target = href if href.startswith("phase7a/") else "../" + href
        return f'<a class="local" href="{target.removeprefix("phase7a/")}">{title}</a>'
    s = re.sub(r'\[([^\]]+)\]\(([^)]+)\)', link, escape(s))
    return re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', s)


def narrative(section):
    title, *blocks = section.strip().split("\n\n")
    out = [f'<h1>{escape(title)}</h1>']
    for block in blocks:
        if block.startswith("### "):
            out.append("<h2>" + inline(block[4:]) + "</h2>")
        elif block.startswith("|"):
            rows = block.splitlines()
            out.append("<table>")
            for i, row in enumerate(rows):
                if i == 1:
                    continue
                tag = "th" if i == 0 else "td"
                out.append("<tr>" + "".join(f"<{tag}>{inline(c.strip())}</{tag}>"
                           for c in row.strip("|").split("|")) + "</tr>")
            out.append("</table>")
        elif block.startswith("- "):
            out.append("<ul>" + "".join("<li>" + inline(s[2:]) + "</li>"
                       for s in block.splitlines()) + "</ul>")
        else:
            out.append("<p>" + inline(block) + "</p>")
    return "".join(out)


def reference(url):
    if not url:
        return ""
    label = url.split("/")[2].removeprefix("www.")
    if label == "doi.org":
        label = "DOI " + url.split("doi.org/")[1]
    elif label == "arxiv.org":
        label = "arXiv " + url.split("/")[-1]
    elif label == "aclanthology.org":
        label = "ACL " + url.strip("/").split("/")[-1]
    return f'<a href="{url}">{label}</a>'


def study(row):
    key, pp, who, title, venue, kind, scope, method, result, limit, locator, url, alt = map(escape, row)
    source = "Summary pp. " + pp if pp else "Added study"
    return f'''<article id="{key}" data-scope="{scope}">
    <div class="tag"><b>{key}</b> {scope} &nbsp; / &nbsp; {kind} <span>{source}</span></div>
    <h3>{title}</h3><div class="who">{who} &nbsp; · &nbsp; {venue}</div>
    <p>{method} {result}</p>
    <p class="note"><strong>Assessment</strong> &nbsp;{limit}</p>
    <small>{locator} &nbsp; · &nbsp; {reference(url)} {reference(alt)}</small></article>'''


def contrast(row):
    question, keys, prior, ours, limit = map(escape, row)
    refs = " ".join(f'<a href="#{k}">{k}</a>' for k in keys.split())
    return f'''<div class="contrast"><h3>{question}</h3><small>{refs}</small>
    <div class="columns"><p>{prior}</p><p>{ours}</p><p>{limit}</p></div></div>'''


def main():
    studies, topics = read("matrix"), read("comparison")
    ids = {r[0] for r in studies}
    assert len(ids) == len(studies) == 51
    assert {r[0] for r in read("source_manifest")[1:]} == {k for k in ids if k.startswith("S")}
    assert all(set(t[1].split()) <= ids for t in topics)
    assert all(len(s) == 13 and s[11].startswith("https://") for s in studies)
    sections = (BASE.parent / "PHASE7A_REVIEW.md").read_text(encoding="utf8").split("\n## ")[1:]
    pages = [("brief", title, narrative(s)) for title, s in zip(
        ["Research gap", "Architecture", "Evidence", "Concurrency", "Experiment decision", "Scope and sources"],
        sections, strict=True)]
    typ, title, content = pages[0]
    pages[0] = (typ, title, content + '<p style="margin-top:7mm"><a href="#p3">Local results · 03</a> &nbsp; / &nbsp; <a href="#p5">Experiment decision · 05</a> &nbsp; / &nbsp; <a href="#p7">Comparison · 07</a> &nbsp; / &nbsp; <a href="#p9">Matrix · 09</a></p>')
    for heading, group in [("Representation and evaluation", topics[:6]), ("Ingestion and deployment", topics[6:])]:
        body = f'<h1>{heading}</h1><div class="columns labels"><b>Previous studies</b><b>Our evidence</b><b>Boundary</b></div>'
        pages.append(("compare", "Comparison table", body + "".join(map(contrast, group))))
    for i in range(0, len(studies), 3):
        group = studies[i:i+3]
        pages.append(("matrix", "Evidence matrix   /   " + group[0][0] + " - " + group[-1][0], "".join(map(study, group))))
    html = (BASE / "template.html").read_text(encoding="utf8")
    entries = []
    for i, (typ, name, content) in enumerate(pages, 1):
        entries.append(f'''<section class="{typ}" id="p{i}"><header>Phase 7A &nbsp; / &nbsp; Literature review <span>{name}</span></header>
          <main>{content}</main><footer>Precision vs. Structure &nbsp; / &nbsp; 27 December 2026 <span>{i:02d} &nbsp; / &nbsp; {len(pages)}</span></footer></section>''')
    (BASE / "review.html").write_text(html.replace("<!--pages-->", "\n".join(entries)), encoding="utf8")


if __name__ == "__main__":
    main()
