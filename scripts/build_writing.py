#!/usr/bin/env python3
"""Build all posts, the collection, homepage, RSS feed and sitemap.

Needs markdown and beautifulsoup4. Run from the repo root: python3 scripts/build_writing.py
"""
import csv
import html
import io
import json
import keyword
import re
import tokenize
import xml.etree.ElementTree as ET
from datetime import date
from html import escape as esc
from math import ceil
from pathlib import Path

import markdown

from bs4 import BeautifulSoup

import budget
import catalogue as cat
import listings

ROOT = Path(__file__).resolve().parent.parent
PAGE = (ROOT / "scripts/article.tpl").read_text()
CASES = json.loads((ROOT / "scripts/case-figures.json").read_text())
BASE = "https://yashb98.github.io/"

def parse(path):
    _, front, body = path.read_text().split("---\n", 2)
    fields = dict(re.findall(r'^(\w+): "(.*)"$', front, flags=re.M))
    return fields, body


NOTES = json.loads((ROOT / "scripts/notebook.json").read_text())


def drawing(slug, number):
    meta = (CASES[slug] if slug in CASES else NOTES[slug]["figures"])[number - 1]
    title = html.escape(meta["title"], quote=True)
    alt = html.escape(meta["alt"], quote=True)
    caption = html.escape(meta["caption"])
    source = base(slug) + f"assets/notebook/{slug}-{number}.png"
    assert (ROOT / route(slug)).parent.joinpath(source).is_file(), source
    loading = "eager" if number == 1 else "lazy"
    return f"""<figure class="drawing" id="figure-{number}">
<a href="{source}" data-title="{title}" aria-label="Enlarge figure {number}. {title}">
<img src="{source}" width="{meta['width']}" height="{meta['height']}" loading="{loading}" alt="{alt}">
</a>
<figcaption><strong>Fig. {number}</strong> {caption}</figcaption>
</figure>"""


def highlighted(code):
    """Colour a Python fragment without changing spacing, line breaks or its copyable text."""
    lines = code.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    result, filled = [], 0
    try:
        for token in tokenize.generate_tokens(io.StringIO(code).readline):
            kind = {tokenize.NUMBER: "n", tokenize.STRING: "s", tokenize.COMMENT: "c"}.get(token.type)
            if token.type == tokenize.NAME and keyword.iskeyword(token.string):
                kind = "k"
            if not kind:
                continue
            a = offsets[token.start[0]-1] + token.start[1]
            b = offsets[token.end[0]-1] + token.end[1]
            result.append(html.escape(code[filled:a], quote=False))
            result.append(f'<span class="py-{kind}">{html.escape(code[a:b], quote=False)}</span>')
            filled = b
    except (tokenize.TokenError, IndentationError):
        return html.escape(code, quote=False)
    result.append(html.escape(code[filled:], quote=False))
    return "".join(result)


def code_lines(source, colour=True):
    """Keep line breaks in the copy text. Indent only visual continuations."""
    lines = []
    for text in source.splitlines(keepends=True):
        row = text.rstrip("\n")
        indent = min(len(row) - len(row.lstrip()) + 2, 10)
        end = "\n" if text.endswith("\n") else ""
        lines.append(f'<span class="py-line" style="--hang:{indent}ch">{highlighted(row) if colour else esc(row)}</span>{end}')
    return "".join(lines)


def example(info):
    """With JavaScript off the reader can compare all the worked cases at once."""
    data = info["example"]
    choices, answers = [], []
    for i, (name, result, explanation) in enumerate(data["options"]):
        choices.append(f'<option value="{i}">{html.escape(name)}</option>')
        answers.append(f'<div class="outcome"><b>{html.escape(name)}</b>'
                       f'<samp>{html.escape(result)}</samp><p>{html.escape(explanation)}</p></div>')
    return (f'<details class="worked" id="example"><summary>{html.escape(data["title"])}</summary>'
            f'<label hidden>{html.escape(data["label"])}<select>{"".join(choices)}</select></label>'
            f'<div aria-live="polite">{"".join(answers)}</div></details>')


def format_table(match):
    """Retain the actual column headers as visible row labels on narrow screens."""
    markup = match.group()
    if '<th>Input type</th>' in markup:
        table = ET.fromstring(markup)
        headers = [cell.text for cell in table.findall('thead/tr/th')]
        if headers == ["Input type", "M", "N", "K", "Before (µs)", "After (µs)", "Speedup"]:
            table.set('class', 'kernel-results')
            for row in table.findall('tbody/tr'):
                for label, cell in zip(headers, row.findall('td')):
                    cell.set('data-label', label)
            markup = ET.tostring(table, encoding='unicode', method='html')
    return f'<div class="table-scroll" tabindex="0" role="region" aria-label="Data table">{markup}</div>'


def render(slug, body):
    """Render notes with ordinary anchors, images and code even when scripts are disabled."""
    info = NOTES[slug]
    markers = re.findall(r'(?m)^\{\{figure:(\d+)\}\}$', body)
    assert markers == [str(i+1) for i in range(len(info["figures"]))], slug
    body = re.sub(r'(?m)^\{\{figure:(\d+)\}\}$', lambda m: drawing(slug, int(m[1])), body)
    page = markdown.Markdown(extensions=["fenced_code", "tables", "md_in_html", "toc"])
    article = page.convert(body)
    links = [f'<a href="#{t["id"]}">{html.escape(t["name"])}</a>' for t in page.toc_tokens]
    count = 0

    def codeblock(match):
        nonlocal count
        label = html.escape(info["code"][count])
        count += 1
        source = html.unescape(match[1])
        activity = example(info) if count == info.get("example", {}).get("after") else ""
        return (f'<div class="snippet" id="code-{count}"><div class="snippet-label">'
                f'<span>{label}</span><button type="button" hidden aria-live="polite">Copy code</button></div>'
                f'<pre tabindex="0" aria-label="{label}"><code class="language-python">'
                f'{code_lines(source)}</code></pre></div>{activity}')

    article = re.sub(r'<pre><code class="language-python">(.*?)</code></pre>', codeblock, article, flags=re.S)
    assert count == len(info["code"]), f"Check code labels for {slug}"
    article = re.sub(r"<table>.*?</table>", format_table, article, flags=re.S)
    return article, "\n".join(links)


def route(slug):
    return ("" if slug in CASES else "writing/") + slug + ".html"


def base(slug):
    return "" if slug in CASES else "../"


def case_body(slug):
    body = (ROOT / "content" / f"{slug}.inc").read_text()
    for i in range(1, 4):
        assert body.count("{{figure:%d}}" % i) == 1
        body = body.replace("{{figure:%d}}" % i, drawing(slug, i))
    if slug == cat.VLLM:
        with (ROOT / "data/vllm-gb10.csv").open() as f:
            data = list(csv.DictReader(f))
        body = body.replace("{{data}}", json.dumps(data)).replace("{{budget}}", budget.render())
    soup = BeautifulSoup(body, "html.parser")
    labels = {
        cat.VLLM: ["Verify locally", "Start a BF16 server", "Check the CSV"],
        cat.HELION: ["Python example", "Launch error"],
        cat.PAGED: ["CUDA pseudocode"],
    }[slug]
    if slug == cat.VLLM:
        rows = soup.select('.bench-table tbody tr')
        assert len(rows) == len(data)
        for row, record in zip(rows, data):
            label = record['checkpoint'] + ' · ' + {'direct': 'Direct', 'predicted_crop': 'Zoom',
                'shared_prefix': 'Prefix ' + record['prefix_cache']}[record['mode']]
            values = [label, record['long_edge_cap_px'], record['concurrency'],
                      record['correct'] + '/' + record['attempts'],
                      f"{float(record['correct_per_s']):.3f}", f"{float(record['p95_completion_s']):.3f}"]
            assert [c.text for c in row.select('th,td')] == values, label
    assert len(soup.select("pre")) == len(labels)
    for i, (pre, label) in enumerate(zip(soup.select("pre"), labels), 1):
        source = pre.code.get_text()
        pretty = code_lines(source, colour=label == "Python example")
        cls = "py" if label == "Python example" else "plain"
        markup = f"""<div class="snippet {cls}" id="code-{i}"><div class="snippet-label">
          <span>{label}</span><button type="button" hidden aria-live="polite">Copy code</button></div>
          <pre tabindex="0" aria-label="{label}"><code>{pretty}</code></pre></div>"""
        pre.replace_with(BeautifulSoup(markup, "html.parser"))
    links = [f'<a href="#{h["id"]}">{esc(h.text)}</a>' for h in soup.select("h2[id]") if h['id'] != 'budget-title']
    return str(soup), "\n".join(links)


def read_article(slug, examples):
    meta = dict(cat.NOTES[slug])
    if slug in CASES:
        title, iso, topic = cat.LEGACY[slug]
        fields = dict(title=title, date=iso, summary=meta["result"])
        article, contents = case_body(slug)
    else:
        fields, body = parse(ROOT / "content" / (slug + ".md"))
        topic = NOTES[slug]["topic"]
        article, contents = render(slug, body)
    doc = BeautifulSoup(article, "html.parser")
    citations = {e.get_text(): e['href'] for e in doc.select('a[href]')}
    links = []
    for name, ref in meta["evidence"]:
        target = ref if ref.startswith(('#', 'data/')) else citations[ref]
        links.append(f'<a href="{esc(target)}">{esc(name)}{" ↗" if target.startswith("https:") else ""}</a>')
    for block in doc.select('.snippet'):
        if block.select_one(".snippet-label span").text == "Python example":
            title = fields["title"]
            section = block.find_previous("h2").text
            examples.append((slug, block["id"], title + " · " + section, block.code.get_text()))
    words = len(doc.get_text(" ", strip=True).split())
    meta.update(fields, slug=slug, path=route(slug), topic=topic, main=article, links=links,
                minutes=max(2, ceil(words / 210)), contents=contents)
    return meta


def write_article(note, library):
    slug, title, iso = note["slug"], note["title"], note["date"]
    prefix = base(slug)
    url = BASE + note["path"]
    day = date.fromisoformat(iso)
    schema = json.dumps({
        "@context": "https://schema.org", "@type": "TechArticle", "headline": title,
        "url": url, "mainEntityOfPage": url, "description": note["summary"],
        "datePublished": iso, "image": BASE + "assets/" + slug + ".png",
        "author": {"@type": "Person", "name": "Yash Bishnoi", "url": BASE},
        "timeRequired": f'PT{note["minutes"]}M', "articleSection": note["topic"],
    }, ensure_ascii=False).replace("<", "\\u003c")
    brief = f'''<div class="brief">
          <b>{esc(note["tag"])}</b>
          <dl><div><dt>Problem</dt><dd>{esc(note["problem"])}</dd></div>
          <div><dt>My work</dt><dd>{esc(note["change"])}</dd></div>
          <div><dt>Result</dt><dd>{esc(note["result"])}</dd></div></dl>
          <div class="sources">{" ".join(note["links"])}</div>
        </div>'''
    sample = ""
    if "Python example" in NOTES.get(slug, {}).get("code", []) or slug == cat.HELION:
        sample = f'''<p>The <a download href="{prefix}evidence/examples/worked_examples.py">Python examples</a>
        run offline with Python 3.9 or later. Save the file, run <code>python3 worked_examples.py</code>
        and compare the section for this article with the <a href="{prefix}evidence/examples/expected-output.txt">expected output</a>.
        The examples check the logic and arithmetic. Repeating the original experiments requires their hardware and software.</p>'''
    check = f'''<section id="verification" class="verify"><h2>How to check this result</h2>
        <p>{esc(note["verify"])}</p>{sample}
        <div class="sources">{" ".join(note["links"])}</div></section>'''
    contents = note['contents'] + '\n<a href="#verification">Check the result</a>'
    related = ['<nav class="next-note" aria-label="Further reading"><span>Read next</span>']
    for target, reason in note["related"]:
        other = library[target]
        related.append(f'<div><a href="{prefix}{other["path"]}">{esc(other["title"])} →</a><p>{esc(reason)}</p></div>')
    related.append('</nav>')
    extra = listings.BUDGET_ASSETS if slug == cat.VLLM else ""
    if NOTES.get(slug, {}).get("interactive"):
        extra = (f'<link rel="stylesheet" href="{prefix}assets/{slug}/figures.css">\n'
                 f'  <script defer src="{prefix}assets/{slug}/figures.js"></script>')
    page = PAGE.format(
        title=esc(title), summary=esc(note["summary"]), iso=iso,
        topic=esc(note["topic"]), published=f"{day.day} {day:%B %Y}", slug=slug,
        body=note["main"], contents=contents, minutes=note['minutes'], url=url,
        related="\n".join(related), check=check, brief=brief, schema=schema, base=prefix,
        extra=extra)
    (ROOT / note["path"]).write_text(page)


def main():
    (ROOT / "writing").mkdir(exist_ok=True)
    budget.build()
    assert set(NOTES) | set(CASES) == set(cat.NOTES)
    examples = []
    # Keep the offline examples in their original published order.
    library = {k: read_article(k, examples) for k in [*NOTES, *CASES]}
    for note in library.values():
        write_article(note, library)
    demo = ['"""Small offline examples from Yash Bishnoi’s engineering notes. Python 3.9+."""\n']
    for slug, anchor, label, code in examples:
        demo.append(f'\n# {route(slug)}#{anchor}\nprint({("— " + label + " —")!r})\n{code}')
    out = ROOT / 'evidence/examples'
    out.mkdir(exist_ok=True)
    (out / 'worked_examples.py').write_text("\n".join(demo))
    listings.write(library)
    print(f'Built {len(library)} articles, {len(examples)} Python examples, homepage, writing index and feeds.')


if __name__ == "__main__":
    main()
