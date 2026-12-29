#!/usr/bin/env python3
"""Build writing/*.html from the Markdown posts in content/.

Needs the markdown package. Run from the repo root: python3 scripts/build_writing.py
"""
import html
import io
import json
import keyword
import re
import tokenize
import xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parent.parent

PAGE = """<!doctype html>
<html lang="en-GB">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{title}, Yash Bishnoi</title>
  <meta name="description" content="{summary}">
  <meta property="og:title" content="{title}">
  <meta property="og:description" content="{summary}">
  <meta property="og:type" content="article">
  <meta property="og:url" content="https://yashb98.github.io/writing/{slug}.html">
  <meta property="og:image" content="https://yashb98.github.io/assets/{slug}.png">
  <meta name="twitter:card" content="summary_large_image">
  <link rel="canonical" href="https://yashb98.github.io/writing/{slug}.html">
  <link rel="icon" href="../favicon.svg" type="image/svg+xml">
  <link rel="stylesheet" href="../styles.css">
  <link rel="stylesheet" href="../assets/writing.css">
  <script src="../assets/writing.js" defer></script>
</head>
<body class="field-note">
  <a class="skip" href="#article">Skip to article</a>
  <nav class="mast frame" aria-label="Primary">
  <a href="../index.html" class="brand"><img src="../assets/yash.jpg" alt="" width="40" height="40">Yash Bishnoi</a>
  <div class="navwrap"><div class="navset"><a href="../index.html#inference">Inference</a><a href="../index.html#writing">Writing</a><a href="../research.html">Research</a><a href="../index.html#background">About</a><a href="#contact">Contact</a></div>
  <a class="cv" href="../assets/Yash_Bishnoi_CV.pdf">CV (PDF) <span aria-hidden="true">↗</span></a></div>
</nav>
  <main class="note-layout" id="article" tabindex="-1">
    <aside class="note-margin">
      <a class="all-notes" href="../index.html#writing">← All writing</a>
      <nav aria-label="On this page" class="chapters">
        <p>In this article</p>
        {contents}
        <a class="to-top" href="#article">Back to top ↑</a>
      </nav>
    </aside>
    <article class="article">
      <header class="note-head">
        <p><span>{topic}</span> <time datetime="{iso}">{published}</time></p>
        <h1>{title}</h1>
        <details class="contents-small">
          <summary>In this article</summary>
          <nav aria-label="Article sections">{contents}</nav>
        </details>
      </header>
{body}
      <nav class="next-note" aria-label="Further reading">
        <span>Read next</span>
        <a href="{nextslug}.html">{nexttitle} →</a>
      </nav>
    </article>
  </main>
  <dialog class="view-diagram" aria-labelledby="enlarged-title">
    <header>
      <b id="enlarged-title">Diagram</b>
      <button type="button" data-zoom>Zoom in</button>
      <button type="button" data-close>Close</button>
    </header>
    <div class="pan" tabindex="0"><img alt=""></div>
    <p></p>
  </dialog>
<footer class="frame contact" id="contact">
 <a href="mailto:bishnoiyash274@gmail.com" class="address">bishnoiyash274@gmail.com</a> <button class="copy-email" type="button" hidden>Copy email</button><span class="copy-status" role="status"></span>
 <nav class="footnav" aria-label="Contact links"><a href="../assets/Yash_Bishnoi_CV.pdf">CV (PDF)</a><a href="../call.html">Suggest a call time</a><a href="https://github.com/yashb98">GitHub ↗</a><a href="https://www.linkedin.com/in/yash-bishnoi/">LinkedIn ↗</a><a href="https://huggingface.co/bishnoiyash">Hugging Face ↗</a><a href="https://www.kaggle.com/yashbishnoi98">Kaggle ↗</a></nav>
</footer>
  <script src="../script.js" defer></script>
</body>
</html>
"""


def parse(path):
    _, front, body = path.read_text().split("---\n", 2)
    fields = dict(re.findall(r'^(\w+): "(.*)"$', front, flags=re.M))
    return fields, body


NOTES = json.loads((ROOT / "scripts/notebook.json").read_text())


def drawing(slug, number):
    meta = NOTES[slug]["figures"][number - 1]
    title = html.escape(meta["title"], quote=True)
    alt = html.escape(meta["alt"], quote=True)
    caption = html.escape(meta["caption"])
    source = f"../assets/notebook/{slug}-{number}.png"
    assert (ROOT / "writing" / source).is_file(), source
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


def code_lines(source):
    """Keep line breaks in the copy text. Indent only visual continuations."""
    lines = []
    for text in source.splitlines(keepends=True):
        row = text.rstrip("\n")
        indent = min(len(row) - len(row.lstrip()) + 2, 10)
        end = "\n" if text.endswith("\n") else ""
        lines.append(f'<span class="py-line" style="--hang:{indent}ch">{highlighted(row)}</span>{end}')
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
        activity = example(info) if count == info["example"]["after"] else ""
        return (f'<div class="snippet" id="code-{count}"><div class="snippet-label">'
                f'<span>{label}</span><button type="button" hidden aria-live="polite">Copy code</button></div>'
                f'<pre tabindex="0" aria-label="{label}"><code class="language-python">'
                f'{code_lines(source)}</code></pre></div>{activity}')

    article = re.sub(r'<pre><code class="language-python">(.*?)</code></pre>', codeblock, article, flags=re.S)
    assert count == len(info["code"]), f"Check code labels for {slug}"
    article = re.sub(r"<table>.*?</table>", format_table, article, flags=re.S)
    return article, "\n".join(links)


def build(path):
    fields, body = parse(path)
    slug = path.stem
    day = date.fromisoformat(fields["date"])
    article, contents = render(slug, body)
    order = list(NOTES)
    nextslug = order[(order.index(slug) + 1) % len(order)]
    nexttitle = parse(ROOT / "content" / (nextslug + ".md"))[0]["title"]
    page = PAGE.format(
        title=html.escape(fields["title"]),
        summary=html.escape(fields["summary"], quote=True),
        slug=slug, topic=html.escape(NOTES[slug]["topic"]),
        iso=fields["date"], published=f"{day.day} {day:%B %Y}",
        body=article, contents=contents, nextslug=nextslug, nexttitle=html.escape(nexttitle),
    )
    (ROOT / "writing" / f"{slug}.html").write_text(page)


def main():
    (ROOT / "writing").mkdir(exist_ok=True)
    for path in sorted((ROOT / "content").glob("*.md")):
        build(path)


if __name__ == "__main__":
    main()
