#!/usr/bin/env python3
"""Build writing/*.html from the Markdown posts in content/.

Needs the markdown package. Run from the repo root: python3 scripts/build_writing.py
"""
import html
import re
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
</head>
<body>
  <a class="skip" href="#article">Skip to article</a>
  <nav class="mast frame" aria-label="Primary">
  <a href="../index.html" class="brand"><img src="../assets/yash.jpg" alt="" width="40" height="40">Yash Bishnoi</a>
  <div class="navwrap"><div class="navset"><a href="../index.html#inference">Inference</a><a href="../index.html#writing">Writing</a><a href="../research.html">Research</a><a href="../index.html#background">About</a><a href="#contact">Contact</a></div>
  <a class="cv" href="../assets/Yash_Bishnoi_CV.pdf">CV (PDF) <span aria-hidden="true">↗</span></a></div>
</nav>
  <header class="band hero">
    <div class="margin">
      <a href="../index.html#writing">← Writing</a>
      <p class="where"><time datetime="{iso}">{published}</time></p>
    </div>
    <div class="main">
      <h1>{title}</h1>
    </div>
  </header>
  <main id="article" tabindex="-1">
    <section class="band">
      <div class="margin"><p class="caption">Engineering notes</p></div>
      <div class="main article">
{body}
      </div>
    </section>
  </main>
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


def build(path):
    fields, body = parse(path)
    day = date.fromisoformat(fields["date"])
    article = markdown.markdown(body, extensions=["fenced_code", "tables"])
    page = PAGE.format(
        title=html.escape(fields["title"]),
        summary=html.escape(fields["summary"], quote=True),
        slug=path.stem,
        iso=fields["date"],
        published=f"{day.day} {day:%B %Y}",
        body=article,
    )
    (ROOT / "writing" / f"{path.stem}.html").write_text(page)


def main():
    (ROOT / "writing").mkdir(exist_ok=True)
    for path in sorted((ROOT / "content").glob("*.md")):
        build(path)


if __name__ == "__main__":
    main()
