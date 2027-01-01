"""Shared listings and discovery metadata. Everything also works under file://."""
from datetime import datetime, timezone
from email.utils import format_datetime
from html import escape as esc
from pathlib import Path
import xml.etree.ElementTree as ET
import catalogue as cat
import budget

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://yashb98.github.io/"
BUDGET_ASSETS = """<link rel="stylesheet" href="assets/budget.css">
  <script defer src="assets/budget-data.js"></script>
  <script defer src="assets/budget.js"></script>"""
FEATURED = {
    cat.COUNTER: "I replaced two full memory reports with two direct lookups. On call 33, the faster check still caught the unsafe allocation.",
    cat.STALE: "I made two H200s rebuild a stale recording. The output matched a fresh run at all seven positions I tested.",
    cat.VLLM: "I timed 636 attempts. With four requests in flight at 896 px, all 64 direct BF16 responses took over 1.2 s."
}
BLURBS = {
    cat.WAITS: "The four longest waits went down in one replay. The fifth went from 1.415 seconds to 5.751.",
    cat.TIMINGS: "Rebuilding took 15 ms. Patching took 20. Why did I want the planner to ignore those timings?",
    cat.SCAN: "I saved a graph search. Would anyone waiting for a reply notice?",
    cat.STALE: "I changed the model, reloaded the graph and got yesterday’s answers at all seven positions.",
    cat.COUNTER: "How a single lookup cut update time by 74.7% without weakening a safety check.",
    cat.VLLM: "Four requests at once yielded 2.8× as many correct clicks per second. Try a deadline on the same data.",
    cat.HELION: "The GPU could run FP8 arithmetic. A borrowed H100 setting still made the test fail before launch.",
    cat.PAGED: "Why I gave long prefixes lower block IDs and moved neighbouring cache pages together.",
    cat.GEMM: "Two extra rows changed how much time I could save with a different 4-bit kernel.",
    cat.TORCH: "A counter inside a hash function exposed a difference between compiled and ordinary Python.",
    cat.LOSS: "Where a huge table of next-token scores came from, and how much memory a fused calculation saved.",
    cat.SCORE: "A four-token example explains how changing the scoring rules created an apparent training win.",
    cat.SHUFFLE: "How one line of code scrambled a 50/50 mixture of training data, plus six other checks on the study.",
}
PATH_INTRO = {
    "runtime": "Measure the wait for a reply. Follow an update into the runtime and check that every worker agrees.",
    "hardware": "Follow a prompt into the GPU, choose a kernel that fits, then check what the compiler actually ran.",
    "experiments": "Trace a large allocation, inspect the data and check that a comparison measures the same thing twice.",
}


def featured(items):
    parts = []
    for slug, summary in FEATURED.items():
        n = items[slug]
        sources = ' '.join(n['links'][:2])
        if slug == cat.STALE:
            sources = n['links'][0] + ' <a href="contributions.html#sglang-cuda-graph-archives">Prototype notes</a>'
        parts.append(f"""<article>
          <a href="{n['path']}" class="investigation">
            <img width="720" height="423" loading="lazy" alt="" src="assets/notebook/{slug}-1.png">
            <span>{esc(n['topic'])} · {n['minutes']} min read</span>
            <h3>{esc(n['title'])}</h3>
          </a>
          <p>{esc(summary)}</p>
          <div class="sources"><a href="{n['path']}">Read →</a>{sources}</div>
        </article>""")
    return '<div class="investigations">' + "\n".join(parts) + '</div>'


def reading(items):
    rows = []
    for slug in [cat.WAITS,cat.TIMINGS,cat.COUNTER,cat.STALE,cat.VLLM,cat.SCAN,cat.GEMM,cat.PAGED,cat.HELION,
                 cat.TORCH,cat.LOSS,cat.SCORE,cat.SHUFFLE]:
        n = items[slug]
        rows.append(f"""<li><a href="{n['path']}"><small>{esc(n['topic'])}</small>
        <span>{esc(n['title'])}</span><em>{n['minutes']} min</em></a></li>""")
    return '<ul class="reading">' + "\n".join(rows) + '</ul>'


def collection(items):
    nav, sections = [], []
    for key, title, slugs in cat.PATHS:
        nav.append(f'<a href="#{key}">{esc(title)} ↓</a>')
        entries = []
        for slug in slugs:
            n = items[slug]
            entries.append(f"""<li>
              <a class="entry" href="../{n['path']}">
                <img src="../assets/notebook/{slug}-1.png" alt="" loading="lazy">
                <div><small>{esc(n['topic'])} · {n['minutes']} min read</small>
                  <h3>{esc(n['title'])}</h3><p>{esc(BLURBS[slug])}</p>
                  <b>{esc(n['tag'])}</b></div>
                <span aria-hidden="true">↗</span>
              </a>
            </li>""")
        sections.append(f"""<section class="shelf" id="{key}">
          <header><h2>{esc(title)}</h2><p>{esc(PATH_INTRO[key])}</p><a href="#catalogue">Back to topics ↑</a></header>
          <ol>{''.join(entries)}</ol></section>""")
    layout = (ROOT / 'scripts/article.tpl').read_text()
    mast = '<nav class="mast frame"' + layout.split('<nav class="mast frame"')[1].split('<main')[0]
    footer = '<footer' + layout.split('<footer')[1]
    desc = 'Illustrated engineering articles by Yash Bishnoi about LLM inference, GPU kernels and model evaluation. Includes code, tests and measurements.'
    return f"""<!doctype html>
<html lang="en-GB">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Technical writing · Yash Bishnoi</title>
<meta name="description" content="{desc}">
<meta property="og:title" content="Engineering notes by Yash Bishnoi">
<meta property="og:type" content="website">
<meta property="og:description" content="{desc}">
<meta property="og:image" content="{BASE}assets/request.png">
<meta property="og:url" content="{BASE}writing/">
<link rel="canonical" href="{BASE}writing/">
<link rel="alternate" type="application/rss+xml" title="Engineering notes" href="../feed.xml">
<link rel="icon" href="../favicon.svg" type="image/svg+xml">
<link rel="stylesheet" href="../styles.css"><link rel="stylesheet" href="../assets/collection.css">
</head>
<body>
<a class="skip" href="#catalogue">Skip to topics</a>
{mast.format(base="../").rstrip()}
<main class="frame shelves" id="catalogue">
  <header class="library-title">
    <div><p class="eyebrow">{len(items)} articles · {len(items)*3} diagrams</p>
    <h1>Technical writing</h1>
    <p>I write about what I changed, what broke and how I checked the result. Start with a serving decision or follow one of the three paths below.</p></div>
    <div class="sources"><a href="../vllm-gb10.html#budget">Try the benchmark →</a><a href="../feed.xml">RSS feed</a></div>
  </header>
  <nav class="paths" aria-label="Reading paths">{' '.join(nav)}</nav>
  {''.join(sections)}
</main>
{footer.format(base="../")}"""


def feeds(items):
    xml = ET.Element('rss', version='2.0')
    channel = ET.SubElement(xml,'channel')
    ET.SubElement(channel,'title').text = 'Yash Bishnoi · Engineering notes'
    ET.SubElement(channel,'link').text = BASE + 'writing/'
    ET.SubElement(channel,'description').text = 'Illustrated notes on serving, GPU kernels and evaluation.'
    ET.SubElement(channel,'language').text = 'en-GB'
    for n in sorted(items.values(), key=lambda v:v["date"], reverse=True):
        item = ET.SubElement(channel,'item')
        for prop, text in [('title',n['title']), ('link',BASE+n['path']), ('guid',BASE+n['path']),
                           ('description',n['summary']), ('category',n['topic']),
                           ('pubDate',format_datetime(datetime.fromisoformat(n['date']).replace(tzinfo=timezone.utc),usegmt=True))]:
            ET.SubElement(item,prop).text = text
    urls = ET.Element("urlset", xmlns="http://www.sitemaps.org/schemas/sitemap/0.9")
    for page in ['', 'writing/', 'research.html', 'contributions.html', 'call.html'] + [n['path'] for n in items.values()]:
        ET.SubElement(ET.SubElement(urls, 'url'), 'loc').text = BASE + page
    for path, tree in [('feed.xml', xml), ('sitemap.xml', urls)]:
        ET.indent(tree)
        ET.ElementTree(tree).write(ROOT / path, encoding='utf-8', xml_declaration=True)


def write(items):
    home = (ROOT / 'scripts/home.tpl').read_text()
    for name, value in dict(count=str(len(items)), featured=featured(items), reading=reading(items),
                            budget_assets=BUDGET_ASSETS, budget=budget.render()).items():
        home = home.replace('{{'+name+'}}', value)
    (ROOT / 'index.html').write_text(home)
    (ROOT / 'writing/index.html').write_text(collection(items))
    feeds(items)
