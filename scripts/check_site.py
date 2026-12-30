"""Check this static site locally. Run from any working directory."""
import csv
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from math import isclose
from pathlib import Path
from urllib.parse import unquote, urljoin, urlsplit

ROOT = Path(__file__).resolve().parents[1]
ORIGIN = "https://yashb98.github.io/"


class Page(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.ids = set()
        self.links = []
        self.path = path
        self.feed(path.read_text(encoding="utf-8"))

    def handle_starttag(self, tag, attrs):
        attr = dict(attrs)
        if "id" in attr:
            assert attr["id"] not in self.ids, (self.path, attr["id"])
            self.ids.add(attr["id"])
        for key in ("href", "src"):
            if key in attr:
                self.links.append(attr[key])
        if attr.get("property") == "og:image":
            self.links.append(attr["content"])


def main():
    pages = {path.relative_to(ROOT).as_posix(): Page(path)
             for path in ROOT.rglob("*.html") if not any(
                 part.startswith(".") for part in path.relative_to(ROOT).parts)}
    posts = {name for name,page in pages.items() if 'verification' in page.ids}
    sources = {f"writing/{p.stem}.html" for p in (ROOT / "content").glob("*.md")}
    sources.update(f"{p.stem}.html" for p in (ROOT / "content").glob("*.inc"))
    assert posts == sources, posts ^ sources
    assert all({"figure-1", "figure-2", "figure-3"} <= pages[name].ids for name in posts)
    feed = ET.parse(ROOT / "feed.xml").findall("./channel/item")
    assert len(feed) == len(posts)
    assert {item.findtext("link") for item in feed} == {ORIGIN+p for p in posts}
    urls = {x.text for x in ET.parse(ROOT / 'sitemap.xml').findall('.//{*}loc')}
    assert urls == {ORIGIN + path.removesuffix("index.html") for path in pages}
    count = 0
    for name, page in pages.items():
        for href in page.links:
            link = urlsplit(urljoin(ORIGIN + name, href))
            if link.hostname != urlsplit(ORIGIN).hostname:
                continue
            target = unquote(link.path).lstrip("/")
            if link.path.endswith("/"):
                target += "index.html"
            assert (ROOT / target).is_file(), (name, href)
            if link.fragment:
                assert unquote(link.fragment) in pages[target].ids, (name, href)
            count += 1
    with (ROOT / "data/vllm-gb10.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 11
    assert sum(int(r["attempts"]) for r in rows) == 636
    assert sum(int(r["model_calls"]) for r in rows) == 700
    for row in rows:
        assert isclose(int(row["correct"]) / float(row["wall_s"]),
                       float(row["correct_per_s"]), abs_tol=1e-6)
    with (ROOT / "data/b200-summary.csv").open(newline="") as f:
        runs = list(csv.DictReader(f))
    assert len(runs) == 2 and all(r["passed"] == r["total"] == "38" for r in runs)
    print(f"Passed {len(pages)} pages, {count} local references and both datasets.")


if __name__ == "__main__":
    main()
