#!/usr/bin/env python3
"""Build the README's two zero-based bar charts from the verified CSVs."""

import argparse
from decimal import Decimal

from check import HERE, check

OUTPUT = HERE / "docs" / "concurrency.svg"


def render():
    measurements = check()
    pair = [measurements["BF16", "direct", "896", workers, "off"] for workers in ("1", "4")]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 318" width="720" height="318"',
           '     role="img" aria-labelledby="title description">',
           '<title id="title">Concurrency on one NVIDIA GB10</title>',
           '<desc id="description">Four workers increased both correct clicks per second and '
           'p95 completion time. Each chart starts at zero and has its own scale.</desc>',
           '<rect width="720" height="318" rx="12" fill="#f4f7f5"/>',
           '<g font-family="Arial, Helvetica, sans-serif" fill="#113d35">']

    def text(x, y, label, size=20, weight=400, anchor="start", colour="#103d35"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'text-anchor="{anchor}" fill="{colour}">{label}</text>')

    def panel(y, title, subtitle, values, scale, suffix):
        text(23, y, title, 24, 700)
        text(697, y, subtitle, 18, 400, "end", "#47625e")
        for i, (label, value) in enumerate(zip(("1 worker", "4 workers"), values)):
            line = y + 41 + 42 * i
            colour = ("#678480", "#006550")[i]
            width = 420 * value / Decimal(scale)
            text(23, line, label)
            svg.append(f'<rect x="144" y="{line - 17}" width="420" height="19" rx="3" fill="#dfe9e5"/>')
            svg.append(f'<rect x="144" y="{line - 17}" width="{width:.2f}" height="19" rx="3" fill="{colour}"/>')
            text(697, line, f"{value:.3f}{suffix}", 23, 700, "end")

    panel(39, "Correct clicks per second", "Higher is better", [v[2] for v in pair], "2.5", "")
    svg.append('<path d="M23 158 H697" stroke="#c5d6d1" stroke-width="1"/>')
    panel(198, "Completion time · p95", "Lower is better", [v[1] for v in pair], "1.75", " s")
    svg.append('</g></svg>')
    return "\n".join(svg) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if the checked-in figure is stale")
    args = parser.parse_args()
    data = render()
    if args.check:
        if not OUTPUT.is_file() or OUTPUT.read_text(encoding="utf-8") != data:
            parser.exit(1, "Figure is out of date. Run python3 plot.py\n")
        print("OK  Chart matches the verified measurements.")
    else:
        OUTPUT.write_text(data, encoding="utf-8")
