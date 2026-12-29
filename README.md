# Yash Bishnoi · LLM Inference Engineer

I work on CUDA graph updates in SGLang, measure latency and throughput with vLLM, and debug multi-GPU serving.

[Portfolio](https://yashb98.github.io/) · [Contribution log](https://yashb98.github.io/contributions.html) · [GB10 serving results](https://yashb98.github.io/vllm-gb10.html)

GitHub Pages serves the checked-in static files from the root of `main`. No server-side build is required.

[Serving client and offline timing verification](evidence/vllm/README.md) · [Four TorchDynamo changes](writing/torchdynamo.html) · [Training research](research.html)

## Verify the vLLM benchmark

The [benchmark repository](https://github.com/yashb98/llm-inference-benchmarks) contains the [client](https://github.com/yashb98/llm-inference-benchmarks/blob/main/benchmark.py), [11 measured settings](https://github.com/yashb98/llm-inference-benchmarks/blob/main/vllm-gb10.csv) and [636 timing pairs](https://github.com/yashb98/llm-inference-benchmarks/blob/main/vllm-gb10-timings.csv). From its root, or from [`evidence/vllm/`](evidence/vllm/) in this site, use Python 3.9 or newer to run the offline checks.

```sh
python3 check.py
python3 -m unittest -v
python3 benchmark.py
```

The checker verifies throughput and latency percentiles. The client defaults to synthetic scoring examples. For a new measurement with your own screenshots, see the [live run guide](https://github.com/yashb98/llm-inference-benchmarks/blob/main/docs/live-run.md).

To refresh the downloadable kit after a client change, run `python3 scripts/sync_vllm_kit.py ../llm-inference-benchmarks` with the benchmark checkout next to this site. The script copies only the listed public files and checks the summary against the chart data.

## Editing

| Area | Authoritative files |
| --- | --- |
| Homepage, navigation, availability, experience | `scripts/home.tpl`, `scripts/listings.py` and `assets/collection.css` |
| Contribution status, test evidence and links | `contributions.html` |
| DeepSeek-V3 kernel | `content/deepseek-v3-paged-attention.inc` and `data/b200-summary.csv` |
| vLLM serving experiment | `content/vllm-gb10.inc` and `data/vllm-gb10.csv`. Keep the table, embedded comparison rows, kit and aggregate figures in sync. Run `python3 evidence/vllm/check.py` after changes. |
| Chart | Edit `research.html` and `data/results.json`, then run the chart generator. |
| Articles | Edit the eight Markdown posts or the three interactive `.inc` files in `content/`. Their shared template is `scripts/article.tpl`. Add matching 1200 × 630 social cards to `assets/`. |
| Illustrated notes | The figure captions, alt text, code labels, and worked examples live in `scripts/notebook.json` and `scripts/case-figures.json`. Use `scripts/catalogue.py` for summaries, reading paths, verification instructions and related articles. The drawings are high-resolution PNGs in `assets/notebook/`. The layout and browser controls are in `assets/writing.css` and `assets/writing.js`. |
| Contact | `call.html` and `script.js`. This form opens a draft in the visitor’s email app. |
| Design and interactions | `styles.css`, `script.js` and `favicon.svg` |
| Public assets | `assets/Yash_Bishnoi_CV.pdf`, portrait, link preview images and `assets/notebook/` |

## Rebuild and preview

Tested with Python 3.12, Markdown 3.10.2 and Beautiful Soup 4.14.3. Run from the repository root. Keep the virtual environment outside the published directory.

```sh
python3 -m venv ../portfolio-env
. ../portfolio-env/bin/activate
python3 -m pip install Markdown==3.10.2 beautifulsoup4==4.14.3
python3 scripts/render_results.py
python3 scripts/build_writing.py
python3 scripts/check_site.py
python3 evidence/examples/worked_examples.py | diff - evidence/examples/expected-output.txt
git diff --check
git diff -- research.html writing/
python3 -m http.server 8000 --bind 127.0.0.1
```

Open [the local site](http://127.0.0.1:8000/). On a clean checkout the generators should produce no diff. When updating a page, review and commit the corresponding generated files. The checker uses only the standard library and verifies local paths, anchors, duplicate IDs, social images and aggregate totals. It does not contact external services.

Atkinson Hyperlegible Next is bundled locally under the [SIL Open Font License](assets/fonts/OFL.txt).

## Illustrated notes

Each standalone `{{figure:1}}` marker in a post takes the next matching figure from its notebook entry. Number figures in order and give each Python block a label in the same entry. Use “Python example” for self-contained standard-library snippets. Excerpts and pseudocode carry separate labels. A worked example lists its options, results and explanations under `example`. Its `after` value is the one-based code block number. The page displays every option if JavaScript is disabled.

The static HTML contains the full article, links and accessible descriptions. The browser adds diagram zoom, copy controls, a section indicator and a switch between precomputed examples. No external scripts or model requests are required.

The writing build also regenerates `index.html`, `writing/index.html`, `feed.xml`, `sitemap.xml` and the offline examples. Reading time uses 210 words a minute, including code and captions. Change the saved expectations only after reviewing the output. The deadline explorer uses `scripts/budget.py` to read the timing pairs in `evidence/vllm/` and the aggregate CSV. It compares integer microseconds against an inclusive deadline, keeping on-time counts separate from overall correctness. The generated `assets/budget-data.js` loads from disk with no API calls.

## Before publishing

- Check the mobile and desktop layouts, chart filters, keyboard tabs and skip links. Try the contact flow without sending a test email.
- Verify open and draft statuses against GitHub. Separate authored changes, co-authorship, development-fork merges and upstream landings. Update the review date only after checking.
- Test external evidence while signed out. Link public materials and label historical leaderboard snapshots with their dates.
- Check both CV links and contact information. Publish the public PDF, aggregate measurements and any separately approved timing-only records. Keep editable CV source, raw traces and private run records outside the site.
