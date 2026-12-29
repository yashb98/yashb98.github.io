# Yash Bishnoi’s portfolio

[Live site](https://yashb98.github.io/) · [Contribution log](https://yashb98.github.io/contributions.html) · [GB10 serving results](https://yashb98.github.io/vllm-gb10.html)

GitHub Pages serves the checked-in static files from the root of `main`. No server-side build is required.

## Editing

| Area | Authoritative files |
| --- | --- |
| Homepage, navigation, availability, experience | `index.html` outside the generated results block |
| Contribution status, test evidence and links | `contributions.html` |
| DeepSeek-V3 kernel | `deepseek-v3-paged-attention.html` and `data/b200-summary.csv` |
| vLLM serving experiment | `vllm-gb10.html` and `data/vllm-gb10.csv`. Keep the table and aggregate figures in sync. |
| Chart | Edit `data/results.json`, then run the chart generator. |
| Articles | Edit Markdown in `content/` and the template in `scripts/build_writing.py`. Rebuild the HTML, update the homepage index, and add a 1200 × 630 PNG matching the article slug in `assets/`. |
| Contact | `call.html` and `script.js`. This form opens a draft in the visitor’s email app. |
| Design and interactions | `styles.css`, `script.js` and `favicon.svg` |
| Public assets | `assets/Yash_Bishnoi_CV.pdf`, portrait, link preview images and `writing/convergence.png` |

## Rebuild and preview

Tested with Python 3.12.2 and Markdown 3.10.2. Run from the repository root. Keep the virtual environment outside the published directory.

```sh
python3 -m venv ../portfolio-env
. ../portfolio-env/bin/activate
python3 -m pip install Markdown==3.10.2
python3 scripts/render_results.py
python3 scripts/build_writing.py
python3 scripts/check_site.py
git diff --check
git diff -- index.html writing/
python3 -m http.server 8000 --bind 127.0.0.1
```

Open [the local site](http://127.0.0.1:8000/). On a clean checkout the generators should produce no diff. When updating a page, review and commit the corresponding generated files. The checker uses only the standard library and verifies local paths, anchors, duplicate IDs, social images and aggregate totals. It does not contact external services.

## Before publishing

- Check the mobile and desktop layouts, chart filters, keyboard tabs and skip links. Try the contact flow without sending a test email.
- Verify open and draft statuses against GitHub. Separate authored changes, co-authorship, development-fork merges and upstream landings. Update the review date only after checking.
- Test external evidence while signed out. Link public materials and label historical leaderboard snapshots with their dates.
- Check both CV links and contact information. Publish only the public PDF and aggregate measurements. Keep editable CV source, raw traces and private run records outside the site.
