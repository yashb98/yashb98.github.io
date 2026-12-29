<p>I gave a vision model a screenshot and asked it to find a button. If a person is waiting, I care about the pause before the click. If a whole queue of screenshots is waiting, I care about how many the model gets right in a minute.</p>
<p>For my 1 December 2026 benchmark, I ran the same 32 tasks twice per direct setting with Qwen3-VL-8B-Instruct on a single NVIDIA GB10. I used a small <a href="https://github.com/yashb98/llm-inference-benchmarks/blob/main/benchmark.py">client</a> to send requests to vLLM and time the replies. The scoring rule stayed the same across runs.</p>
<h2 id="results">How can a faster batch feel slower?</h2>
<p>With the longer side of each screenshot capped at 896 pixels, one worker found 52 targets in 64 attempts. Four workers also found 52. With four requests in flight, the whole job finished in about 23 seconds instead of 64.</p>
{{figure:1}}
<p>Now follow the slowest few requests. Sort 64 completion times from shortest to longest. The 61st value is the 95th percentile, or p95. It rose from 1.021 to 1.595 seconds. Sharing the GPU let the system finish more useful work per second while individual requests waited longer.</p>
<p>Try changing the concurrency or the checkpoint. BF16 and FP8 describe how the model weights are stored. The first-text clock stops at the first nonempty response text. The completion clock keeps running until the stream ends.</p>
<div id="compare-runs">
<label hidden="">Compare two runs
            <select aria-label="Compare two runs">
<option value="0">BF16 · 896 px · 1 vs 4 requests</option>
<option value="1">FP8 · 896 px · 1 vs 4 requests</option>
<option value="2">BF16 · 448 px · 1 vs 4 requests</option>
<option value="3">FP8 · 448 px · 1 vs 4 requests</option>
<option value="4">BF16 · 896 px · Prefix cache off vs on</option>
<option value="5">896 px · BF16 vs FP8 · 4 in flight</option><option value="6">896 px · BF16 vs FP8 · 1 in flight</option></select>
</label>
<script type="application/json">{{data}}</script><figure class="comparison">
<figcaption>BF16 · 896 px · 32 targets replayed twice</figcaption>
<h3>Correct clicks per second</h3>
<div><span>1 in flight</span><i style="--size:35.91%"></i><strong>0.808</strong></div>
<div><span>4 in flight</span><i style="--size:100%"></i><strong>2.249</strong></div>
<h3>Completion time at the 95th percentile</h3>
<div><span>1 in flight</span><i style="--size:64.01%"></i><strong>1.02 s</strong></div>
<div><span>4 in flight</span><i style="--size:100%"></i><strong>1.60 s</strong></div>
</figure><output aria-live="polite"></output></div>
<p>Each comparison uses the same targets on both sides. The prefix experiment uses a different prompt and 30 targets. Each metric has its own scale.</p>
<h2 id="deadlines">Which run meets a deadline?</h2>
<p>Suppose the interface gives the model 1.2 seconds. In this sample, even the fastest response in the four-worker BF16 run took more than that. All 64 four-worker FP8 responses came in under the deadline. Change the deadline to see when the choice gets harder.</p>
{{figure:2}}
{{budget}}
<p>For a queue, I’d start with the 896 px FP8 run at four requests in flight. For an interactive tool I’d test that choice on new screenshots, recording the time and correctness of each click together. The published timings alone cannot tell me which individual clicks were right.</p>
<h2 id="scoring">What counts as a click?</h2>
<p>Each target has a rectangle around it. A prediction inside the box or on its edge counts as one hit. A missing or invalid coordinate is a miss. I divide the hits by the time the whole run took, so two workers running together share the same clock.</p>
{{figure:3}}
<p>Shrinking the images to 448 pixels sped up the four-worker BF16 run, but the model found only 13 targets. With one worker at 448 pixels, a second look at a crop raised the score from 14 to 50. That took two model calls per attempt.</p>
<h2 id="settings">All 11 settings</h2>
<p class="lede">The highest measured throughput came from FP8 at 896 px with four requests in flight. It achieved 3.246 correct clicks/s and 51/64 correct. The small sample makes a one-click difference hard to interpret.</p>
<div aria-label="Results across 11 vLLM settings" class="bench-table" role="region" tabindex="0">
<table>
<caption>636 measured attempts · 700 model calls · one GB10</caption>
<thead><tr><th scope="col">Weights and mode</th><th scope="col">Cap (px)</th><th scope="col">In flight</th><th scope="col">Correct</th><th scope="col">Correct/s</th><th scope="col">p95 (s)</th></tr></thead>
<tbody>
<tr><th scope="row">BF16 · Direct</th><td data-label="Cap (px)">896</td><td data-label="In flight">1</td><td data-label="Correct">52/64</td><td data-label="Correct/s">0.808</td><td data-label="p95 (s)">1.021</td></tr>
<tr><th scope="row">BF16 · Direct</th><td data-label="Cap (px)">896</td><td data-label="In flight">4</td><td data-label="Correct">52/64</td><td data-label="Correct/s">2.249</td><td data-label="p95 (s)">1.595</td></tr>
<tr><th scope="row">BF16 · Direct</th><td data-label="Cap (px)">448</td><td data-label="In flight">1</td><td data-label="Correct">14/64</td><td data-label="Correct/s">0.239</td><td data-label="p95 (s)">0.944</td></tr>
<tr><th scope="row">BF16 · Direct</th><td data-label="Cap (px)">448</td><td data-label="In flight">4</td><td data-label="Correct">13/64</td><td data-label="Correct/s">0.790</td><td data-label="p95 (s)">1.061</td></tr>
<tr><th scope="row">FP8 · Direct</th><td data-label="Cap (px)">896</td><td data-label="In flight">1</td><td data-label="Correct">50/64</td><td data-label="Correct/s">1.219</td><td data-label="p95 (s)">0.661</td></tr>
<tr><th scope="row">FP8 · Direct</th><td data-label="Cap (px)">896</td><td data-label="In flight">4</td><td data-label="Correct">51/64</td><td data-label="Correct/s">3.246</td><td data-label="p95 (s)">1.076</td></tr>
<tr><th scope="row">FP8 · Direct</th><td data-label="Cap (px)">448</td><td data-label="In flight">1</td><td data-label="Correct">14/64</td><td data-label="Correct/s">0.397</td><td data-label="p95 (s)">0.581</td></tr>
<tr><th scope="row">FP8 · Direct</th><td data-label="Cap (px)">448</td><td data-label="In flight">4</td><td data-label="Correct">16/64</td><td data-label="Correct/s">1.546</td><td data-label="p95 (s)">0.662</td></tr>
<tr><th scope="row">BF16 · Zoom</th><td data-label="Cap (px)">448</td><td data-label="In flight">1</td><td data-label="Correct">50/64</td><td data-label="Correct/s">0.424</td><td data-label="p95 (s)">1.899</td></tr>
<tr><th scope="row">BF16 · Prefix off</th><td data-label="Cap (px)">896</td><td data-label="In flight">4</td><td data-label="Correct">19/30</td><td data-label="Correct/s">1.308</td><td data-label="p95 (s)">2.115</td></tr>
<tr><th scope="row">BF16 · Prefix on</th><td data-label="Cap (px)">896</td><td data-label="In flight">4</td><td data-label="Correct">19/30</td><td data-label="Correct/s">1.666</td><td data-label="p95 (s)">1.579</td></tr>
</tbody>
</table>
</div>
<p class="fine">Cap is the maximum length of the longer image edge. In flight is the number of concurrent workers. p95 is the time by which 95% of attempts finished. The two prefix rows use a different input and should be compared with each other.</p>
<p class="more"><a download="" href="data/vllm-gb10.csv">All aggregate measurements (CSV)</a></p>
<h2 id="reproduce">Verify the timings</h2>
<p>The <a href="https://github.com/yashb98/llm-inference-benchmarks/blob/main/check.py">checker</a> recalculates throughput from the <a href="https://github.com/yashb98/llm-inference-benchmarks/blob/main/vllm-gb10.csv">11 run summaries</a> and both p95 values per setting from <a href="https://github.com/yashb98/llm-inference-benchmarks/blob/main/vllm-gb10-timings.csv">636 timing pairs</a>.</p>
<p>Clone the <a href="https://github.com/yashb98/llm-inference-benchmarks">benchmark repository</a> or <a download="" href="evidence/vllm/vllm-gb10-kit.zip">download and unzip the kit</a>. From either folder, run these commands offline with Python 3.9 or newer.</p>
<pre><code>python3 check.py
python3 -m unittest -v
python3 benchmark.py</code></pre>
<p>The first command checks the measurements. The <a href="https://github.com/yashb98/llm-inference-benchmarks/blob/main/test_benchmark.py">tests</a> cover scoring, timing and error handling. The last command runs the <a href="https://github.com/yashb98/llm-inference-benchmarks/blob/main/benchmark.py">client</a> on six synthetic examples without contacting a model server.</p>
<p>The timing pairs omit images, prompts, predictions and case identifiers, so you can’t rescore the original clicks. To measure a new workload, follow the <a href="https://github.com/yashb98/llm-inference-benchmarks/blob/main/docs/live-run.md">live run guide</a> with your own screenshots and a local vLLM server.</p>
<div class="artifact">
<div class="sources">
<a download="" href="evidence/vllm/vllm-gb10-timings.csv">636 timing pairs ↓</a>
<a download="" href="evidence/vllm/benchmark.py">Client source ↓</a>
<a download="" href="evidence/vllm/fixture.json">Test fixture ↓</a>
<a download="" href="evidence/vllm/check.py">Checker ↓</a>
</div>
</div>
<h2 id="method">How I ran the test</h2>
<ul>
<li>The direct comparison used two checkpoints, two image caps and two concurrency levels. Each of the eight settings replayed 32 distinct targets twice, giving 512 attempts.</li>
<li>The crop comparison used another 64 attempts on those same 32 targets. Each attempt made two model calls.</li>
<li>The shared-prefix comparison used 30 of the 32 targets once with caching off and once with it on. Two other targets primed each run and were excluded from timing.</li>
<li>Overall, 636 measured attempts produced 700 model calls. All attempts completed without a serving error. Wrong clicks still count as misses. The entire study used 32 distinct targets.</li>
</ul>
<details class="method"><summary>Test conditions</summary>
<p>I served <a href="https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/tree/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b">Qwen3-VL-8B-Instruct in BF16</a> and the <a href="https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-FP8/tree/9cdc6310a8cb770ce18efaf4e9935334512aee45">official FP8 checkpoint</a> with vLLM v0.25.1 on one NVIDIA GB10. The server used bfloat16 as its dtype setting for both checkpoints. FP8 refers to the checkpoint weights. The model-load allocation reported by vLLM was 16.69 GiB for BF16 and 10.31 GiB for FP8. These are startup figures, separate from KV cache capacity and peak system memory.</p>
<p>The following command starts a comparable BF16 server on a compatible GPU host with Docker, NVIDIA container support and model access. It may download large model and container files. Starting a server alone does not reproduce the measured workload.</p>
<pre><code class="language-sh">model=Qwen/Qwen3-VL-8B-Instruct
revision=0c351dd01ed87e9c1b53cbc748cba10e6187ff3b
docker run --rm --gpus all --ipc=host -p 127.0.0.1:8000:8000 \
  vllm/vllm-openai:v0.25.1 "$model" --revision "$revision" \
  --dtype bfloat16 --max-model-len 4096 --max-num-seqs 8 \
  --max-num-batched-tokens 4096 --gpu-memory-utilization 0.5 \
  --mm-processor-cache-gb 0 --limit-mm-per-prompt '{"image":1,"video":0}' \
  --no-enable-prefix-caching
</code></pre>
<p>For FP8 use <code>Qwen/Qwen3-VL-8B-Instruct-FP8</code> at revision <code>9cdc6310a8cb770ce18efaf4e9935334512aee45</code>. For the BF16 cache-on comparison, change the last flag to <code>--enable-prefix-caching</code>.</p>
</details>
<details class="method"><summary>Workload and scoring</summary>
<ol>
<li>I sampled the <a href="https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2/tree/5efbb1f1b5463a575f2eb7bc30fe29e49c15f93c">ScreenSpot-v2 web split</a>, selecting four distinct screenshots per combination of source and target type (text or icon). No screenshot was selected twice within a pass.</li>
<li>I preserved aspect ratio, capped the longer edge at 448 or 896 pixels with Lanczos resampling and encoded RGB JPEG at quality 95 without chroma subsampling. The model processor could resize the image further.</li>
<li>A local client sent streaming requests to the chat completions endpoint using temperature 0, seed 43 and at most 32 generated tokens. Each worker took its next request as soon as the previous one finished. After untimed warm-up, I rotated the order by half the trace for the second pass.</li>
<li>One valid integer coordinate pair in the range 0–1000 counted as a correct click if it fell inside or on the boundary of the annotated rectangle after normalisation. The denominator includes every measured attempt.</li>
<li>In the crop condition the first prediction selected a square with side length 45% of the shorter original dimension, clipped to fit. I resized that crop with the 448-pixel cap, ran the model again and mapped its prediction back to the original frame. All 64 attempts completed both passes.</li>
<li>The prefix comparison added the same text guide before distinct images. Treat the cache-on and cache-off rows as a pair. The input differs from the direct matrix.</li>
</ol>
</details>
<details class="method"><summary>Timing and limitations</summary>
<p>The denominator for correct clicks per second is the sum of elapsed wall times of the timed passes. This accounts for workers operating concurrently. First-content time runs from request start to the first nonempty streamed text. Completion ends at stream completion. The crop measurement includes both calls and crop preparation, with first content measured on the first call. P95 uses the observation at rank <code>ceil(0.95 × n)</code> after sorting completed durations from shortest to longest.</p>
<p>This small, fixed sample measures a single machine with a closed-loop client. Two passes over 32 targets do not constitute 64 independent quality examples. The prefix rows have only 30 observations each. Treat small accuracy differences and tail latency as descriptive. A larger held-out set and separate repeated runs would help establish how well the results generalise.</p>
<p>The aggregate CSV supports checking counts, throughput and reported comparisons. The separate timing file lets you recompute the percentiles. It omits the inputs, outputs and case IDs, so it cannot reconstruct the prompts or independently check the original clicks.</p>
</details>
<details class="method"><summary>Check the arithmetic locally</summary>
<p>Save the CSV and run this from the same folder with Python 3.9 or newer. It reads only the aggregate measurements and needs no model or GPU.</p>
<pre><code class="language-sh">python3 - &lt;&lt;'PY'
import csv
from math import isclose

with open("vllm-gb10.csv", newline="") as file:
    rows = list(csv.DictReader(file))

assert len(rows) == 11
assert sum(int(r["attempts"]) for r in rows) == 636
assert sum(int(r["model_calls"]) for r in rows) == 700
for r in rows:
    assert int(r["attempts"]) == int(r["distinct_targets"]) * int(r["passes"])
    rate = int(r["correct"]) / float(r["wall_s"])
    assert isclose(rate, float(r["correct_per_s"]), abs_tol=0.000001)
    if (r["mode"], r["checkpoint"], r["long_edge_cap_px"]) == ("direct", "BF16", "896"):
        print(r["concurrency"], round(rate, 3), r["p95_completion_s"])
PY
</code></pre>
</details>
