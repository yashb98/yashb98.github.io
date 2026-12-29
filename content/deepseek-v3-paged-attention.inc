<p>Imagine reading the first word of a prompt. There’s no earlier text to look back at. By the last word, every earlier word is available. On a GPU that uneven workload can leave one group of threads busy while others have already finished.</p>
<p>I built a CUDA kernel for DeepSeek-V3 prompt processing, also called prefill. For NVIDIA’s <a href="https://research.nvidia.com/benchmarks/sol-execbench/kernel/228">benchmark task</a> #228, I tried two changes to the way the GPU divides the work and moves data.</p>
<h2 id="kernel-design">Start with the longest prefixes</h2>
<p>Attention lets each token look up information about earlier tokens. The model compares a query with stored keys and uses the scores to mix their values. In causal attention a token can see itself and the tokens before it. A tile groups several queries so a block of GPU threads can work on them together.</p>
{{figure:1}}
<p>I assigned lower block IDs to the tiles with the longest visible prefixes. That gives the heavy work an earlier opportunity to run. CUDA doesn’t guarantee that these blocks start first, so I timed the full kernel.</p>
<pre><code>// Simplified tile mapping for one sequence.
// Each tile keeps its original causal boundary.
int query_tile = tile_count - 1 - local_block;
int query_start = query_tile * rows_per_tile;
int prefix_end = min(query_start + rows_per_tile, prompt_length);</code></pre>
<p>Try four tiles with 16 rows each and 60 prompt tokens. Block zero gets tile three. Its first row is 48 and the end is capped at 60. The last block gets tile zero. Reversing the mapping changes which block does the work. Each query still needs its own causal mask.</p>
<p class="fine">This pseudocode assumes equal query and key lengths. It leaves out batching, edge masking and cache address lookup.</p>
<h2 id="cache-pages">Follow the data into the GPU</h2>
<p>The model reuses keys and values through a KV cache. Think of a page table as a list of addresses. Two successive parts of a prompt might be stored next to each other in GPU memory or a long way apart.</p>
{{figure:2}}
<p>When the addresses were consecutive, I used the GPU’s Tensor Memory Accelerator (TMA) to move data in bulk into a fast workspace called shared memory. The earlier version already fetched page IDs ahead of time and used Blackwell Tensor Cores on longer prompts.</p>
<details class="method"><summary>See the path from cache pages to Tensor Cores</summary>
<img alt="Conceptual data path from KV cache pages to shared memory tiles and Tensor Core operations" class="kernel-map" height="375" src="assets/attention.svg" width="510"/>
<p>The layers show stages of computation. Physical layout and tile size vary.</p></details>
<h2 id="checks">Did the answers stay the same?</h2>
<p>Before timing the kernel on B200, I checked two results on GB10 against a 32-bit floating-point reference. One was the attention output. The other was log-sum-exp, a value that summarises the scores used to normalise the attention weights. Both matter to code that consumes the kernel’s output.</p>
{{figure:3}}
<figure class="comparison">
<figcaption>B200 · Geometric mean latency · Lower is better</figcaption>
<h3>38 workloads, evaluation stack v1.1</h3>
<div><span>5 Dec</span><i style="--size:100%"></i><strong>71.701 µs</strong></div>
<div><span>9 Dec</span><i style="--size:96.36%"></i><strong>69.089 µs</strong></div>
</figure>
<p>The new build took <strong>3.64% less time</strong> than my previous submission. The much larger 28.32× number compares it with NVIDIA’s scoring baseline. The two changes went into the same build, so this experiment cannot assign the gain to either one alone.</p>
<p>These are kernel timings. Scheduling, cache management and the rest of the model still contribute to the time someone waits for a reply. A breakdown by shape would also need separate profiling for bandwidth, occupancy and stalls.</p>
<h2 id="benchmark-timeline">Benchmark timeline</h2>
<p class="lede">Both submissions used an NVIDIA B200 and evaluation stack v1.1. NVIDIA accepted both runs, and each beat the scoring baseline on all 38 workloads. Times are geometric means across the full suite. Ranks are snapshots from the dates shown.</p>
<p class="more">On the <a href="https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/228/B200">public B200 leaderboard</a>, look for the 9 December result with 0.953071 SOL and 0.069089 ms. The rank can move as other submissions arrive. <a download="" href="data/b200-summary.csv">Download both run summaries (CSV)</a></p>
<ol class="timeline">
<li id="b200-115080">
<time class="when" datetime="2026-12-09">9 December 2026</time>
<div class="timeline-role">
<h3>B200 submission #115080</h3>
<p class="role-meta"><strong>0.953071 SOL</strong> · <strong>69.089 µs</strong> · rank 38</p>
<p>I assigned query tiles with longer visible key/value prefixes to lower block IDs and used bulk Tensor Memory Accelerator (TMA) transfers to stage consecutive key/value cache pages. This build reduced geometric-mean latency by <strong>3.64%</strong> across the full suite compared with the 5 December submission. It achieved a 28.32× speedup over NVIDIA’s scoring baseline.</p>
</div>
</li>
<li id="b200-112239">
<time class="when" datetime="2026-12-05">5 December 2026</time>
<div class="timeline-role">
<h3>B200 submission #112239</h3>
<p class="role-meta"><strong>0.949074 SOL</strong> · <strong>71.701 µs</strong> · rank 40</p>
<p>I used Blackwell Tensor Cores for longer prompts and prefetched key/value cache page IDs ahead of the next tile. Prefetching reduced geometric-mean latency by <strong>3.5% across 13 targeted workloads</strong> compared with my prior accepted build. The full run was 27.29× faster than NVIDIA’s scoring baseline.</p>
</div>
</li>
</ol>
<p class="more">A SOL score of 0.5 matches NVIDIA’s scoring baseline. A score of 1.0 matches its estimated hardware limit. <a href="https://research.nvidia.com/benchmarks/sol-execbench/blog/introducing-sol-execbench">NVIDIA’s scoring method</a></p>
