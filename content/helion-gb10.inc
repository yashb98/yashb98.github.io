<p>My GPU could do the arithmetic. Why did the test stop before it ran a single multiplication?</p>
<p>Helion generates GPU programs called kernels. Its FP8 test checked that my GB10 could work with 8-bit floating-point numbers. The kernel also needed somewhere to keep its intermediate results. That second requirement stopped the launch.</p>
<h2 id="gb10">A limit that applies to each block</h2>
<p>A block is a team of GPU threads. Each team gets a small, fast workspace called shared memory. A machine can have plenty of memory overall and still have too little of this particular kind for one block.</p>
{{figure:1}}
<p>The two matrix shapes in the test asked for slightly different amounts. Here’s a check you can run without a GPU. Each line of output tells you how many bytes the configuration exceeded the limit by.</p>
<pre><code class="language-python">limit = 101_376
for required in (147_456, 143_360):
    excess = max(0, required - limit)
    print(excess)  # 46080, then 41984
</code></pre>
<p>Both requests are too large. The larger one sets the minimum capacity the original test needs.</p>
<h2 id="fallback">Where did those settings come from?</h2>
<p>Helion looks for a table of choices tuned for the current GPU. When the file for GB10, called sm121, was missing, the loader eventually found one for H100, called sm90. The H100 could afford a bigger workspace.</p>
{{figure:2}}
<p>I made two changes. First I guarded the original test so it only runs on hardware with enough memory. Then I tuned a GB10 configuration for the two matrix shapes, 16 × 4096 × 4096 and 64 × 2048 × 2048. Both fit with one configuration.</p>
<h2 id="walkthrough">What did the skipped test prove?</h2>
<p>A green test report told me the guard worked. To check the arithmetic, I had to run the new kernel. I bypassed the guard for a separate comparison with the FP32 reference and measured a maximum error of 0.0 on these two shapes.</p>
{{figure:3}}
<p>Step through the original failure, the fallback, the two changes and the numerical check.</p>
<div class="fix" data-stepper="">
<div aria-label="Stages of the fix" class="fix-tabs" hidden="" role="tablist">
<button aria-controls="fix-1" aria-selected="true" id="fix-tab-1" role="tab" type="button">The failure</button>
<button aria-controls="fix-2" aria-selected="false" id="fix-tab-2" role="tab" tabindex="-1" type="button">The cause</button>
<button aria-controls="fix-3" aria-selected="false" id="fix-tab-3" role="tab" tabindex="-1" type="button">The fix</button>
<button aria-controls="fix-4" aria-selected="false" id="fix-tab-4" role="tab" tabindex="-1" type="button">The proof</button>
</div>
<section aria-labelledby="fix-tab-1" class="fix-panel" id="fix-1" role="tabpanel">
<h3>A test fails with an out-of-resources error</h3>
<p><code>test_scaled_mm</code> failed on my GB10 before a single kernel could run.</p>
<pre><code>OutOfResources: out of resource: shared memory,
Required: 147456, Hardware limit: 101376.</code></pre>
<div aria-label="The kernel needed 147,456 bytes of shared memory and the GB10 limit is 101,376 bytes." class="meter" role="img">
<div class="meter-limit" style="left:63.36%"><span>GB10 limit, 101,376 bytes</span></div>
<div class="meter-row"><span>Needed</span><i style="width:92.16%"></i><b>147,456 bytes</b></div>
</div>
</section>
<section aria-labelledby="fix-tab-2" class="fix-panel" id="fix-2" role="tabpanel">
<h3>The loader chose an H100 configuration</h3>
<p>GB10 had no heuristic file of its own, so the loader fell back to the sm90 file, whose configs were tuned on H100 with 227 KB of shared memory per block. The test checked for FP8 support but not for shared memory, so it ran a config that could never launch.</p>
</section>
<section aria-labelledby="fix-tab-3" class="fix-panel" id="fix-3" role="tabpanel">
<h3>Two changes</h3>
<p>First, I guarded the test with the existing shared-memory check at 147,456 bytes, so it skips on smaller GPUs, GB10 included, and H100-class hardware still runs it.</p>
<p>Second, I generated an sm121 heuristic file on the GB10 for the two test shapes. One config covers both, at most 1.02× slower than the best per-shape config, and it fits the limit. I tuned only the two shapes in the correctness test.</p>
</section>
<section aria-labelledby="fix-tab-4" class="fix-panel" id="fix-4" role="tabpanel">
<h3>How I checked the guard and the new configuration</h3>
<dl class="fix-stats">
<div><dt>Before, on GB10</dt><dd>2 failed</dd></div>
<div><dt>After, on GB10, with the test skipped</dt><dd>0 failed</dd></div>
<div><dt>New heuristic against fp32, run with the guard bypassed</dt><dd>0.0 max error</dd></div>
</dl>
<p>It <a href="https://github.com/pytorch/helion/pull/3415">merged on 20 August 2026</a>. The wider problem is in <a href="https://github.com/pytorch/helion/pull/4097">Helion #4097</a>, which is under review. On a GB10 with only the sm90 file, 19 of 24 decode shapes failed at first launch.</p>
</section>
</div>
<p>For the next device I’d start with both questions. Can the hardware execute the instructions, and can each block fit everything it needs?</p>
