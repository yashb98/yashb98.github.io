<!doctype html>
<html lang="en-GB">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Yash Bishnoi · LLM Inference Engineer</title>
  <meta name="description" content="Yash Bishnoi is an LLM inference engineer in Glasgow. Explore SGLang CUDA graph updates, vLLM serving benchmarks, multi-GPU debugging and CUDA kernels.">
  <meta property="og:title" content="Yash Bishnoi · LLM Inference Engineer">
  <meta property="og:description" content="SGLang runtime changes, vLLM throughput and latency benchmarks, and multi-GPU serving on NVIDIA hardware.">
  <meta property="og:type" content="website">
  <meta property="og:url" content="https://yashb98.github.io/">
  <meta property="og:image" content="https://yashb98.github.io/assets/portfolio.png">
  <link rel="canonical" href="https://yashb98.github.io/">
  <link rel="icon" href="favicon.svg" type="image/svg+xml">
  <link rel="stylesheet" href="styles.css">
  <link rel="alternate" type="application/rss+xml" href="feed.xml" title="Yash Bishnoi · Engineering notes">
  <link rel="stylesheet" href="assets/collection.css">
  {{budget_assets}}
  <script src="script.js" defer></script>
</head>
<body>
<a class="skip" href="#content">Skip to work</a>
<nav class="mast frame" aria-label="Primary">
  <a href="index.html" class="brand"><img src="assets/yash.jpg" alt="" width="40" height="40">Yash Bishnoi</a>
  <div class="navwrap"><div class="navset"><a href="index.html#selected-work">Inference</a><a href="writing/index.html">Writing</a><a href="research.html">Research</a><a href="index.html#background">About</a><a href="#contact">Contact</a></div>
  <a class="cv" href="assets/Yash_Bishnoi_CV.pdf">CV (PDF) <span aria-hidden="true">↗</span></a></div>
</nav><main class="frame home" id="content">
  <section class="intro" aria-labelledby="my-role">
    <div class="bio">
      <p class="location"><span></span> Glasgow, UK &nbsp; / &nbsp; Open to full-time roles</p>
      <h1 id="my-role">LLM Inference<br> Engineer<span>.</span></h1>
      <p class="intro-text">I optimise CUDA graph updates in SGLang, benchmark vLLM serving performance and debug inference across multiple GPUs.</p>
      <div class="ctas">
        <a class="solid" href="mailto:bishnoiyash274@gmail.com">Email me <span aria-hidden="true">↗</span></a>
        <a href="https://github.com/yashb98">GitHub <span aria-hidden="true">↗</span></a>
        <a href="#featured">Investigations <span aria-hidden="true">↓</span></a>
      </div>
    </div>
    <a class="art" href="#budget">
      <img src="assets/request.png" width="1440" height="840" alt="Four requests join a queue. The scheduler groups the work into a batch for GPU execution.">
      <span>Explore the vLLM timings <i aria-hidden="true">↓</i></span>
    </a>
  </section>
  <section class="impact" id="selected-work" aria-labelledby="impact-title">
    <div class="row-title"><h2 id="impact-title">Inference results</h2><a href="contributions.html">All contributions →</a></div>
    <div class="metrics">
      <article id="sglang-live-update">
        <h3>SGLang <span>/</span> Runtime</h3><p class="value">74.7% <small>less update time</small></p>
        <p>On GB10 I cut the median time for 100 CUDA graph updates from 35.94 to 9.09 seconds in a development fork.</p>
        <div class="sources"><a href="writing/allocation-counter.html#how-i-timed-it">Timing method</a><a href="https://github.com/Shunkangz/sglang/pull/15">Fork PR #15 ↗</a></div>
      </article>
      <article id="vllm-serving">
        <h3>vLLM <span>/</span> Serving</h3><p class="value" id="gb10-inference">2.8× <small>correct clicks/s</small></p>
        <p>Going from one request to four at once kept the score at 52/64. Completion p95 rose by 574&nbsp;ms on GB10.</p>
        <div class="sources"><a href="#budget">Try a deadline</a><a href="vllm-gb10.html#reproduce">Verify offline</a></div>
      </article>
      <article id="sol-execbench">
        <h3>DeepSeek-V3 <span>/</span> CUDA</h3><p class="value">38/38 <small>workloads</small></p>
        <p>My paged-attention kernel beat NVIDIA’s scoring baseline on every B200 workload in SOL-ExecBench task #228.</p>
        <div class="sources"><a href="deepseek-v3-paged-attention.html">Kernel design</a><a href="data/b200-summary.csv" download>Results CSV ↓</a></div>
      </article>
    </div>
  </section>
  <section class="notebook" id="featured">
    <div class="row-title"><h2>Featured investigations</h2><a href="writing/index.html">All {{count}} articles →</a></div>
    {{featured}}
  </section>
  {{budget}}
  <section class="notebook" id="work">
    <div class="row-title">
      <h2>Selected contributions</h2>
      <nav class="jump" aria-label="Engineering areas"><a href="#inference">Inference</a><a href="#gpu-kernels">GPU kernels</a><a href="#compilers">Compilers</a></nav>
    </div>
    <div id="upstream">
      <section id="inference" class="field">
        <div><span class="num">01</span><h3>Inference systems</h3></div>
        <div class="rows">
          <article><h4><a href="writing/graph-timings.html">Choosing when to rebuild a CUDA graph in SGLang</a></h4>
          <p>I stopped one worker from using timings for two. I also made sure a failed graph check leaves no old workload selected. Two CPU workers agreed on the plan in <strong>12/12 test cases</strong> with fixed timings.</p>
          <div class="sources"><a href="https://github.com/Shunkangz/sglang/pull/16">Merged in fork · #16 ↗</a><a href="writing/graph-timings.html#example">Try the decision</a></div></article>
          <article><h4><a href="writing/one-less-graph-scan.html">Reusing a CUDA graph scan in SGLang</a></h4>
          <p>I cut mean update time by <strong>12.48%</strong> in a separate GB10 experiment. All 6,024 repeated outputs matched. I found no clear change in generation time.</p>
          <div class="sources"><a href="https://github.com/Shunkangz/sglang/pull/11">Merged in fork · #11 ↗</a><a href="writing/one-less-graph-scan.html#did-it-make-the-model-answer-faster">Generation check</a></div></article>
          <article><h4><a href="writing/stale-cuda-graphs.html#making-the-same-failure-happen-on-demand">Testing rollback on two L4s</a></h4><p>I forced an update to fail on each GPU in turn. My regression test verified the maintainer’s coordination fix and all 16 outputs matched after rollback.</p>
          <div class="sources"><a href="https://github.com/Shunkangz/sglang/pull/8">Regression test · Fork #8 ↗</a><a href="contributions.html#sglang-live-update">Revision history</a></div></article>
          <details class="extra"><summary>More inference work</summary>
          <div><a href="vllm-gb10.html">vLLM benchmark · 11 settings</a><p>Compare the model weights, image sizes and concurrency behind 636 measured attempts. <a href="https://github.com/yashb98/llm-inference-benchmarks">Client and data ↗</a></p></div>
          <div id="gemma-4-kv-cache"><a href="https://github.com/vllm-project/compressed-tensors/pull/844">Gemma 4 KV-cache quantisation · Open PR</a><p>I validated FP8 checkpoint reloads across four model variants using each layer’s own attention dimensions.</p></div>
          <div id="espnet-batch-decoding"><a href="https://github.com/espnet/espnet/pull/7133">ESPnet batch decoding · Merged</a><p>Reflecting each clip at its true boundary removed both transcript mismatches in the mini_an4 check on CPU and CUDA.</p></div></details>
        </div>
      </section>
      <section id="gpu-kernels" class="field">
        <div><span class="num">02</span><h3>GPU kernels</h3></div>
        <div class="rows">
          <article id="bitsandbytes-gb10"><h4><a href="writing/4bit-gemm.html">Routing 4-bit matrix multiplies in bitsandbytes</a></h4><p>My dispatch change sent eight GB10 cases to a faster kernel. Speedups ranged from <strong>1.03× to 1.86×</strong> across those shapes.</p>
          <div class="sources"><a href="https://github.com/bitsandbytes-foundation/bitsandbytes/pull/2030">Merged #2030 ↗</a><a href="https://github.com/bitsandbytes-foundation/bitsandbytes/pull/2039">Merged #2039 ↗</a></div></article>
          <article id="helion-fp8-matmul"><h4 id="gb10"><a href="helion-gb10.html">Why an H100 configuration failed on GB10</a></h4><p>A Helion FP8 test requested 147,456 bytes of shared memory. GB10 offers 101,376. I added a launch guard and tuned a configuration for two decode shapes.</p><div class="sources"><a href="helion-gb10.html">Walk through the fix</a><a href="https://github.com/pytorch/helion/pull/3415">Merged #3415 ↗</a></div></article>
        </div>
      </section>
      <section id="compilers" class="field">
        <div><span class="num">03</span><h3>ML compilers</h3></div>
        <div class="rows">
          <article id="torchdynamo-containers"><h4><a href="writing/torchdynamo.html">Keeping compiled Python consistent with eager execution</a></h4><p>In one case, compiled <code>set.pop()</code> called user code twice. Reusing the cached hash restored the expected behaviour. Explore all four changes on PyTorch main.</p>
          <div class="sources"><a href="https://github.com/pytorch/pytorch/commit/075742a095e63acf8bdb6e150f9b8209fc86d81e">OrderedSet ↗</a><a href="https://github.com/pytorch/pytorch/commit/59f3b801525091f62616f715c49846175c74272d">frozenset ↗</a><a href="https://github.com/pytorch/pytorch/commit/45ac6d97ef6f213d22d8e36030bce6210a02bc6b">set.pop() ↗</a><a href="https://github.com/pytorch/pytorch/commit/0df1b168e9701d5b9e52d6e3fb3daf0e945da1a2">Dictionary views ↗</a></div></article>
          <article id="triton-cpu-fusion"><h4><a href="https://github.com/triton-lang/triton-cpu/pull/345">Controlling multiply-add fusion in Triton CPU ↗</a></h4><p>I fixed the CPU backend so disabling implicit fusion leaves explicit <code>tl.fma</code> operations fused.</p></article>
        </div>
      </section>
    </div>
    <p class="end-link"><a href="contributions.html">View the full contribution history, reviews and tests →</a></p>
  </section>
  <section class="notebook" id="writing">
    <div class="row-title"><h2>Technical writing</h2><a href="writing/index.html">Browse by topic →</a></div>
    {{reading}}
    <div class="sources"><a href="writing/index.html">All {{count}} articles →</a><a href="feed.xml">RSS feed</a></div>
  </section>
  <section class="notebook" id="results">
    <div class="row-title"><h2>Research</h2><a href="research.html">Experiments and data →</a></div>
    <div class="studies">
      <article><h3><a href="research.html#results">Training Qwen3 from scratch</a></h3><p>Seven controlled comparisons across three seeds. Explore the effects of data, architecture and optimisation on English text and Python code.</p><a href="https://github.com/yashb98/BuildFromScratch">BuildFromScratch ↗</a></article>
      <article id="interpretability"><h3><a href="research.html#interpretability">Side effects of steering language models</a></h3><p>I reproduced a sparse autoencoder study and joined the paper revision. A follow-up tested whether steering preserved factual answers across 7,296 outputs.</p><a href="https://github.com/yashb98/sae-steering-collateral-residualization">Study and results ↗</a></article>
    </div>
  </section>
  <section class="notebook" id="background">
    <div class="row-title"><h2>Experience &amp; education</h2><a href="assets/Yash_Bishnoi_CV.pdf">CV (PDF) ↗</a></div>
    <dl class="career">
      <div><dt>2026 – present</dt><dd><b>Open-source contributor</b><p>I profile SGLang development builds, reproduce multi-GPU inference failures and contribute fixes to PyTorch, Helion and bitsandbytes.</p></dd></div>
      <div><dt>2025 – present</dt><dd><b>Independent ML research</b><p>Language model training, evaluation and interpretability.</p></dd></div>
      <div><dt>2025 – 2026</dt><dd><b>MSc Computer Science · University of Dundee</b><p><a href="https://github.com/yashb98/Deep-Learning-for-Facial-3D-Reconstruction---Simulator">Dissertation on 3D facial reconstruction ↗</a></p></dd></div>
      <div><dt>2025 – present</dt><dd><b>Team Leader · Co-op</b><p>I lead a team of eight or more colleagues.</p></dd></div>
      <div><dt>2021 – 2024</dt><dd><b>Data Scientist and earlier Market Research Analyst · Nidhi Herbal</b><p>I built forecasting models that reduced forecast error by 15% against historical baselines.</p></dd></div>
    </dl>
    <details class="extra"><summary>Earlier education and applied ML</summary><p>MBA, JECRC University (2019–2021) · BSc Biotechnology, Amity University Jaipur (2015–2019).</p><p class="more">My knee MRI model reached 18th on the RSNA public leaderboard on 9 August 2026, with a macro ROC AUC of 0.903. My <a href="https://huggingface.co/blog/bishnoiyash/rsna-competetion">pipeline write-up</a> covers that interim result and a validation error I found. <a href="https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/leaderboard">Final competition standings</a></p></details>
  </section>
</main>
<footer class="frame contact" id="contact"><h2>Get in touch</h2><p>I’m looking for a full-time LLM inference engineering role. I live in Glasgow on a UK Graduate Visa and am open to relocation, remote work and research collaborations on LLM serving.</p>
 <a href="mailto:bishnoiyash274@gmail.com" class="address">bishnoiyash274@gmail.com</a> <button class="copy-email" type="button" hidden>Copy email</button><span class="copy-status" role="status"></span>
 <nav class="footnav" aria-label="Contact links"><a href="assets/Yash_Bishnoi_CV.pdf">CV (PDF)</a><a href="call.html">Suggest a call time</a><a href="https://github.com/yashb98">GitHub ↗</a><a href="https://www.linkedin.com/in/yash-bishnoi/">LinkedIn ↗</a><a href="https://huggingface.co/bishnoiyash">Hugging Face ↗</a><a href="https://www.kaggle.com/yashbishnoi98">Kaggle ↗</a></nav>
</footer>
</body>
</html>
