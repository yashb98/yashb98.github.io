"""Editorial details shared by the article, topic index and homepage.

Evidence names must occur in the corresponding article. The build resolves
them to the actual URL so that a change to a citation updates both places.
"""
COUNTER = "allocation-counter"
STALE = "stale-cuda-graphs"
VLLM = "vllm-gb10"
SCAN = "one-less-graph-scan"
TIMINGS = "graph-timings"
WAITS = "slowest-five-percent"
GEMM = "4bit-gemm"
PAGED = "deepseek-v3-paged-attention"
HELION = "helion-gb10"
TORCH = "torchdynamo"
LOSS = "killing-the-10-gb-tensor"
SCORE = "the-win-that-was-not"
SHUFFLE = "what-the-gates-caught"

LEGACY = {
    VLLM: ("When higher throughput costs more latency", "2026-12-29", "Serving"),
    PAGED: ("Tiling DeepSeek-V3 paged attention on B200", "2026-12-09", "GPU kernels"),
    HELION: ("A shared-memory limit in Helion", "2026-12-29", "Debugging"),
}

def note(tag, problem, change, result, evidence, verify, related):
    return dict(tag=tag, problem=problem, change=change, result=result,
                evidence=evidence, verify=verify, related=related)

NOTES = {
    WAITS: note(
        "Independent benchmark",
        "Which requests waited longer when I changed how four coding agents shared a GPU?",
        "I matched 51 turns across two schedulers in each of four replays on one NVIDIA GB10.",
        "Of 16 extra waits of at least 150 ms, 13 fell outside both lists of the slowest 5%.",
        [("Compare replays", "#figure-1"), ("Switch timers", "#figure-3"), ("Python check", "#code-1")],
        "Select each replay in Figure 1 and find A at rank 5. In Figure 3, switch from tool return to request sent. The timer then leaves out the queue before SGLang. The table shows the counts for each replay.",
        [(VLLM, "Compare throughput with a deadline for an individual request.")]),
    COUNTER: note(
        "Merged in development fork",
        "A safety check in SGLang built two full GPU memory reports to read one number.",
        "I read the allocation counter directly and tested what happens when it’s missing.",
        "On GB10, 100 updates took 9.09 s instead of 35.94 s at the median. This measured update time only.",
        [("Code change", "the replacement helper"), ("Regression test", "regression test"), ("Fork PR #15", "PR #15")],
        "Compare the two lookups in the patch. In the Python example, a missing counter must return None, while a real zero must stay zero. The timing table covers ten paired runs with ten shapes. The PR reports summaries of those runs.",
        [(SCAN, "Does a shorter update make the model answer sooner? I timed both stages in a separate experiment."),
         (STALE, "A quick update is only useful if every GPU runs the new code.")]),
    STALE: note(
        "Local prototype and regression tests",
        "Two H200s replayed an old recording after I edited the model.",
        "I prototyped a source check on H200s. In a separate L4 test, I forced one worker to fail during an update.",
        "Recapturing on both H200s matched a fresh run. On L4s, my test verified BoYang Hsueh’s rollback fix.",
        [("H200 proposal", "public proposal"), ("L4 test", "regression test"), ("Maintainer’s fix", "BoYang Hsueh fixed the coordination")],
        "The H200 proposal describes one controlled edit and seven positions. The linked L4 regression test injects a failure on each worker in turn. Check both histories after undo. The compaction path in that revision was later removed.",
        [(SCAN, "See how to detect a GPU change that reports success but never takes effect."),
         (VLLM, "Keep the prompts and batches comparable while measuring what people actually wait for.")]),
    VLLM: note(
        "Independent benchmark",
        "For a model clicking buttons on screen, a fast wrong answer is still a miss.",
        "I served Qwen3-VL-8B on a GB10 and measured 636 attempts across 11 settings.",
        "Four BF16 requests in flight delivered 2.8× as many correct clicks per second as one. Completion p95 rose by 574 ms.",
        [("Client", "client"), ("Timings", "636 timing pairs"), ("Verify offline", "#reproduce")],
        "Run the offline checker to recompute the first-text and completion percentiles from 636 timing pairs. The recorded hit counts and elapsed times let you check throughput arithmetic. The original screenshots and per-click scores are outside the public dataset.",
        [(COUNTER, "Follow a single update into SGLang to see how Python overhead can dominate the work."),
         (GEMM, "Find out why changing the number of rows can change which GPU kernel wins.")]),
    SCAN: note(
        "Merged in development fork",
        "One SGLang update searched the same CUDA graph twice.",
        "I reused the first search and kept an independent check on the write.",
        "Mean update time fell 12.48% on GB10. All 6,024 outputs matched. I couldn’t establish a change in generation time.",
        [("Patch", "The patch"), ("Test", "the regression test"), ("Measurements", "measurements")],
        "Run the five-letter example and check that the second search returns an empty list. The fork PR reports 32 updates per version and a separate generation check. Its interval includes zero, so the update result alone cannot establish a faster reply.",
        [(VLLM, "Move the clock to the client and compare first text with the last byte of a response."),
         (TIMINGS, "Follow a timing into the next update and see when the planner should ignore it.")]),
    TIMINGS: note(
        "Merged in development fork",
        "One SGLang worker could decide to rebuild a CUDA graph using timings from two workers.",
        "I checked the worker count and cleared the old timing key before inspecting the graphs.",
        "All 52 CPU tests passed. Two CPU workers agreed in all 12 cases with fixed timings.",
        [("Fork PR #16", "PR #16"), ("Worker check", "worker check"), ("Regression tests", "two regression tests")],
        "Use the same three pairs for one worker and two. Only the matching two-worker case should switch to recapture. In the second regression test, check both the raised error and the empty timing key.",
        [(SCAN, "Find out what a faster graph update meant for someone waiting for a reply."),
         (STALE, "See what two GPUs returned when a saved graph still ran the old code.")]),
    GEMM: note(
        "Merged upstream",
        "The GB10 skipped a faster path for some small matrix multiplies.",
        "I changed how bitsandbytes selects existing kernels in Python and CUDA.",
        "Eight rerouted shapes ran 1.03× to 1.86× faster on one GB10. The timings cover the matrix multiply.",
        [("Python rule", "branch I added in Python"), ("CUDA rule", "that rule"), ("Measurements", "PR #2039")],
        "Try four and eight rows in the Python example, keeping the width and SM count fixed. Use the CUDA rule to check the boundary and PR #2039 for the timings and control runs. PR #2030 covers a separate Python dispatch decision.",
        [(HELION, "A choice that worked on H100 exceeded the memory budget on GB10."),
         (VLLM, "See what changes when the measurement includes the whole request.")]),
    PAGED: note(
        "Independent kernel benchmark",
        "The last part of a prompt can keep some GPU blocks busy long after others finish.",
        "I changed the query tile order and grouped transfers from consecutive cache pages.",
        "On B200, the geometric mean fell from 71.701 to 69.089 µs across 38 workloads. Both changes were measured together.",
        [("Task #228", "benchmark task"), ("Leaderboard", "public B200 leaderboard"), ("Results CSV", "data/b200-summary.csv")],
        "Compare the two B200 submissions in the CSV. Divide the difference in geometric means by 71.701 µs. The published summaries support that comparison. They do not separate the contribution of each code change or include a complete kernel implementation.",
        [(GEMM, "Watch the best kernel change as the input shape changes."),
         (HELION, "Check what happens when a tile needs more fast memory than a block can use.")]),
    HELION: note(
        "Merged upstream",
        "An FP8 test chose a configuration that needed 46,080 more bytes than GB10 could offer per block.",
        "I added a memory check and tuned a GB10 configuration for both test shapes.",
        "The guard skipped the incompatible test. In a separate run with the guard bypassed, the new configuration matched the FP32 reference.",
        [("Merged PR #3415", "merged on 20 August 2026"), ("Follow-up #4097", "Helion #4097"), ("Test results", "#walkthrough")],
        "Run the two-shape arithmetic check below the first diagram on any laptop. To review the GPU result, open #3415 and compare the guarded test with the separate numerical check on GB10. The follow-up proposal covers a wider set of shapes.",
        [(GEMM, "A second example of making hardware-specific choices for small matrix multiplies."),
         (PAGED, "See how I staged neighbouring cache pages in shared memory.")]),
    TORCH: note(
        "Changes on PyTorch main",
        "A compiled set returned the right item but called user code one extra time.",
        "I counted hash calls and reused the cached hash in TorchDynamo.",
        "The regression test checks the call count as well as the value and the empty set.",
        [("Upstream fix", "the fix"), ("Test", "regression test")],
        "Use the first Python example to check object identity, hash calls and final size. Then inspect the upstream test on the linked revision. The standalone example demonstrates ordinary Python behaviour. The compiled case depends on the PyTorch revision.",
        [(STALE, "An apparently successful operation can still leave two workers with different state."),
         (SCAN, "Learn when it is safe to reuse the result of an earlier lookup.")]),
    LOSS: note(
        "Independent experiment",
        "One temporary table needed 9.96 GB even after I reduced the batch size.",
        "I traced the allocation on GB10 and compared three ways to compute the loss on a T4.",
        "At 16,384 positions, the fused calculation used 4.01 GB less peak memory than the compiled version on the T4.",
        [("T4 notebook", "Open my Kaggle notebook"), ("GB10 trainer", "training code")],
        "Use the size calculation to predict the temporary table before allocating it. For the T4 comparison, check the loss and gradients at the same input size before comparing peak memory. The GB10 training workaround was a separate experiment.",
        [(HELION, "Follow an allocation limit inside one GPU block."),
         (SCORE, "A loss value only makes sense when you know which tokens were scored.")]),
    SCORE: note(
        "Evaluation audit",
        "Two runs gave the same checkpoint different scores before training began.",
        "I recomputed both scores over exactly the same answer tokens.",
        "An apparent 0.679-point perplexity advantage shrank to 0.009 points.",
        [("Corrected scores", "Inspect the corrected scores"), ("Scoring loop", "Follow the scoring loop")],
        "Compare the token totals in the two starting logs. Then follow the scoring loop to the corrected results. The four-token example isolates the effect of changing the denominator without training another model.",
        [(SHUFFLE, "Inspect another comparison that went wrong before the first update."),
         (VLLM, "Apply the same discipline to two serving configurations with a fixed set of targets.")]),
    SHUFFLE: note(
        "Training data audit",
        "A mixture of two good text sources performed unusually badly.",
        "I found a line that shuffled tokens and changed it to shuffle whole windows.",
        "The corrected mix averaged 1.500 bits per byte on WikiText-2. I discarded the scrambled run.",
        [("Patch", "removed the token shuffle"), ("Results", "new WikiText-2 comparison"), ("Study", "failure section of my Qwen3 study")],
        "Print the two toy sequences before and after shuffling. The linked patch shows the window-level change. The new WikiText-2 record contains the corrected runs and their uncertainty.",
        [(SCORE, "Compare two score sheets before trusting a training result."),
         (STALE, "A serving test can also change the outcome just by changing the batch.")]),
}
PATHS = [
    ("runtime", "Serving and runtimes", [WAITS, VLLM, TIMINGS, COUNTER, SCAN, STALE]),
    ("hardware", "Kernels and compilers", [PAGED, GEMM, HELION, TORCH]),
    ("experiments", "Training and evaluation", [LOSS, SHUFFLE, SCORE]),
]
