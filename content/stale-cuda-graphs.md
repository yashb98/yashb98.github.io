---
title: "When a CUDA graph keeps running yesterday’s code"
summary: "I changed the model’s forward code, restored a saved CUDA graph and got the old token at all seven decode positions."
date: "2026-12-29"
---

I changed the model’s forward code, restored a saved CUDA graph and got the old token at all seven decode positions. The graph still ran. Its output was the clue that the edit had never taken effect.

## Two H200s and an old graph

<figure class="flow"><figcaption>Restoring a saved decode graph</figcaption><div class="flow-row"><b>Stale</b><em class="">Code changes</em><span aria-hidden="true">→</span><em class="hot">Load old graph</em><span aria-hidden="true">→</span><em class="">Old tokens</em></div><div class="flow-row"><b>Check</b><em class="">Verify source</em><span aria-hidden="true">→</span><em class="">Recapture on both GPUs</em><span aria-hidden="true">→</span><em class="">Fresh tokens</em></div></figure>

A model’s forward pass turns its inputs into predictions. During generation, the engine runs a decode step repeatedly to choose the next token. A CUDA graph records GPU operations for that step so the engine can replay them without asking Python to launch each operation again.

That creates a question for anyone saving graphs across restarts. If I edit the Python code that originally issued those operations, how does the engine know the saved recording still describes the model I want to run?

I tested this in a controlled Qwen3-1.7B experiment on two H200s. I compared the restored graph with the old behaviour and a fresh capture built from the new code. Restoring the stale archive reproduced the old behaviour at all seven positions.

I prototyped a source check before the workers started. When the code changed, both workers captured fresh graphs and the outputs matched the fresh reference. With unchanged code, the saved graphs still loaded. That last check matters. Throwing away every archive would also prevent a stale restore, at the cost of losing reuse altogether.

This was a local prototype. My [public proposal](https://github.com/sgl-project/sglang/issues/55337#issuecomment-7444330887) describes the compatibility test for [SGLang roadmap item 2.4](https://github.com/sgl-project/sglang/issues/55337). The H200 results are my own observations from that experiment. They cover one controlled edit and seven decode positions.

## Two L4s and two different meanings of undo

I ran into a different problem while reviewing [SGLang’s live-update work](https://github.com/sgl-project/sglang/pull/57046). This time the model was Qwen3-0.6B, split across two L4 GPUs. Each GPU had a worker, called a rank. The workers had to agree on which changes they had installed while the model was running.

I switched an activation function from SiLU to GELU. Then I asked the engine to compact the graphs. In that version of the branch, compaction replaced a patched graph with a freshly built executable. The swap and compaction could each be undone.

I [forced the second graph installation to fail on rank 1](https://github.com/sgl-project/sglang/pull/57046#discussion_r4932302727). Rank 0 finished. Rank 1 rolled back. Their histories now looked like this.

| Worker | Changes left in its history | What the next undo would reverse |
| --- | --- | --- |
| Rank 0 | Swap, then compaction | Compaction |
| Rank 1 | Swap | The activation change |

Sending both workers the same command would have driven them further apart. After a failed compaction, the only change left on **both** workers should have been the successful activation swap.

## Forcing the failure on each GPU in turn

[BoYang Hsueh fixed the coordination](https://github.com/sgl-project/sglang/pull/57046#discussion_r5010559767). The workers wait for agreement before recording success. If a worker has already installed the new change when another fails, it rolls that change back.

I wrote [the regression test in fork PR #8](https://github.com/Shunkangz/sglang/pull/8/files). With six decode graphs, I ran the failure once on each rank. The test follows the entire recovery sequence.

1. Apply the activation swap and fail the second installation during compaction.
2. Check that both workers still have GELU, one undo entry and no newly installed executables.
3. Retry compaction successfully. Undo it and check that the swap survives.
4. Undo the swap. Check the original Python function, graphs and generated outputs.

On the earlier revision, one worker kept all six installations while the other rolled back. After the fix, [all five engine tests passed](https://github.com/Shunkangz/sglang/pull/8), and all 16 greedy outputs matched the originals for each choice of failing rank.

## When the comparison itself changes the answer

In later testing, two rollback checks on the L4 pair each matched only 10 of 16 answers. Before treating that as another rollback bug, I needed a control. On a GB10, changing how the prompts were split into batches changed 15 of 24 outputs **without any graph edit**.

I updated the demos and tests to clear the prefix cache before checking accuracy. The main demo now submits the prompts together by default on a single replica where the settings permit it. A failed flush stops the check. That keeps the baseline and the comparison on equal footing.

| Check | Before | After |
| --- | ---: | ---: |
| Two L4s, each rollback check | 10/16 | 16/16 |
| GB10, undo check | 9/24 with cache flush alone | 24/24 with matched batching too |

I also needed a change the test should detect. Swapping SiLU for GELU still changed all 24 outputs on GB10. [Fork PR #10](https://github.com/Shunkangz/sglang/pull/10) documents the controls and results. Those edits affect demos and tests, with the flush outside replay timing.

## What survived review

My [separate bookkeeping fix](https://github.com/Shunkangz/sglang/pull/7) let a GB10 retry compact all 12 graphs after undo, up from zero. That fix and the two testing PRs merged into the development fork. The upstream draft [later removed compaction](https://github.com/sgl-project/sglang/commit/6ea6ff6342d5e498cbdb42770b083694b495ccb4). The failure describes that specific revision.

I now use three checks when evaluating graph reuse. Compare the restored graph with a fresh capture. Inspect what each worker thinks it committed. Then run the comparison with no edit at all. Each check caught a different way the result could mislead me.
