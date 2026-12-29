---
title: "When a CUDA graph keeps running yesterday’s code"
summary: "I changed a model’s code and got the old token at all seven positions. Three experiments taught me how to check what each GPU is really running."
date: "2026-12-29"
---

I changed the code a language model used to make its predictions. I restarted the engine, loaded a saved recording of the GPU work and asked the model to generate text. At all seven positions I checked, it picked the same token as the old code.

The recording loaded. The GPU ran it. So how could I tell whether my edit had made it into the running model?

## A recording can outlive the code that made it

A token is a small piece of text, sometimes a whole word and sometimes part of one. Each time the model chooses the next token, it runs many of the same operations. The engine can record those GPU operations once and play them back together. That recording is called a **CUDA graph**.

Think of editing the script of a play. If I press play on yesterday’s recording, I’ll still hear yesterday’s lines. A saved CUDA graph poses a similar problem. I can edit the Python code that asked the GPU to do the work, then load a recording that never saw that edit.

I tried this with Qwen3-1.7B on two NVIDIA H200s. I needed two versions to compare against. One gave me the old behaviour. The other used a fresh recording made from the edited code. Then I loaded the old recording after making the edit and compared each of seven token positions.

{{figure:1}}

The restored version matched the old behaviour at every position I checked. I prototyped a check for source changes before starting the workers. When the code changed, both workers made fresh recordings and the output matched the fresh reference. When the code stayed the same, they loaded the saved graphs.

That second case matters. I could avoid stale recordings by throwing them away at every restart. I’d also lose the reason for saving them.

These are my local results for one controlled edit and seven positions. My [public proposal](https://github.com/sgl-project/sglang/issues/55337#issuecomment-7444330887) describes the test for [SGLang roadmap item 2.4](https://github.com/sgl-project/sglang/issues/55337). A source check alone can’t establish that every possible change is safe to replay.

## Two GPUs, one undo button

While reviewing [SGLang’s experimental live updates](https://github.com/sgl-project/sglang/pull/57046), I found a different way the running model could get out of step with the code. This time the model was already running, split across two L4 GPUs. Each GPU had a worker. In the code the workers are called rank 0 and rank 1.

On Qwen3-0.6B I made two changes in order.

1. **Swap.** I switched a calculation inside the model from SiLU to GELU. These are two ways of transforming the numbers that pass through a model layer. The switch gave me a change I could detect in the output.
2. **Compact.** In that version of the code, I could ask each worker to build a fresh executable from its patched graph. This was a separate operation with its own undo entry.

I [forced the second graph installation on rank 1 to fail](https://github.com/sgl-project/sglang/pull/57046#discussion_r4932302727) during compaction. Rank 0 finished installing all six graphs. Rank 1 backed out. Both workers still had the swap, but only one had recorded a successful compaction.

{{figure:2}}

Here’s the problem in four lines of ordinary Python. Each list holds a worker’s history, with its most recent change at the end.

```python
rank_0 = ["swap", "compact"]
rank_1 = ["swap"]
print(rank_0.pop())
print(rank_1.pop())
```

`pop()` removes the last item and tells us what it was. The first worker prints `compact`. The second prints `swap`. If I sent both workers the same undo command now, one would still be using GELU and the other would go back to SiLU.

Only rank 0 needed to undo compaction. Rank 1 had already backed out. Both histories should then read `["swap"]`.

## Making the same failure happen on demand

[BoYang Hsueh fixed the coordination](https://github.com/sgl-project/sglang/pull/57046#discussion_r5010559767). Workers wait for everyone to agree before recording success. If one fails, workers that have already installed the change roll it back.

I wrote the [regression test](https://github.com/Shunkangz/sglang/pull/8/files). Here’s the [part that triggers the failure](https://github.com/Shunkangz/sglang/blob/f205eefc6f75bfead5cb07a38f3111c48663eeeb/test/manual/live_update/test_cuda_graph_tp.py#L38-L51). It sits inside a helper that starts `calls` at zero and saves the original installation function as `instantiate`.

```python
def fail_second(template):
    nonlocal calls
    calls += 1
    if calls == 2 and rpc._rank() == failed_rank:
        raise RuntimeError("injected second install failure")
    return instantiate(template)
```

`nonlocal` lets the function remember its call count between attempts. Set `failed_rank` to 1. Both workers can finish their first installation. On the second, rank 0 carries on and rank 1 raises the error. Then I repeat the test with rank 0 as the one that fails.

I checked more than the error message. After the failure both workers needed to have GELU, one undo entry and zero newly installed executables. A retry had to succeed. Undoing that retry had to leave GELU in place. Only the second undo should bring back the original function, graphs and answers.

On the earlier revision, the test caught the split histories. After the fix, [all five engine tests passed](https://github.com/Shunkangz/sglang/pull/8). For each choice of failing worker, all 16 outputs matched the originals after both undos when the model chose the most likely token at each step.

## Could my comparison itself change the answer?

In later tests, two rollback checks on the L4 pair each matched only 10 of 16 answers. I needed to know how often the answers changed when I made **no edit at all**.

On a GB10 I took the same 24 prompts and changed only how I grouped them into batches. Fifteen answers changed. That meant a mismatch on its own was weak evidence of a broken undo.

{{figure:3}}

I brought two conditions under control. I cleared the prefix cache, the model’s saved work from the beginnings of earlier prompts, before each accuracy check. Then I matched the way prompts were grouped. The main demo now sends the prompts together by default on a single replica when the settings permit it. A failed cache flush stops the check.

| Comparison | Before | After |
| --- | ---: | ---: |
| Two L4s, each rollback check | 10/16 | 16/16 |
| GB10, undo check | 9/24 with a cache flush alone | 24/24 with matched batches too |

I also checked that the comparison could still spot a real change. On the GB10, swapping SiLU for GELU changed all 24 answers. [Fork PR #10](https://github.com/Shunkangz/sglang/pull/10) covers these changes to the demos and tests. I kept the cache flush outside replay timing.

## What I’d check on the next change

I’d start with a fresh recording, inspect each worker’s history and run the same comparison with no edit. Each answers a different question. Did the new code run? Did every worker agree on what changed? Could the test itself explain the difference?

My [separate bookkeeping fix](https://github.com/Shunkangz/sglang/pull/7) also took a GB10 compaction retry after undo from zero of 12 graphs to all 12. That fix and both testing changes merged into the development fork. The upstream draft [later removed compaction](https://github.com/sgl-project/sglang/commit/6ea6ff6342d5e498cbdb42770b083694b495ccb4). The split histories describe the revision I tested.
