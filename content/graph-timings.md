---
title: "When the right GPU timing leads to the wrong decision"
summary: "SGLang could use a two-worker timing to make a decision for one worker. I fixed that mismatch and a second bug that left an old workload selected after an error."
date: "2026-12-30"
tags: ["sglang", "inference", "cuda-graphs"]
---

In a CPU test, I gave SGLang three identical pairs of made-up timings. Each time, updating a recording of GPU work took 20 milliseconds. Making a fresh recording took 15. The planner chose to start again.

Then I changed one thing. I ran the planner with a single worker. It still wanted a fresh recording.

The arithmetic was fine. **Every timing I’d given it described a pair of workers.** I had no measurements for the one running alone.

You can reproduce the decision on a laptop.

## What is the planner choosing?

When a language model generates text, the GPU repeats many of the same steps for each new token. SGLang can record those steps once in a **CUDA graph** and replay them. The CPU can then launch the whole sequence in one go.

Now imagine replacing one of the little GPU programs in that recording while the server is running. If the change fits, the runtime can edit the existing recording. That’s a **patch**. It can also let the recording go and make a fresh one. That’s a **recapture**.

In the development branch I worked on, the [safety planner](https://github.com/Shunkangz/sglang/blob/10b722356b6f134c6cf626f18f32c98980a8d2a4/python/sglang/srt/live_update/cuda_graph/planner.py#L1-L12) gets the first say. For this test it allowed a patch. An optional timing rule could still switch to a recapture if the same job had consistently been cheaper that way. A fast time can never make an unsafe patch safe.

## Why 20 and 15?

A model can split a calculation across two workers. That’s called **tensor parallelism**. When the two workers need each other’s results, the first one to finish has to wait.

For the patch, worker A took 20 ms and B took 12. For the fresh recording, A took 10 ms and B took 15. Follow the end of each bar in the drawing.

{{figure:1}}

If you watched only A, you’d think a fresh recording took half as long. If you watched only B, you’d choose the patch. The [group timing code](https://github.com/Shunkangz/sglang/blob/10b722356b6f134c6cf626f18f32c98980a8d2a4/python/sglang/srt/live_update/cuda_graph/cost.py#L75-L99) takes the slower worker on each path. The group finishes the patch at 20 ms and the fresh recording at 15 ms.

Divide 15 by 20 and you get **0.75**. The [decision rule](https://github.com/Shunkangz/sglang/blob/10b722356b6f134c6cf626f18f32c98980a8d2a4/python/sglang/srt/live_update/cuda_graph/cost.py#L133-L149) waits for at least three matching pairs and takes the median of their ratios. For three identical trials, the middle value is still 0.75. That’s below the 0.90 cutoff, so this example switches to recapture. Exactly 0.90 would keep the patch.

## Take one worker away

For the next test I left the two-worker history in place. I told PyTorch that distributed execution hadn’t started. In that situation the code should count one worker.

The old check ran only when a distributed group existed. That meant the very case I wanted to check slipped through. The planner could use a two-worker result to overrule a patch on a single worker.

{{figure:2}}

Here’s a small version you can run. Assume the patch has already passed the safety checks and the workload matches. Change only the number of workers.

```python
from statistics import median

trials = [([20, 12], [10, 15])] * 3

def decide(workers, pairs):
    if len(pairs) < 3:
        return "PATCH"
    if any(len(p) != workers or len(r) != workers
           for p, r in pairs):
        return "PATCH"
    ratios = [max(r) / max(p) for p, r in pairs]
    return "RECAPTURE" if median(ratios) < 0.90 else "PATCH"

print(decide(2, trials))
print(decide(1, trials))
print(decide(2, trials[:2]))
```

Here `p` holds patch times and `r` holds recapture times. The first call prints `RECAPTURE`. In the second call, each list still has two entries. The count check stops the calculation before it can use them. The last call has the right number of workers but too few trials.

The single-worker answer means “keep the safe plan we already had”. We’d need fresh measurements to find out which path actually wins with one worker.

In the [worker check](https://github.com/Shunkangz/sglang/blob/10b722356b6f134c6cf626f18f32c98980a8d2a4/python/sglang/srt/live_update/cuda_graph/rank.py#L165-L194) I changed, the profile already stores its worker count in `tp_size`. That saves the runtime from having to walk through the samples as the example does.

```python
if costs is not None:
    tp_size = (
        torch.distributed.get_world_size(group=tp_group)
        if torch.distributed.is_initialized()
        else 1
    )
    if costs.tp_size != tp_size:
        costs.current = None
        costs = None
```

The `else 1` closes the gap. The last two lines do different jobs. The first clears the selected workload on the shared profile. The second tells this planning call to proceed without the profile. The stored measurements survive.

When several workers are running, each makes its local decision before they agree on a plan. If one needs a fresh recording, they all recapture.

## What if inspection fails?

The second bug could show up even with the right number of workers. Imagine the last successful update was for workload A. The runtime keeps a table of timing samples and a little bookmark, `costs.current`, that points to A. A caller can use that key to file a successful timing under the right workload.

Now update B starts. Before it can choose a plan, the updater inspects the recorded graphs to see what’s in them. That list is the **inventory**. I made the inspection raise an error.

The code used to clear the bookmark inside the [timing decision](https://github.com/Shunkangz/sglang/blob/10b722356b6f134c6cf626f18f32c98980a8d2a4/python/sglang/srt/live_update/cuda_graph/cost.py#L101-L138). With the inspection broken, it never got that far. The caller saw the error, but A was still selected.

{{figure:3}}

I added a reset at the start of planning, before the inspection can fail. The order of these lines is the fix.

```python
if costs is not None:
    costs.current = None
inventory = self.inventory(swaps or (), op_swaps, edits, region_swaps)
```

If the [inventory read](https://github.com/Shunkangz/sglang/blob/10b722356b6f134c6cf626f18f32c98980a8d2a4/python/sglang/srt/live_update/cuda_graph/updater.py#L270-L296) fails now, the caller still gets the error. It also sees an empty bookmark. The timing table is untouched. Clearing the whole table would throw away perfectly good measurements for A.

## What the tests proved

I added [two regression tests](https://github.com/Shunkangz/sglang/blob/10b722356b6f134c6cf626f18f32c98980a8d2a4/test/registered/unit/live_update/test_cuda_graph_plan.py#L313-L348). Both failed before the changes and passed afterwards. One checks that a lone worker keeps the original patch plan and has no active timing key. The other forces an inspection error and checks that the error gets through with the key cleared.

All **52 CPU tests** passed locally. In a separate check using fixed timings, two CPU workers agreed on the plan in **12 out of 12 cases**. I didn’t run GPU tests on this revision. These checks tell us which plan the code chose. They don’t tell us how fast a model generated text.

[PR #16](https://github.com/Shunkangz/sglang/pull/16) merged into the [cost policy branch](https://github.com/Shunkangz/sglang/pull/5) of the SGLang development fork on 30 December 2026. The broader [upstream proposal](https://github.com/sgl-project/sglang/pull/57046) is a separate draft.

I now read the worker count alongside the milliseconds. The moment I took one worker away, the 15 ms was still a perfectly good answer to a different question.
