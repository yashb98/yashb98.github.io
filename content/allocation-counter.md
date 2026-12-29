---
title: "One CUDA counter, two full memory reports"
summary: "Updating an operator in ten live CUDA graphs took longer as the experiment ran."
date: "2026-12-29"
---

Updating an operator in ten live CUDA graphs took longer as the experiment ran. A safety check needed one number, but it kept building a report for every memory pool. On one GB10, changing how I read that number cut the median time for 100 updates from 35.94 to 9.09 seconds.

## What the counter protects

A CUDA graph records GPU work so the engine can run it again. In SGLang’s experimental live-update branch, I can change an operator and inspect the GPU work the new implementation would launch before installing it in a running graph.

There’s a catch. The new code might allocate a temporary buffer during that inspection. A launch copied into the live graph could then depend on memory that belonged to the temporary capture. The update has to stop if that happens.

Just measuring how many bytes are live at the end could miss a buffer allocated and released within the same batch. The allocator also keeps a running count of allocations. If that count increases, the check can catch even a short-lived allocation.

## Where the work accumulated

<figure class="flow"><figcaption>Reading the allocation counter</figcaption><div class="flow-row"><b>Before</b><em class="">All pools</em><span aria-hidden="true">→</span><em class="hot">Flatten and sort</em><span aria-hidden="true">→</span><em class="">Counter</em><span aria-hidden="true">→</span><em class="">Check</em></div><div class="flow-row"><b>After</b><em class="">Nested statistics</em><span aria-hidden="true">→</span><em class="">Counter</em><span aria-hidden="true">→</span><em class="">Check</em></div></figure>

[`capture_op_params`](https://github.com/Shunkangz/sglang/blob/17811a30cfdaa198dec8a7c1a63e5c8859972ddc/python/sglang/srt/live_update/cuda_graph/capture.py#L173-L255) groups up to 32 operator calls at a time by default. It reads the counter before and after each group. Here’s the original lookup.

```python
count = torch.cuda.memory_stats().get("allocation.all.allocated")
```

The string makes this look like one dictionary lookup. The expensive part happens before `.get()`. [PyTorch’s reporting function](https://github.com/pytorch/pytorch/blob/0df1b168e9701d5b9e52d6e3fb3daf0e945da1a2/torch/cuda/memory.py#L356-L378) builds a flat list of names and values from nested statistics and sorts it. As repeated updates added records for graph memory pools, both reads had more entries to process.

I used the nested statistics and followed the three keys directly.

```python
stats = torch.cuda.memory.memory_stats_as_nested_dict()
count = stats.get("allocation", {}).get("all", {}).get("allocated")
```

This still retrieves the nested report. It saves the extra traversal and sort to turn every entry into a dotted name. That distinction matters because later updates still slowed down as pool records accumulated.

## The failure I wanted to keep

I put a temporary allocation on call 33, the first call of the second batch. That exercises the boundary where the first check has already passed. Both implementations refused the update. A clean retry succeeded, and I checked replay against the expected output after each update and undo.

A missing counter is different from a counter that reads zero. I added a [regression test](https://github.com/Shunkangz/sglang/blob/17811a30cfdaa198dec8a7c1a63e5c8859972ddc/test/registered/unit/live_update/test_cuda_graph_operators.py#L46-L64) that supplies an empty report. Verified capture must refuse to proceed. The test also checks that the flat reporting function never runs. The native allocator requirement stays in place.

## What I timed

<figure class="flow"><figcaption>Median seconds for 100 operator updates · 10 shapes</figcaption><div class="measure"><span>Before</span><i aria-hidden="true" class="mini-bar" style="--w:100%"></i><strong>35.94 s</strong></div><div class="measure"><span>After</span><i aria-hidden="true" class="mini-bar" style="--w:25.29%"></i><strong>9.09 s</strong></div></figure>

I kept ten graphs live on one GB10. Each run measured 100 operator updates, starting at preparation and ending after the commit had synchronised. I ran the original and changed versions in fresh processes and alternated which ran first. Replay checks and undo were outside the timer.

| Input shapes | Paired runs | Median before | Median after |
| --- | ---: | ---: | ---: |
| 10 | 10 | 35.94 s | 9.09 s |
| 1 | 2 | 1.122 s | 0.685 s |

With ten shapes, the median total fell by **74.7%**. The changed version ranged from 7.53 to 12.45 seconds across the ten runs. The one-shape comparison had only two pairs, so I’d treat it as a smaller check. Locally, 125 CPU tests and 117 GB10 tests passed. Two cases required other GPU architectures.

The timer answers how long the engine spends installing changes. It tells me nothing about how quickly the next user receives a token. In [a separate experiment](one-less-graph-scan.html), I measured the update and generation paths independently.

## Where the change landed

[PR #15](https://github.com/Shunkangz/sglang/pull/15) contains the measurements and [the patch](https://github.com/Shunkangz/sglang/pull/15/files). It [merged on 29 December 2026](https://github.com/Shunkangz/sglang/commit/17811a30cfdaa198dec8a7c1a63e5c8859972ddc) into the CUDA graph development branch in Shunkangz’s SGLang fork. The commit also appeared in the history of [upstream draft #57046](https://github.com/sgl-project/sglang/pull/57046/commits). The measurements apply to that development branch.
