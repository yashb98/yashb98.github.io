---
title: "One CUDA counter, two full memory reports"
summary: "A safety check in SGLang needed one number. Changing how I read it cut the median time for 100 operator updates on GB10 from 35.94 to 9.09 seconds."
date: "2026-12-29"
---

On the 33rd call, I deliberately made a GPU operation ask for extra memory. If my faster version let that update through, I’d have to throw the change away.

I was working on an experimental branch of SGLang, software that runs language models. Updating an operation in ten running graphs was getting slower as the experiment went on. One safety check stood out. To read a single number, it was putting together a full report on GPU memory. Twice.

On one NVIDIA GB10, changing how I read that number brought the median time for 100 updates down from **35.94 seconds to 9.09 seconds**. Call 33 still failed, exactly as it should.

## What can go wrong in a fraction of a second?

When a model generates text, it repeats much of the same work every time it picks the next piece of text. A CUDA graph lets the engine record those GPU operations once and play them back. That saves Python the work of asking the GPU to launch each operation again.

I wanted to change one operation in that recording. The updater first runs the replacement through a temporary recording to see what GPU work it would launch. Imagine the new code sets aside a little memory for a calculation and tells the GPU to use it. Copy that instruction into the live recording and it could still refer to memory that belonged to the temporary one.

To catch that, I need to know if the code asked for memory **at any point**. Watching the amount in use at the end can fool me.

{{figure:1}}

Say the code borrows 4,096 bytes and gives them back. Its extra memory use goes from zero to 4,096 bytes and back to zero. The allocator, the part of PyTorch that hands out that memory, also keeps a running tally of how many allocations it has made. If that tally started at 17, it ends at 18. Giving the memory back doesn’t erase the event.

Those numbers are a small example. The check in the updater uses the same idea. A change in the tally is enough to stop the update. It doesn’t tell us which instruction would have used the memory.

## Why call 33?

The [capture routine](https://github.com/Shunkangz/sglang/blob/17811a30cfdaa198dec8a7c1a63e5c8859972ddc/python/sglang/srt/live_update/cuda_graph/capture.py#L173-L255) groups up to 32 calls at a time by default. It reads the counter before and after each group. A test that only puts a bad allocation in the first group could still pass if the updater forgot to check the second.

I let the first 32 calls go through cleanly. The very next one made the temporary allocation. The old code refused the update. So did the new code. When I tried again without the allocation, the update succeeded. I checked what the graph produced after each update and after undoing it.

## Where the time went

Here’s the [original line](https://github.com/Shunkangz/sglang/pull/15/files) that read the tally before a group of calls.

```python
alloc_before = torch.cuda.memory_stats().get("allocation.all.allocated")
```

The last word, `allocated`, is the field I want. By the time Python reaches `.get()`, though, [PyTorch has already done the expensive part](https://github.com/pytorch/pytorch/blob/0df1b168e9701d5b9e52d6e3fb3daf0e945da1a2/torch/cuda/memory.py#L356-L378). It takes a set of nested records, gives every field a name like `allocation.all.allocated`, sorts the results and builds an ordered dictionary.

Some of those records describe pools of memory set aside for graphs. Repeated updates added more pool records. Even though I kept asking the same question, the list to sort kept growing.

{{figure:2}}

Here are the two lines inside [the replacement helper](https://github.com/Shunkangz/sglang/blob/17811a30cfdaa198dec8a7c1a63e5c8859972ddc/python/sglang/srt/live_update/cuda_graph/capture.py#L167-L170).

```python
stats = torch.cuda.memory.memory_stats_as_nested_dict()
return stats.get("allocation", {}).get("all", {}).get("allocated")
```

The dots in the old key tell you how to get there. Open the allocation records. Pick the group covering all pools. Read its running total. I still request the nested records twice. I save the work of renaming and sorting every field twice.

## Why zero would be the wrong default

Here’s a small version you can run in plain Python. Try the same lookup on a report with 18 allocations, one with zero and one that’s empty.

```python
def count(stats):
    group = stats.get("allocation", {})
    totals = group.get("all", {})
    return totals.get("allocated")

print(count({"allocation": {"all": {"allocated": 18}}}))
print(count({"allocation": {"all": {"allocated": 0}}}))
print(count({}))
```

You’ll see `18`, `0` and `None`. Zero is a measurement. `None` means I couldn’t get one. If I quietly substituted zero for missing readings, two empty reports could look like proof that nothing had happened.

My [regression test](https://github.com/Shunkangz/sglang/blob/17811a30cfdaa198dec8a7c1a63e5c8859972ddc/test/registered/unit/live_update/test_cuda_graph_operators.py#L46-L64) hands the updater an empty report and checks that verified capture stops. It also checks that the old reporting function never runs. Verified capture still requires PyTorch’s native CUDA allocator.

## How I timed it

I kept ten graphs live on one GB10. For each run I timed 100 updates, starting with preparation and waiting until the GPU had finished installing the changes. I ran each version in a fresh process and alternated which version went first. I kept the replay checks and the work of undoing each change outside the timer.

{{figure:3}}

| Input shapes | Paired runs | Median before | Median after |
| --- | ---: | ---: | ---: |
| 10 | 10 | 35.94 s | 9.09 s |
| 1 | 2 | 1.122 s | 0.685 s |

The median total fell by **74.7%** with ten shapes. The new version took between 7.53 and 12.45 seconds across those ten runs. With one shape I only ran two pairs, so I’d put less weight on that comparison. Locally, 125 CPU tests and 117 GB10 tests passed. Two cases needed other GPU architectures.

Later updates still got slower as records accumulated. I’d time fetching the nested records separately next. That would tell me how much time is still going into the part of the report I kept.

There’s also a different question a person using the model might care about. Did a reply arrive sooner? This timer stopped once the changes were installed. In [another experiment](one-less-graph-scan.html) I timed generation separately.

[PR #15](https://github.com/Shunkangz/sglang/pull/15) [merged on 29 December 2026](https://github.com/Shunkangz/sglang/commit/17811a30cfdaa198dec8a7c1a63e5c8859972ddc) into the development branch in Shunkangz’s SGLang fork. The change also appears in the [commit history of upstream draft #57046](https://github.com/sgl-project/sglang/pull/57046/commits). These timings apply to that experimental branch.
