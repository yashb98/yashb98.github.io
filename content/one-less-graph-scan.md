---
title: "Why search the same CUDA graph twice?"
summary: "Reusing one search cut mean update time by 12.48% on a GB10. I measured generation separately and tested a write that appeared to succeed but changed nothing."
date: "2026-12-27"
tags: ["sglang", "inference", "cuda-graphs"]
---

I wanted to replace a small GPU program in a running model. The updater went through the model’s recorded operations and found every place that used the old program. Then it went back to the beginning and looked for them all again.

I could save that second search. What I couldn’t do was keep everything the first search had found.

## What exactly are we looking for?

A language model repeats many of the same calculations each time it chooses the next piece of text. SGLang can record the work and ask the GPU to run it again. That recording is a **CUDA graph**. Each step is a node. A line between two nodes tells the GPU which work has to finish before other work can begin.

A **kernel** is a program that runs on the GPU. The same kernel can turn up at several points in the recording. If I replace it in one place and miss another, part of the model could carry on using the old code.

Imagine a graph with five steps, A through E. B and D both launch the kernel I want to replace. The first trip through the graph checks that the update accounts for every affected launch. The code calls that *coverage*. By the time it finishes, it has already visited B and D.

{{figure:1}}

The old updater then looked for the targets again to make the change. After writing, it walked the graph once more to verify the result. For this simple swap I could use the first search to do two jobs. I still needed the last one.

## Try it with five letters

Here’s a small Python model of the problem. The keys stand in for locations in the graph. The values stand in for the programs they launch.

```python
graph = dict(A="load", B="old", C="add", D="old", E="save")
targets = [node for node in graph if graph[node] == "old"]
print(targets)

for node in targets:
    graph[node] = "new"

print([node for node in graph if graph[node] == "old"])
```

The first print gives `['B', 'D']`. The loop visits just those two locations. The last print gives `[]` because the graph no longer contains the old program.

Try changing the loop to `for node in targets[:1]:`. It writes only B. The last print now gives `['D']`. If I checked only my original list of targets, it would still say B and D, exactly as it did on the successful run. Looking at the graph again is what tells me the write was incomplete.

## The part I could safely keep

In CUDA, a *handle* lets me refer to a particular node. The node also has a set of arguments, the values the GPU program needs when it runs. The CUDA driver owns the storage behind some of the information it gives me when I inspect a node.

Suppose I inspect both B and D, then change B. I don’t want the update to D to rely on a borrowed view of the driver’s memory from before that change. I keep the handles for this update on this graph. I read the current details of D when I’m ready to write D.

{{figure:2}}

This line from the [updater](https://github.com/Shunkangz/sglang/blob/d3df656151425306be8a57a78866cd91e1150c9b/python/sglang/srt/live_update/cuda_graph/updater.py#L641-L670) is where the code drops everything except the graph entry and the node handles after the checks.

```python
hits = [(e, [k.node for k in ks]) for e, ks in hits]
```

For our example, `e` identifies the graph and `ks` contains the two matching launch records. The inner list keeps the handles for B and D. The outer list does that separately for every graph in the update.

Here are the key lines from [the write loop](https://github.com/Shunkangz/sglang/blob/d3df656151425306be8a57a78866cd91e1150c9b/python/sglang/srt/live_update/cuda_graph/updater.py#L1054-L1069), simplified to show the order of operations.

```python
# Pseudocode for one already matched node
current = driver.kernel_node_at(node)
args = arguments.OwnedArgs(current)
keep.append(args)
params = make_replacement_params(current, args, swap)
del current
driver.set_params(node, params)
```

`OwnedArgs` copies the arguments. Keeping that copy alive lets me give the driver the new launch settings after letting go of the old record. `del current` drops a Python reference. The node itself stays in the graph.

I only reuse the search for a straightforward replacement where the kernel handles identify the exact targets. A cloned graph has its own handles. An update that must check other kernels with the same name, change connections or replace an entire operation still does its own lookup.

## What if a write reports success and does nothing?

In [the regression test](https://github.com/Shunkangz/sglang/blob/d3df656151425306be8a57a78866cd91e1150c9b/test/registered/unit/live_update/test_cuda_graph_safety.py#L831-L850), I temporarily replaced `set_params` with a stand-in that returns normally and leaves the graph untouched. Verification caught the old kernel. I restored the real write, applied the update, checked the result and then undid it. Replay produced the expected output both times.

The test also counts the calls that list all the kernel nodes after coverage. On the earlier revision it saw two. With the change it saw one, the verification pass.

## Did it make the model answer faster?

I timed two things on one NVIDIA GB10 running Qwen3-0.6B. First, how long did it take to install the same replacement for the SiLU activation, a calculation inside the model? Then, how long did the model take to generate text?

{{figure:3}}

I used four decode graphs and 32 updates per version. Mean update time fell from **13.03 ms to 11.40 ms**. That’s a 12.48% reduction using the unrounded times.

For generation I repeated batches of eight. The average time went **up by 0.27%**. The 95% interval for the change ran from −0.03% to +0.54%, spanning zero. I couldn’t establish that generation changed. A small slowdown is still possible.

I also checked the answers. With the model always choosing its most likely next token, all 6,024 repeated outputs matched their references. Locally, 96 enabled CPU tests and 45 CUDA graph safety tests passed.

I’d keep the change for a system that installs updates often. Someone waiting for a reply may never encounter that search at all. That’s why I’d measure their wait separately every time.

[The patch](https://github.com/Shunkangz/sglang/pull/11/files) and [measurements](https://github.com/Shunkangz/sglang/pull/11) are in Shunkangz’s SGLang development fork. The work is also part of [upstream draft #57046](https://github.com/sgl-project/sglang/pull/57046). I’ve kept [the rollback and test history](../contributions.html#sglang-live-update) alongside the related changes.
