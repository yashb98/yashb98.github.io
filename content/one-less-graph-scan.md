---
title: "One Less CUDA Graph Scan"
summary: "Reusing a lookup cut mean update time by 12.48% in an SGLang development fork on GB10. I timed generation separately and tested what happens if a write silently fails."
date: "2026-12-27"
tags: ["sglang", "inference", "cuda-graphs"]
---

I wanted to change one kernel in a running model. Before writing the change, the updater checked which parts of the CUDA graph it would affect. Then it walked the graph again to find the very same nodes.

The second search looked wasteful. The harder question was which information I could safely keep.

## What the updater was doing

Think of a CUDA graph as a recorded sequence of GPU operations and the dependencies between them. A server can replay it for repeated work such as generating the next token. A kernel swap changes one of those recorded operations. If it misses even one place that still calls the old kernel, different paths through the model can run different code.

For a simple swap the coverage check already finds every launch that needs an update. I kept the node handles when they identified the exact targets. The rest of the checks stayed in place.

```text
Before   Check coverage → Find nodes again → Write → Verify
After    Check coverage → Reuse node IDs   → Write → Verify
```

## What I kept and what I read again

The node handle identifies a location in this graph. Its arguments describe what that location does right now. The driver owns the underlying parameter pointers. Holding on to those pointers across a write or a graph clone would make the plan depend on memory that could have changed.

Here is a simplified version of the decision in the [updater change](https://github.com/Shunkangz/sglang/pull/11/files).

```python
# Pseudocode for the simple replacement path
hits = check_coverage(graph, replacement)
if exact_handle_match and same_graph and simple_swap:
    targets = hits
else:
    targets = look_up_targets(graph, replacement)

for node in targets:
    current = read_current_parameters(node)
    args = copy_arguments(current)
    set_parameters(node, replacement, args)

verify_graph_again(graph)
```

Clones look up their own nodes. Operations that need to search for other kernels with the same name, change the graph structure or replace a whole operation keep the original lookup.

## A write that says it succeeded

To test the last step, I simulated a write that reported success but left the old kernel in place. If verification had simply trusted the plan, the test could have passed. Reading the graph again caught the failure. I also checked replay after retry and undo.

On my machine, 96 enabled CPU live-update tests and 45 CUDA graph safety tests passed. On GB10, all 6,024 repeated greedy outputs matched their references.

## The two stopwatches

I ran Qwen3-0.6B on one GB10. I used the same SiLU replacement across four decode graphs, with 32 updates per version. Mean update time went from **13.03 ms to 11.40 ms**, a 12.48% reduction measured before rounding.

Generation is what a caller waits for. With repeated batches of eight, generation took **0.27% longer** on average. The 95% interval ran from −0.03% to +0.54%. I couldn't establish a change in generation time, and a small slowdown remains possible.

This is why I keep the two measurements separate. Once an update finishes, the removed lookup is already out of the request path. The way to test an effect on users is to time the requests themselves.

[Change and measurements in the development fork](https://github.com/Shunkangz/sglang/pull/11) · [Related upstream work](https://github.com/sgl-project/sglang/pull/57046) · [Rollback and test history](../contributions.html#sglang-live-update)
