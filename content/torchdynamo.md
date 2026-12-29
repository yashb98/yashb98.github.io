---
title: "Why did a compiled Python set call my code twice?"
summary: "I got the right object back and the set was empty. A tiny counter exposed a compiler bug that both checks missed."
date: "2026-12-29"
---

I put one object into a Python set and took it straight back out. I got the same object back. The set was empty. Both checks passed.

Then I looked at a counter inside the object. Running the function normally left the counter at one. Running it through PyTorch’s compiler left it at two.

What had the compiler done an extra time?

## Catching the extra call

A set keeps one copy of each distinct member. To find a member quickly, Python uses a number called a *hash* to narrow down where to look. If I write my own class, I can give it a method called `__hash__` that supplies this number.

That’s a handy place to put a counter. Every time Python asks for the number, I add one to `calls`. I always return 17, so the answer stays the same however often the question gets asked.

Try this first part with ordinary Python.

```python
class Key:
    def __init__(self):
        self.calls = 0

    def __hash__(self):
        self.calls += 1
        return 17

def take_one(x):
    key = Key()
    members = {key}
    item = members.pop()
    return x + 1, item is key, key.calls, len(members)

print(take_one(0)[1:])  # (True, 1, 0)
```

Creating `{key}` asks for the hash once. Then `pop()` picks a member and removes it. There’s only one choice. The set already has the entry, so it can remove it without calling my method again.

The last line drops the arithmetic result and prints three answers. Did I get my original object back? How often did my method run? How many members are left?

{{figure:1}}

The middle answer matters because a Python method can do more than increment a counter. It can write a log entry, change another object or raise an exception. Calling it twice can change what the program does.

## Why PyTorch is looking at a set

A model can use Python to decide which tensor calculations to run. A tensor is an array of numbers. PyTorch’s `torch.compile` follows the program and turns those calculations into a graph that it can optimise. The part that follows Python execution is called **TorchDynamo**. It also keeps track of ordinary objects the program touches along the way.

That explains the `x + 1` in the example. Give it a tensor and there’s a real tensor operation to capture. With PyTorch installed, run this next in the same session. The compiled examples depend on the PyTorch revision. Older builds can stop at a tracing error before they reach the behaviour shown here.

```python
import torch

x = torch.zeros(1)
run = torch.compile(take_one, backend="eager", fullgraph=True)

print(take_one(x)[1:])
print(run(x)[1:])
```

I use `backend="eager"` so Dynamo still traces the Python, while PyTorch executes the captured tensor operations directly. That helps me isolate a problem before any lower-level compiler generates optimised code. Here `fullgraph=True` means tracing must succeed in one piece.

On the affected revision I got `(True, 1, 0)` from the first call and `(True, 2, 0)` from the second. The [regression test](https://github.com/pytorch/pytorch/blob/45ac6d97ef6f213d22d8e36030bce6210a02bc6b/test/dynamo/test_sets.py#L235-L255) expects one hash call from both. You can check which build you’re running with `print(torch.__version__)`.

## Where the second call came from

Dynamo kept two records of the set’s contents. It selected an entry from one, then needed to remove the corresponding entry from the other. The selected entry already held the object’s saved hash. Dynamo unwrapped it too early, then built another wrapper for the deletion. Building that wrapper ran my method again.

Here are the three relevant lines from [the fix](https://github.com/pytorch/pytorch/commit/45ac6d97ef6f213d22d8e36030bce6210a02bc6b), with error handling and mutation bookkeeping omitted.

```python
key = self.set_items.pop()
self.items.pop(key)
return key.vt
```

The first line keeps the wrapper. The second uses it to remove the matching entry, saved hash included. Only the last line unwraps the tracked value, `key.vt`. The caller gets the same object as before, this time with the counter at one. [PR #208305](https://github.com/pytorch/pytorch/pull/208305) covers that change.

That counter was useful for one bug. In three other changes I worked on in Dynamo, I had to look elsewhere.

## Can the right three numbers be in the wrong order?

PyTorch has a container called `OrderedSet`. Like a set, it keeps distinct members. It also remembers the order in which you added them.

```python
import torch
from torch.utils._ordered_set import OrderedSet

def build(x):
    items = OrderedSet([3, 1, 2])
    return items, repr(items), x + 1

run = torch.compile(build, backend="eager")
items, description, _ = run(torch.ones(2))
print(list(items), description)
```

The first output shows the order I get by walking through the returned container. The second is the text Python produced for it inside the function. I checked both because they come from different parts of the compiler.

{{figure:2}}

In my reproduction, both showed `[1, 2, 3]` where I expected `[3, 1, 2]`. Dynamo had gone through an ordinary set, which makes no promise about insertion order. The numbers happened to look sorted. A test that compared only the members would have passed.

I gave `OrderedSet` its own representation. Rebuilding the object and formatting it now both follow its ordered backing dictionary. The expected printout is `[3, 1, 2] OrderedSet([3, 1, 2])`.

[Code review exposed another case](https://github.com/pytorch/pytorch/pull/196167#discussion_r3978069968). Suppose I pass the container into a compiled function that runs `items -= {3}`. The function removes a member and adds nothing. Dynamo could skip copying the change back, leaving the caller with all three members. I fixed that path and [tested that the caller sees the removal](https://github.com/pytorch/pytorch/blob/075742a095e63acf8bdb6e150f9b8209fc86d81e/test/dynamo/test_sets.py#L1494-L1547).

[PR #196167](https://github.com/pytorch/pytorch/pull/196167) · [Order tests](https://github.com/pytorch/pytorch/blob/075742a095e63acf8bdb6e150f9b8209fc86d81e/test/dynamo/test_sets.py#L1184-L1204) · [Landed commit](https://github.com/pytorch/pytorch/commit/075742a095e63acf8bdb6e150f9b8209fc86d81e)

## When an error is the right answer

A `frozenset` is a set whose members you can’t change. What should happen if you try to add one?

```python
import torch

def try_add(items):
    items.add(4)
    return items

run = torch.compile(try_add, backend="eager", fullgraph=False)
run(frozenset({1, 2, 3}))
```

In ordinary Python, `frozenset` has no `add` method. The expected result is `AttributeError`. Dynamo used to reach an internal assertion because its model of a frozen set inherited the methods of a mutable one.

I moved the operations both kinds of set support, such as checking membership, into a common base. The methods that change members stayed on the mutable set.

With `fullgraph=False` the compiler can now hand control back to Python, which raises `AttributeError`. Turn on `fullgraph=True` and the handoff is forbidden. Dynamo reports the unsupported method call. The [exception tests](https://github.com/pytorch/pytorch/blob/59f3b801525091f62616f715c49846175c74272d/test/dynamo/test_sets.py#L989-L1029) cover both modes.

[PR #193580](https://github.com/pytorch/pytorch/pull/193580) · [Landed commit](https://github.com/pytorch/pytorch/commit/59f3b801525091f62616f715c49846175c74272d)

## Which parts of a dictionary behave like sets?

Imagine two players and their scores. A dictionary lets me look at their names, their scores, or the name and score together. Python calls these three live windows into the same dictionary *views*.

```python
scores = {"a": 1, "b": 2}
print(scores.keys() & {"b", "c"})   # {'b'}
print(scores.items() & {("a", 1)})  # {('a', 1)}

values = scores.values()
print(list(values))  # [1, 2]
print(hash(values) == object.__hash__(values))  # True
```

The `&` operator finds what two collections have in common. Only player `"b"` appears in both groups of names. In the next line, the whole pair `("a", 1)` matches. Two players can share a score, and the values view doesn’t offer that set operation.

{{figure:3}}

Look back at the last line. It checks how Python hashes the view itself. The values view uses its identity. Calling `hash` on the keys or items view raises `TypeError`.

Dynamo already produced the right results here. The shared code gave all three views set operations and blocked hashing. Then the values view had to disable eight operations and replace the hashing rule. I moved the special rules to the two views that use them. The values view could inherit the ordinary identity hash.

The outcomes matched across 1,281 local CPU cases covering dictionaries, hashing, sets and iterators. The [operator tests](https://github.com/pytorch/pytorch/blob/0df1b168e9701d5b9e52d6e3fb3daf0e945da1a2/test/dynamo/test_dicts.py#L3055-L3077) check both operand orders.

[PR #208314](https://github.com/pytorch/pytorch/pull/208314) · [Landed commit](https://github.com/pytorch/pytorch/commit/0df1b168e9701d5b9e52d6e3fb3daf0e945da1a2)

## The test I’d add before trusting the output

I’d ask what else the caller can observe. For `pop()`, one counter found a problem that checking the return value and the remaining set had missed. For an ordered set, turning it into a list makes the order visible. For a frozen set, the exception is part of the answer.

That question also led to a [separate reproduction](https://github.com/pytorch/pytorch/pull/196167#issuecomment-7385511838). An object’s `__repr__` method cleared a dictionary while Python was turning a view into text. The text should still show the original entries. Reading the view immediately afterwards should show it’s empty.

I [supplied cases for all three views](https://github.com/pytorch/pytorch/pull/202871#issuecomment-7627099489). Xuehai Pan adapted them into [one parameterised test](https://github.com/pytorch/pytorch/blob/669d446c43455c43e11ee529bc3de091ed105f79/test/dynamo/test_repr_protocol.py#L483-L508) on his branch. He [closed PR #202871 without merging it](https://github.com/pytorch/pytorch/pull/202871#issuecomment-7982826336) on 23 December 2026. I count that reproduction and test work separately from the four changes that landed.
