"""Small offline examples from Yash Bishnoi’s engineering notes. Python 3.9+."""


# writing/allocation-counter.html#code-3
print('— One CUDA counter, two full memory reports · Why zero would be the wrong default —')
def count(stats):
    group = stats.get("allocation", {})
    totals = group.get("all", {})
    return totals.get("allocated")

print(count({"allocation": {"all": {"allocated": 18}}}))
print(count({"allocation": {"all": {"allocated": 0}}}))
print(count({}))


# writing/stale-cuda-graphs.html#code-1
print('— When a CUDA graph keeps running yesterday’s code · Two GPUs, one undo button —')
rank_0 = ["swap", "compact"]
rank_1 = ["swap"]
print(rank_0.pop())
print(rank_1.pop())


# writing/one-less-graph-scan.html#code-1
print('— Why search the same CUDA graph twice? · Try it with five letters —')
graph = dict(A="load", B="old", C="add", D="old", E="save")
targets = [node for node in graph if graph[node] == "old"]
print(targets)

for node in targets:
    graph[node] = "new"

print([node for node in graph if graph[node] == "old"])


# writing/4bit-gemm.html#code-1
print('— How I picked a faster 4-bit kernel on GB10 · What’s in a row? —')
inputs = [[1, 2, 3], [2, 0, 1]]
weights = [[2, 1, 0], [0, 1, 1]]

def mix(row, recipe):
    pairs = zip(row, recipe)
    return sum(x * w for x, w in pairs)

result = [[mix(row, w) for w in weights]
          for row in inputs]
print(result)  # [[4, 5], [4, 1]]


# writing/4bit-gemm.html#code-3
print('— How I picked a faster 4-bit kernel on GB10 · Why four rows slipped through —')
def wide_on_gb10(m, n, sms):
    row_groups = (m + 31) // 32
    column_groups = (n + 63) // 64
    blocks = row_groups * column_groups
    return sms >= 48 and m <= 6 and blocks >= sms

print(wide_on_gb10(4, 8192, 48))  # True
print(wide_on_gb10(8, 8192, 48))  # False


# writing/torchdynamo.html#code-1
print('— Why did a compiled Python set call my code twice? · Catching the extra call —')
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


# writing/torchdynamo.html#code-6
print('— Why did a compiled Python set call my code twice? · Which parts of a dictionary behave like sets? —')
scores = {"a": 1, "b": 2}
print(scores.keys() & {"b", "c"})   # {'b'}
print(scores.items() & {("a", 1)})  # {('a', 1)}

values = scores.values()
print(list(values))  # [1, 2]
print(hash(values) == object.__hash__(values))  # True


# writing/killing-the-10-gb-tensor.html#code-1
print('— Why my training run needed 10 GB for one number · A very wide answer sheet —')
def table_gb(sequences):
    positions = sequences * 4096
    scores = positions * 151_936
    return scores * 4 / 1_000_000_000

for count in (4, 16):
    print(count, round(table_gb(count), 2))
# 4 9.96
# 16 39.83


# writing/the-win-that-was-not.html#code-1
print('— How the same model got two scores before training began · Give one model two marks —')
from math import log2

def perplexity(probabilities):
    bits = [-log2(p) for p in probabilities]
    return 2 ** (sum(bits) / len(bits))

question = [1/8, 1/8]
answer = [1/2, 1/2]

print(perplexity(question + answer))  # 4.0
print(perplexity(answer))             # 2.0


# writing/the-win-that-was-not.html#code-2
print("— How the same model got two scores before training began · The check I'd run first next time —")
left = [("doc7", 3), ("doc7", 4)]
right = [("doc7", 2), ("doc7", 4)]

print(len(left) == len(right))  # True
print(sorted(left) == sorted(right))  # False


# writing/what-the-gates-caught.html#code-1
print('— The shuffle that broke my training data · 1. What exactly did I shuffle? —')
a = "the cat sat down".split()
b = "one dog ran home".split()

mixed = [word for pair in zip(a, b) for word in pair]
print(" ".join(mixed))
# the one cat dog sat ran down home

for row in [b, a]:
    print(" ".join(row))
# one dog ran home
# the cat sat down


# writing/what-the-gates-caught.html#code-2
print('— The shuffle that broke my training data · 3. Which run did that log line belong to? —')
steps = 300
problems_per_step = 16
tries_per_problem = 8
accepted = 352

problems = steps * problems_per_step
attempts = problems * tries_per_problem
print(attempts)  # 38400
print(f"{accepted / attempts:.2%}")  # 0.92%


# writing/graph-timings.html#code-1
print('— When the right GPU timing leads to the wrong decision · Take one worker away —')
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


# helion-gb10.html#code-1
print('— A shared-memory limit in Helion · A limit that applies to each block —')
limit = 101_376
for required in (147_456, 143_360):
    excess = max(0, required - limit)
    print(excess)  # 46080, then 41984
