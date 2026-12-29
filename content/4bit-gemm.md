---
title: "How I picked a faster 4-bit kernel on GB10"
summary: "The same four rows took 350.9 microseconds with one GPU kernel and 188.5 with another. Here’s how I decided when bitsandbytes should switch."
date: "2026-12-29"
---

On my NVIDIA GB10, I timed a calculation that language models do over and over. It took 350.9 microseconds. I changed which piece of code the GPU ran, and the same calculation took 188.5 microseconds. Both pieces of code were already in the library.

Then I gave them two more rows of numbers. The faster one kept its lead, but much of the advantage disappeared.

That’s the problem I worked on in bitsandbytes, a library that helps run models with less memory. Each GPU routine is called a **kernel**. The code that picks a kernel is called a **dispatcher**. I needed a rule that could make a good choice before doing the calculation.

## What’s in a row?

When a language model generates text, it repeatedly turns lists of numbers into new lists. A linear layer does this by combining each input row with weights the model learnt during training. Think of each row of weights as one recipe for mixing the input numbers.

Here’s a tiny version you can run in plain Python. I’ve written out the weights after decoding them and left out the optional bias, an extra number the layer can add to each result.

```python
inputs = [[1, 2, 3], [2, 0, 1]]
weights = [[2, 1, 0], [0, 1, 1]]

def mix(row, recipe):
    pairs = zip(row, recipe)
    return sum(x * w for x, w in pairs)

result = [[mix(row, w) for w in weights]
          for row in inputs]
print(result)  # [[4, 5], [4, 1]]
```

The function `zip` pairs each input number with the weight in the same position. Then `sum` adds the products. Take the first input, `[1, 2, 3]`. The first recipe doubles the first number, keeps the second and ignores the third. That gives `1 × 2 + 2 × 1 + 3 × 0 = 4`. The second recipe adds the last two numbers, giving 5.

In the drawing I’ve turned each recipe from a row into a column so you can follow the multiplication across and down. That rearrangement is called a **transpose**.

{{figure:1}}

The GPU code calls the number of input rows **M**, the length of each row **K** and the number of recipes **N**. Our example has M = 2, K = 3 and N = 2. The result has M rows and N columns. This kind of matrix multiplication is often called GEMM.

In the run that took 350.9 microseconds, M was just four. Yet each row had 8,192 numbers and there were 8,192 recipes. That’s over 67 million weights to handle for four input rows.

## How much do we unpack?

With 4-bit weights, each weight gets a small code. Two codes fit in a byte. The 8,192 × 8,192 table takes **32 MiB** for the codes alone. Expanding every weight to a 16-bit number would take **128 MiB**. That comparison leaves out the extra information used to decode the weights.

The library can unpack the whole table, write it to memory and let PyTorch’s `linear` operation read it back. Or a custom CUDA kernel can unpack smaller pieces as it multiplies. The second option saves a trip through memory for the expanded table. Which option wins depends partly on how much useful work each kernel can do with the data it reads.

{{figure:2}}

I made two changes. One decides when to use a custom kernel. The other chooses between two custom kernels. **The four-row speedup came from the second change.**

## Where I drew the first boundary

My DGX Spark has a GB10 GPU. Its hardware version is 12.1, written `sm121`. The Python dispatcher had been applying rules tuned for a different family, `sm89`. On the GB10’s shared LPDDR5X memory, I found that unpacking the whole table remained costly even for some larger batches.

The dispatcher estimates how many groups of 64 output columns it has to work on. At N = 3,072, that gives 48 groups. The GB10 has 48 processing units, called streaming multiprocessors or SMs. Having enough groups to give each SM one is the threshold the code calls a *wave*.

Here’s the [branch I added in Python](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/0b3a226a25cc9817f1b41205679cdf27e11379b9/bitsandbytes/backends/cuda/ops.py#L761-L770). Earlier checks have already handled special cases by this point.

```python
if is_sm121:
    if n_blocks >= num_sms:
        return M <= 256
```

With 48 groups and 256 input rows the function returns `True` and selects the custom kernel. At 384 rows the branch returns `False`. With fewer than 48 groups, execution continues to the shared rules below.

Why stop at 256? At 384 rows the custom path still won on 10 of 14 shapes across five measurement sessions. But when N and K were both 3,072, its speed relative to the alternative ranged from 0.86× to 0.94×. Extending the rule would have slowed that case down. I also dropped a rule for smaller grids because at N = 2,560 the winner depended heavily on K and M.

In [PR #2030](https://github.com/bitsandbytes-foundation/bitsandbytes/pull/2030), I compared 60,720 decisions across hardware profiles, number formats and shapes. Exactly 216 switched, all towards the custom path on `sm121` with M between 48 and 256. This checks the rule’s reach. The timing experiments used sequences of layer shapes with another job on the machine, so they tell me little about the wait for a complete answer.

## Why four rows slipped through

Inside the custom path, one kernel has groups of threads perform arithmetic in parallel, known as SIMT. The other uses instructions that multiply and accumulate small blocks of numbers, known as MMA. With only a few rows and a wide output, SIMT can make better use of the available memory bandwidth.

The [CUDA dispatcher](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/d2d08f6d676758ffcba9abcb7e8ef42ed2d88370/csrc/gemm_4bit.cu#L74-L104) already had a rule for this on version 12.0. My GB10 had the required 48 SMs, but reported version **12.1**.

I added 12.1 to [that rule](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/d2d08f6d676758ffcba9abcb7e8ef42ed2d88370/csrc/gemm_4bit.cu#L87-L99). Here’s a runnable Python translation of just the new condition for eligible 16-bit inputs on a GB10.

```python
def wide_on_gb10(m, n, sms):
    row_groups = (m + 31) // 32
    column_groups = (n + 63) // 64
    blocks = row_groups * column_groups
    return sms >= 48 and m <= 6 and blocks >= sms

print(wide_on_gb10(4, 8192, 48))  # True
print(wide_on_gb10(8, 8192, 48))  # False
```

The first two lines round up to whole groups. Four rows fit in one group of 32, and 8,192 columns form 128 groups of 64. That makes 128 candidate MMA blocks, comfortably above 48. Eight rows still fit in one group, but they exceed the six-row limit. A `False` here leaves the choice to the other rules.

I left the separate `highbw_gddr` rule alone. Extending it would also affect four-row cases with less than a wave of work, where I hadn’t tested that broader change.

## What two more rows cost

{{figure:3}}

I built both versions for the same GB10. For each case I warmed up eight times and took the median of 25 timed repetitions. BF16 and FP16 are two 16-bit formats for the inputs. The weights stayed at four bits. Speedup is the old time divided by the new time.

| Input type | M | N | K | Before (µs) | After (µs) | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 4 | 4096 | 4096 | 83.6 | 60.5 | 1.38× |
| BF16 | 6 | 4096 | 4096 | 90.6 | 80.1 | 1.13× |
| BF16 | 4 | 8192 | 8192 | 350.9 | 188.5 | 1.86× |
| BF16 | 6 | 8192 | 8192 | 347.4 | 268.0 | 1.30× |
| FP16 | 4 | 14336 | 4096 | 249.4 | 167.4 | 1.49× |
| FP16 | 6 | 5120 | 13824 | 299.7 | 290.0 | 1.03× |
| BF16 | 4 | 8960 | 1536 | 66.5 | 55.3 | 1.20× |
| FP16 | 4 | 6144 | 4096 | 95.4 | 81.3 | 1.17× |

For the 8,192-wide case, the old kernel took almost the same time at four and six rows. The new one took 79.5 microseconds longer at six. That’s how a 1.86× advantage shrank to 1.30×.

## The speedup I couldn’t reproduce

I also timed five cases where the kernel choice stayed the same. One looked like an easy win. At M = 64 and N = K = 8,192 in FP16, the time fell from 447.1 to 378.5 microseconds. Both builds ran the same MMA kernel.

I repeated that comparison three times per version. The original took 430.1–432.1 microseconds and the changed build took 440.8–442.9. The lead switched sides. I excluded that result, and I’d treat the smallest gain in the table, 1.03×, cautiously too.

The functional and automatic differentiation tests had identical outcomes on both builds, including one existing distributed checkpoint failure. Six small cases at N = K = 2,048 still chose SIMT through a different rule even though MMA measured faster. Those are the cases I’d investigate next.

Both the [Python change](https://github.com/bitsandbytes-foundation/bitsandbytes/commit/0b3a226a25cc9817f1b41205679cdf27e11379b9) and the [CUDA change](https://github.com/bitsandbytes-foundation/bitsandbytes/commit/d2d08f6d676758ffcba9abcb7e8ef42ed2d88370) landed upstream. [PR #2039](https://github.com/bitsandbytes-foundation/bitsandbytes/pull/2039) has the controls and hardware measurements. I measured eight rerouted cases on one GB10. I’d need to time the whole model to say how much sooner a user would see the next token.
