---
title: "Which 4-bit kernel should a GB10 run?"
summary: "On one GB10, a matrix multiplication that took 350.9 microseconds finished in 188.5 after I changed a dispatch rule."
date: "2026-12-29"
---

On one GB10, a matrix multiplication that took 350.9 microseconds finished in 188.5 after I changed a dispatch rule. Both kernels already existed in bitsandbytes. The interesting part was deciding which shapes should switch.

## Two decisions before the first multiply

A 4-bit linear layer stores its weights in a compact format. Multiplying by those weights requires converting the numbers into a form the GPU can use. The best way to do that depends on the shape of the work.

I use three letters from the code. **M** counts input rows, **K** counts numbers in each row and **N** counts output features. An input with shape `M × K` produces an output with shape `M × N`. A short batch can have just four rows and still produce thousands of numbers per row.

The library makes two decisions.

1. **In Python**, should it unpack the weights and call PyTorch’s `linear`, or use a custom CUDA kernel that handles 4-bit weights directly?
2. **Inside the custom path**, which implementation should run? One uses groups of GPU threads doing arithmetic together (SIMT). Another processes blocks of the matrix using matrix multiply-accumulate instructions (MMA).

I changed those decisions in two separate pull requests. The 350.9 to 188.5 microsecond result comes from the second one.

## First, decide when to keep the custom kernel

The GB10 in my DGX Spark reports compute capability 12.1, written `sm121` in the code. The Python dispatcher had been giving it fallback rules calibrated for a different GPU family, `sm89`. On the GB10’s shared LPDDR5X memory, unpacking a whole weight matrix and then reading it for a separate linear operation remained expensive over a wider range of input sizes.

The code estimates how many blocks of work it has. An SM is a processing unit on the GPU. Enough blocks to give each SM at least one is called a wave. I added this branch to [the Python dispatcher](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/0b3a226a25cc9817f1b41205679cdf27e11379b9/bitsandbytes/backends/cuda/ops.py#L761-L770).

```python
if is_sm121:
    if n_blocks >= num_sms:
        return M <= 256
```

Why stop at 256? At 384 rows the custom path still won on 10 of 14 shapes across five sessions. But for the 3072 by 3072 case, its speed relative to the alternative was only 0.86× to 0.94×. A blanket extension would have picked a slower path there.

I also dropped a broader rule for less than one wave. At N = 2560 the answer depended too much on K and M. I left those shapes on the existing shared rules.

Comparing old and new decisions across 60,720 combinations of architecture, data type and shape produced 216 changes. Every change selected the custom path on `sm121`, at M between 48 and 256. That checks the scope of [PR #2030](https://github.com/bitsandbytes-foundation/bitsandbytes/pull/2030) on the enumerated inputs. I timed synthetic sequences of projection shapes on a machine with another job resident. This limits what the timings can tell me about model latency.

## Then, decide how to handle four or six rows

The second decision happens in [the CUDA dispatcher](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/d2d08f6d676758ffcba9abcb7e8ef42ed2d88370/csrc/gemm_4bit.cu#L87-L99). With very few rows and a wide output, the SIMT path can use memory bandwidth more efficiently. The existing rule already covered `sm120`. My GB10 had the required 48 SMs but failed the minor-version check.

I extended `wide_n_simt` to include `sm121` only when all three conditions hold.

- The GPU has at least 48 SMs.
- The input has at most six rows.
- The candidate MMA grid has at least as many blocks as SMs.

One tempting shortcut was to extend a different rule for fast graphics memory. That would also have changed four-row cases with less than a wave of work. I had no measurements to justify that extension.

## The eight cases I timed

<figure class="flow"><figcaption>One BF16 shape · M = 4, N = K = 8192 · lower is better</figcaption><div class="measure"><span>Before</span><i aria-hidden="true" class="mini-bar" style="--w:100%"></i><strong>350.9 µs</strong></div><div class="measure"><span>After</span><i aria-hidden="true" class="mini-bar" style="--w:53.72%"></i><strong>188.5 µs</strong></div></figure>

I built both versions for the same GB10. Each entry shows median kernel time in microseconds after eight warm-ups and 25 timed repetitions. “Speedup” divides the original time by the changed time.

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

The two 8192 by 8192 rows show why the shape belongs next to the speedup. Adding just two rows reduced the observed advantage from 1.86× to 1.30×.

## The result I left out of the speedup claim

I timed five controls that should have kept their original kernel. One looked surprisingly good. At M = 64, N = K = 8192 in FP16, the time fell from 447.1 to 378.5 microseconds. Both builds selected the same MMA path.

I repeated that comparison three times per version. The original took 430.1–432.1 microseconds and the changed build took 440.8–442.9. The apparent win reversed. I left it out of the claim. That variation also makes me cautious about the smallest measured gain of 1.03×.

The functional and autograd checks had identical outcomes across builds, including one existing distributed checkpoint test failure. Six small cases at N = K = 2048 still chose SIMT through a different rule even though MMA measured faster. The eight results above cover only the rerouted cases I timed on one machine. I did not measure an end-to-end model speedup.

The [Python change](https://github.com/bitsandbytes-foundation/bitsandbytes/commit/0b3a226a25cc9817f1b41205679cdf27e11379b9) and [CUDA change](https://github.com/bitsandbytes-foundation/bitsandbytes/commit/d2d08f6d676758ffcba9abcb7e8ef42ed2d88370) both landed upstream. [PR #2039](https://github.com/bitsandbytes-foundation/bitsandbytes/pull/2039) has the hardware measurements, controls and dispatch checks.
