---
title: "Why my training run needed 10 GB for one number"
summary: "A single table of next-token scores was big enough to crash my GB10 at a larger batch size. I followed the allocation into PyTorch and tested three ways to calculate the loss on a T4."
date: "2026-07-08"
tags: ["cuda", "memory", "cross-entropy", "liger", "kaggle", "qwen3-0.6b"]
---

On 8 June I tried to find out how many tokens a second my NVIDIA GB10 could handle. I increased the number of sequences it worked on at once. The machine needed a hard reboot.

I traced the problem to a line that changed the precision of some numbers. At the size I was testing, that line needed **almost 40 GB for a single temporary table**. Even after I cut the batch to a quarter of the size, the table alone would still take 9.96 GB.

At the end of the calculation I wanted one number. What was in all those rows?

## A very wide answer sheet

Imagine a language model that knows just four words. Give it three places to predict the next word. In the training text, the right answers at those places happen to be *cat*, *sat* and *slept*.

For each place, the model gives every possible next word a score. That makes three rows of four numbers. These raw scores are called **logits**. A high score for *cat* means very little on its own. If *dog* has an even higher score, the model might still be betting on the wrong word.

{{figure:1}}

The training code turns each row into probabilities and looks up the probability it gave the right answer. Confident mistakes cost more than near misses. The average penalty across the rows is called **cross-entropy loss**. During training I also need to know how each weight should change to reduce that loss.

My Qwen3 model has about 596 million parameters. At each position its final layer turns 1,024 numbers into **151,936 scores**, one for every entry in the vocabulary. A token can be a piece of a word, a space or punctuation. It gets a column either way.

Here's a memory estimate you can run in plain Python. It allocates no GPU memory.

```python
def table_gb(sequences):
    positions = sequences * 4096
    scores = positions * 151_936
    return scores * 4 / 1_000_000_000

for count in (4, 16):
    print(count, round(table_gb(count), 2))
# 4 9.96
# 16 39.83
```

Each sequence supplies 4,096 rows. At four sequences I have 16,384 rows. Each score takes four bytes after the conversion to 32-bit floating point, usually called FP32. The answer is in decimal gigabytes. The model weights, any lower-precision copy of the scores and the memory needed to work backwards through the model all come on top.

On the GB10 the CPU and GPU share memory. Running the GPU out of room can leave the rest of the machine struggling too. I [capped the PyTorch allocator at 85%](https://github.com/yashb98/BuildFromScratch/blob/fe18745556e4877a0d2e804e15e423999fd40bb2/Qwen3-0.6B/builds/2026-06-08_reproduce-faithful_qwen3-0.6b/README.md#L28-L32) and kept four sequences in memory at a time. I could still train on 16 sequences per update by adding up the contributions from four smaller batches.

## Where to cut the table

My first fix was to change **when** the code converted the scores to FP32. Here is the loop from my [training code](https://github.com/yashb98/BuildFromScratch/blob/fe18745556e4877a0d2e804e15e423999fd40bb2/Qwen3-0.6B/builds/2026-06-08_reproduce-faithful_qwen3-0.6b/train_qwen3.py#L81-L106).

```python
for i in range(0, n, chunk):
    total = total + F.cross_entropy(
        flat[i:i + chunk].float(), tgt[i:i + chunk], reduction="sum"
    )
return total / n
```

Read `flat` as the table and `tgt` as the list of correct answers. The slice picks some rows. Only then does `.float()` make the wide, four-byte copy. My trainer takes up to 8,192 rows at a time.

Why ask for a sum? Suppose three rows have penalties of 1, 3 and 8. With a chunk size of two, the first chunk contributes 4 and the second contributes 8. Dividing their total by three gives **4**. If I averaged the two chunk averages instead, I would get **5**. The last row would count twice as much as either of the others.

{{figure:2}}

There is a catch. That loop receives a table of scores that the model has already built. It limits the size of each FP32 conversion. It still needs the earlier scores, and PyTorch can keep intermediate values for the backward pass.

[Liger's fused linear cross-entropy](https://github.com/linkedin/Liger-Kernel) starts one step earlier. It takes a piece of the model's output, computes the vocabulary scores for those positions and works out their contribution to the loss and gradients together. That lets it move on without storing a full table of scores for every position at once.

## Did the smaller calculation give the same answer?

I tested the final layer on a 16 GB NVIDIA T4 on Kaggle. Before comparing memory, I checked the loss against a straightforward FP32 implementation. I also compared the **gradients**, the numbers that tell training how a small change to an input or weight would affect the loss.

The loss differed by about 9.5 × 10⁻⁷. The largest absolute differences were 1.8 × 10⁻⁷ for the inputs to the final layer and 2.4 × 10⁻⁷ for its weights. Small differences remained.

I then trained just that last layer for 150 steps on fixed synthetic data. The two curves were close enough to sit on top of each other at this scale.

![On a 150-step synthetic test, the FP32 reference and fused loss curves overlap at the scale of the plot.](convergence.png)

This checks a particular layer on a controlled input. A full training run would put many more decisions between a small numerical difference and the final model.

## What fit on the T4?

I kept the vocabulary and hidden width fixed, used 16-bit inputs and increased the number of positions. I compared the straightforward calculation, the same workload with PyTorch's compiler and Liger's fused version. My GB10 trainer's manual loop was a separate fix.

{{figure:3}}

The table gives peak memory in GB for this final-layer benchmark. A dash means the GPU ran out of memory.

| Positions | Plain PyTorch | `torch.compile` | Liger |
| ---: | ---: | ---: | ---: |
| 1,024 | 3.77 | 2.53 | 3.15 |
| 2,048 | 5.64 | 2.84 | 3.16 |
| 4,096 | 9.38 | 3.48 | 3.17 |
| 8,192 | — | 4.74 | 3.20 |
| 16,384 | — | 7.26 | 3.25 |
| 32,768 | — | 12.30 | 3.36 |

For 1,024 positions the compiled version used the least memory. At 16,384 positions, the size I cared about, Liger saved **4.01 GB** compared with the compiled version. Doubling the number of positions again added just 0.11 GB to Liger's measured peak.

Would I choose it for speed? On this T4, Liger was slower than plain PyTorch at sizes where both ran. I would use these figures to decide what fits, then time the whole training step on the machine I planned to use.

<details markdown="1">
<summary>Why the fourth method is missing</summary>

I also tried [Cut Cross-Entropy](https://github.com/apple-aiml-research/ml-cross-entropy), or CCE. The kernel I tried asked for 96 KB of fast shared memory per block of GPU threads. My T4 offered 64 KB. I have no T4 result for it.

For context, [Table 1 of the CCE paper](https://arxiv.org/html/2411.09009v2) reports a different test on an A100 using Gemma 2, 8,192 tokens and a vocabulary of 256,000. The loss and gradient together took 208 ms for the baseline, 143 ms with the compiler, 304 ms for Liger and 145 ms for CCE. Those are the authors' measurements on their workload.

The authors also describe changes needed for pretraining when they tried skipping tiny gradient contributions. I would compare the filtered and full-gradient paths across several seeds before using that shortcut in a longer run.

</details>

## Check the next run before it starts

For a different model, start with its vocabulary size, the number of positions processed together and the bytes per score. That tells you how much room one copy needs. To find the actual peak, measure the code that creates, converts and uses it.

[Open my Kaggle notebook](https://www.kaggle.com/code/yashbishnoi98/killing-the-10-gb-logit-tensor) for the T4 experiment. The [GB10 build notes](https://github.com/yashb98/BuildFromScratch/blob/fe18745556e4877a0d2e804e15e423999fd40bb2/Qwen3-0.6B/builds/2026-06-08_reproduce-faithful_qwen3-0.6b/README.md#L28-L32) cover the crash and the limits I used afterwards. For the two approaches to reducing memory, see the [Liger paper](https://arxiv.org/abs/2410.10989) and the [Cut Cross-Entropy paper](https://arxiv.org/abs/2411.09009).
