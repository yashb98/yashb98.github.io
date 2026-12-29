---
title: "The shuffle that broke my training data"
summary: "My 50/50 mix of two text collections did badly enough to make me inspect a single training example. Here are seven things I had to check or disclose in my Qwen3 study."
date: "2026-07-07"
tags: ["qwen3-0.6b", "methodology", "pre-registration", "reproduce-then-attribute"]
---

I wanted to know what would happen if I trained a language model on equal amounts of text from two different collections. What I actually tested on the first attempt was whether a model could learn English from scrambled words.

Both training collections worked reasonably well on their own. The mixture did so badly that I went back to the code feeding text into the model. The bug was one line long.

That was the first of seven things I wrote up in the [failure section of my Qwen3 study](https://github.com/yashb98/BuildFromScratch/blob/fe18745556e4877a0d2e804e15e423999fd40bb2/research/papers/qwen3-0.6b-study/sections/failures.tex). Six were mistakes or misleading comparisons. One was an unfinished run that needed to stay in the record.

## 1. What exactly did I shuffle?

I had two collections called DCLM-Edu and FineWeb-Edu. To check how well a model trained on either one could predict unfamiliar writing, I tested it on WikiText-2. I measured how many bits it would take to describe each byte of the text using the model's predictions. Fewer bits means better predictions.

Both sources gave me around **1.52 bits per byte**. The 50/50 mix scored **2.77**. A mixture can perform worse than either source. The size of the drop made me suspicious.

{{figure:1}}

A model learns to predict what comes next. It helps if what comes next still has something to do with what came before. My code joined two streams of tokens, the pieces of text a model reads, then shuffled the whole thing one token at a time.

Here is a small Python example. I'll use words as tokens and interleave them in a fixed order so you can see exactly what moved. My actual shuffle was random.

```python
a = "the cat sat down".split()
b = "one dog ran home".split()

mixed = [word for pair in zip(a, b) for word in pair]
print(" ".join(mixed))
# the one cat dog sat ran down home

for row in [b, a]:
    print(" ".join(row))
# one dog ran home
# the cat sat down
```

`zip` pairs the first word of one line with the first word of the other, then the second with the second. The first print takes the pairs apart and gives me one garbled sentence. The loop below it swaps two whole rows. Now *the cat* still leads to *sat down*.

I [removed the token shuffle](https://github.com/yashb98/BuildFromScratch/commit/a576baa94afde60b7212c78778a0bb18d2968bbe) and let the data loader shuffle complete windows of 4,096 tokens. In a short check, the training penalty fell from 11.65 to 8.04 in 30 steps. Before the fix it had barely moved from 11.

That was enough to justify a fresh run. I discarded the broken one. On the [new WikiText-2 comparison](https://github.com/yashb98/BuildFromScratch/blob/fe18745556e4877a0d2e804e15e423999fd40bb2/Qwen3-0.6B/experiments/2026-06-26_qwen3-0.6b_data-mix-composition/verdict.json), the mix averaged 1.500 bits per byte. The small difference from FineWeb-Edu alone was within the uncertainty across runs.

## 2. Did I mark the same answers?

A later comparison suggested that training a model to predict only the solution to a maths problem gave it a 0.68-point advantage in perplexity, a measure of how surprised it was by the text.

I had also marked that model on solutions alone. The other model had to predict the questions as well. When I marked both on the same unseen answers, the advantage fell to **0.009** points. Including questions for both put the other model ahead by **0.006**.

I kept the first numbers as a warning and based the conclusion on the shared test. [Four tokens are enough to recreate the mistake](the-win-that-was-not.html).

## 3. Which run did that log line belong to?

My first draft said the model had produced zero answers that passed a maths checker. The [log really does say zero on line three](https://github.com/yashb98/BuildFromScratch/blob/fe18745556e4877a0d2e804e15e423999fd40bb2/Qwen3-0.6B/experiments/2026-07-02_qwen3-0.6b_grpo-phase2/train_rft_seed0.log#L1-L6). It also says [352 on line 306](https://github.com/yashb98/BuildFromScratch/blob/fe18745556e4877a0d2e804e15e423999fd40bb2/Qwen3-0.6B/experiments/2026-07-02_qwen3-0.6b_grpo-phase2/train_rft_seed0.log#L304-L308).

{{figure:2}}

The first run was a smoke test, a single step to check that the code ran. The full experiment started two lines later in the same file. Each of 300 steps gave the model 16 problems and eight attempts per problem. That gave me 38,400 answers. The checker accepted 352, or **0.92%**.

Here’s how I checked that percentage once I had picked the right part of the log.

```python
steps = 300
problems_per_step = 16
tries_per_problem = 8
accepted = 352

problems = steps * problems_per_step
attempts = problems * tries_per_problem
print(attempts)  # 38400
print(f"{accepted / attempts:.2%}")  # 0.92%
```

The last line prints the percentage of attempts that passed. To work out the fraction of problems the model solved at least once, I’d need to group the answers by problem first. Eight correct answers to the same question would then count once.

I kept the accepted answers to train on again, a technique called rejection fine-tuning. It still didn't produce a clear improvement over the starting model. But there is a big difference between collecting too few useful examples and collecting none. I [corrected the result on 6 July](https://github.com/yashb98/BuildFromScratch/blob/fe18745556e4877a0d2e804e15e423999fd40bb2/Qwen3-0.6B/experiments/2026-07-02_qwen3-0.6b_grpo-phase2/verdict.json).

<details markdown="1">
<summary>Why I stopped the reinforcement learning experiment</summary>

I also tested GRPO, a training method that compares several attempts at the same problem and uses their relative rewards to guide the model.

Before running it, I required the resulting model to beat both the starting model and a version trained with random rewards. The confidence intervals on the evaluation scores had to separate. That last comparison helped check whether the real reward was doing useful work.

[The fraction of correct attempts](https://github.com/yashb98/BuildFromScratch/blob/fe18745556e4877a0d2e804e15e423999fd40bb2/Qwen3-0.6B/results/grpo_rewards.json) averaged 0.91% in the first 50 steps and 0.80% in the last 50. On neither evaluation set did GRPO clear both requirements. I stopped before the larger third phase. I ran one seed, so this was a decision about whether to spend more compute on this recipe.

</details>

## 4. Did the two numbers come from the same row?

I had paired a result from my longer run with the much smaller data budget from an earlier experiment. Both numbers appeared in the study. They had never happened together.

{{figure:3}}

The original model's validation perplexity was 13.40. The short run scored 46.31. Divide 46.31 by 13.40 and you get about 3.5. The longer run scored 28.65, giving a ratio of 2.14.

For the data comparison I used an estimated 36 trillion tokens for the original model. The short run used about one part in 275,000 of that amount. The longer run used about one part in 30,000. [The results file keeps both ratios beside their own token counts](https://github.com/yashb98/BuildFromScratch/blob/fe18745556e4877a0d2e804e15e423999fd40bb2/Qwen3-0.6B/results/gap_to_original.json). Each row is a single run. Those ratios describe this comparison and say little about other models or workloads.

## 5. Where did the unfinished run go?

One experiment changed how much of each attention head carried information about position in the text. The [10% version](https://github.com/yashb98/BuildFromScratch/blob/fe18745556e4877a0d2e804e15e423999fd40bb2/Qwen3-0.6B/README.md#L121-L124) stopped at step 5,450 of 18,150. Its last recorded evaluation, at step 4,000, gave a perplexity of 50.71.

If I left it out, readers would only see experiments that finished. If I ranked it alongside the others, I would be comparing different amounts of training. I labelled it **incomplete** and kept the step count.

## 6. Which summary was current?

For one experiment I gradually lowered the learning rate. My tracking file described the evidence as preliminary in one field and called the result a win in another.

The missing check measured how well the model could use longer stretches of context. Once that check finished, I updated the verdict but left the earlier label behind. The [completed evaluation record](https://github.com/yashb98/BuildFromScratch/blob/fe18745556e4877a0d2e804e15e423999fd40bb2/Qwen3-0.6B/experiments/2026-06-30_qwen3-0.6b_midtrain-anneal/verdict.json) lists which checks ran. That's the file I'd use to generate both labels.

## 7. Does the cited file contain the number?

I cited [a file that checks model outputs](https://github.com/yashb98/BuildFromScratch/blob/fe18745556e4877a0d2e804e15e423999fd40bb2/Qwen3-0.6B/builds/2026-06-08_reproduce-faithful_qwen3-0.6b/results/verify.json) for my count of 596,049,920 parameters. Open it and you'll find that both implementations completed “The capital of France is” with “Paris”. Try finding the parameter count.

The [training log](https://github.com/yashb98/BuildFromScratch/blob/fe18745556e4877a0d2e804e15e423999fd40bb2/Qwen3-0.6B/experiments/2026-06-27_qwen3-0.6b_sft-3seed/results/sft_seed0.log#L6) gives the exact count. The [build test](https://github.com/yashb98/BuildFromScratch/blob/fe18745556e4877a0d2e804e15e423999fd40bb2/Qwen3-0.6B/builds/2026-06-08_reproduce-faithful_qwen3-0.6b/test_model.py#L74-L81) also gives the expected count, but accepts a difference under 1%. That distinction matters if someone wants to check every digit.

## The check I'd take to a serving benchmark

Before I trust a result now, I try to follow one example all the way through. For training, I want to read the text after the loader has prepared it. For an inference server, I want to see one request, its reply and the rule that decided whether the reply helped.

It's the same question I should have asked before the first data-mix run. **What did the model actually see?**

[Explore the seven training comparisons](../research.html#results) · [Read the study overview](../index.html#results) · [See the evaluation example](the-win-that-was-not.html)
