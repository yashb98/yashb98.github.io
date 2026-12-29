---
title: "How the same model got two scores before training began"
summary: "One checkpoint scored 14.262 in one log and 15.083 in another. A four-token example shows why an apparent advantage for response masking shrank from 0.679 to 0.009 perplexity points."
date: "2026-07-07"
tags: ["qwen3-0.6b", "sft", "evaluation", "reproduce-then-attribute"]
---

The clue was on line seven of two training logs. I loaded exactly the same model twice. Before either copy had taken a single training step, [one scored 14.262](https://github.com/yashb98/BuildFromScratch/blob/fe18745556e4877a0d2e804e15e423999fd40bb2/Qwen3-0.6B/experiments/2026-06-27_qwen3-0.6b_sft-3seed/results/sft_seed0.log#L6-L8) and [the other scored 15.083](https://github.com/yashb98/BuildFromScratch/blob/fe18745556e4877a0d2e804e15e423999fd40bb2/Qwen3-0.6B/experiments/2026-06-27_qwen3-0.6b_sft-3seed/results/ctrl_seed0.log#L6-L8).

How could one copy already be ahead?

The logs also printed how many pieces of text each copy had been marked on. The first had **159,582**. The second had **163,840**. I had given them different tests.

That difference mattered because, by the end of training, my results seemed to show that one way of teaching a language model to answer maths questions worked better than the other.

## The question I wanted to answer

Imagine a worked example in a maths book. There is a question, then a solution. Should a model practise predicting every part of the example, or just the solution?

Language models read little pieces of text called tokens. Both of my models saw every token. I changed which mistakes counted towards the training penalty, or **loss**.

- **Response masking.** The model reads the question for context. Only mistakes on the solution count. This is the version of supervised fine-tuning, or SFT, that I tested.
- **Continued training.** Mistakes on both the question and the solution count. This gave me a comparison using the same text and the same amount of training.

I ran each recipe three times with different random seeds. To compare them I used **perplexity**, a measure of how surprised a model is by the text it actually sees. Lower is better when both models are predicting the same set of tokens. A lower score on worked solutions alone doesn't tell me how many fresh problems the model will solve.

At the end, the training logs gave me averages of 11.595 with masking and 12.273 without it. Using the three runs per recipe before rounding their averages, that looked like an advantage of **0.679 points** for masking.

{{figure:1}}

The [first results file](https://github.com/yashb98/BuildFromScratch/blob/fe18745556e4877a0d2e804e15e423999fd40bb2/Qwen3-0.6B/experiments/2026-06-27_qwen3-0.6b_sft-3seed/verdict.json) warned me about the comparison. The [quick check](https://github.com/yashb98/BuildFromScratch/blob/fe18745556e4877a0d2e804e15e423999fd40bb2/Qwen3-0.6B/experiments/2026-06-27_qwen3-0.6b_sft-3seed/reasoning_eval.py#L4-L13) reused training examples with their original scoring rules still attached. The masked run got marked on answers alone. Its comparison had to predict the questions as well.

## Give one model two marks

Here is a four-token example you can run in Python. Imagine the model assigns a probability of one in eight to each correct question token and one in two to each correct answer token. The predictions stay fixed.

```python
from math import log2

def perplexity(probabilities):
    bits = [-log2(p) for p in probabilities]
    return 2 ** (sum(bits) / len(bits))

question = [1/8, 1/8]
answer = [1/2, 1/2]

print(perplexity(question + answer))  # 4.0
print(perplexity(answer))             # 2.0
```

Think of bits as a way of counting surprise. A one-in-two prediction costs one bit. A one-in-eight prediction costs three, because halving the chances three times takes you from one to one eighth. That's what `-log2(p)` calculates.

{{figure:2}}

Scoring all four tokens gives an average of two bits, so the last line of the function gives two raised to the power of two, or **4**. Scoring just the answer gives one bit on average, or **2**. I can make the score look twice as good without changing a single prediction.

I exaggerated the difference in this example. In the real experiment the questions made up only a small slice of the training text. Still, including them in just one score made the comparison hard to interpret.

## A test all seven models had to sit

I went back to the original checkpoint and the six trained copies. I used a separate set of **66 OpenR1-Math documents** held out of training. I split at the document level and screened for repeated stretches of text using a 13-gram overlap check.

I [reconstructed the start of each answer](https://github.com/yashb98/BuildFromScratch/blob/fe18745556e4877a0d2e804e15e423999fd40bb2/Qwen3-0.6B/experiments/2026-06-27_qwen3-0.6b_sft-3seed/reasoning_eval.py#L16-L22) from the prompt and used that boundary for every model. The boundary can be off by a few tokens where the question joins the answer. Either way, each model now faced exactly the same 228,529 marked tokens.

{{figure:3}}

The starting model scored 14.127. After the extra maths training the masked versions averaged 11.573, and the others averaged 11.582. Both improved by about **18%**. The gap between the two recipes was just **0.009 points**.

For a second check I counted both questions and answers for everyone. That removed the need to estimate where the answer started. The order flipped. The control edged ahead by about **0.006 points**.

That leaves me comfortable saying that both recipes helped the model predict these solutions. I wouldn't recommend response masking over continued training on the strength of these runs. I would want to see whether the difference holds on new problems, especially ones with much longer questions.

<details markdown="1">
<summary>What happened to the narrow confidence interval?</summary>

I subtracted the masked score from the control score, so a positive difference favours masking. These are the [recorded differences](https://github.com/yashb98/BuildFromScratch/blob/fe18745556e4877a0d2e804e15e423999fd40bb2/Qwen3-0.6B/results/sft_null.json) and 95% confidence intervals across the three runs per recipe.

| Scoring rule | Difference | 95% interval |
| --- | ---: | ---: |
| Different scoring rules | +0.6787 | +0.6760 to +0.6813 |
| Same held-out answers | +0.0092 | +0.0045 to +0.0139 |
| Same held-out questions and answers | −0.0064 | −0.0112 to −0.0015 |

The first interval is narrow because I repeated the same mismatch consistently. It says nothing about whether I asked a fair question.

The two corrected intervals fall on opposite sides of zero. The [decision rule](https://github.com/yashb98/BuildFromScratch/blob/fe18745556e4877a0d2e804e15e423999fd40bb2/Qwen3-0.6B/experiments/2026-06-27_qwen3-0.6b_sft-3seed/reasoning_eval.py#L221-L237) required evidence in favour of masking on both checks. The full-sequence result fails that rule because it points towards the control. The [statistics code](https://github.com/yashb98/BuildFromScratch/blob/fe18745556e4877a0d2e804e15e423999fd40bb2/research/eval_stats.py#L90-L140) estimates uncertainty from the run-to-run variation within each recipe. These intervals don't measure uncertainty about which 66 documents I chose.

</details>

<details markdown="1">
<summary>What stayed fixed and what I checked for forgetting</summary>

I started from the same Qwen3-0.6B checkpoint trained on 1.19 billion tokens. The [training log](https://github.com/yashb98/BuildFromScratch/blob/fe18745556e4877a0d2e804e15e423999fd40bb2/Qwen3-0.6B/experiments/2026-06-27_qwen3-0.6b_sft-3seed/results/sft_seed0.log#L1-L8) records 125,000,592 prepared tokens. The loader counted 121,796,969 as response labels, or 97.4%. The [study draft](https://github.com/yashb98/BuildFromScratch/blob/fe18745556e4877a0d2e804e15e423999fd40bb2/research/papers/qwen3-0.6b-study/sections/sft.tex) says 97.6%. I use the loader count here.

Each run used 238 complete updates of 524,288 positions, or 124,780,544 positions in total. The [launch script](https://github.com/yashb98/BuildFromScratch/blob/fe18745556e4877a0d2e804e15e423999fd40bb2/Qwen3-0.6B/experiments/2026-06-27_qwen3-0.6b_sft-3seed/run_arms.sh) kept the order, step budget and optimiser settings matched. AdamW used a batch of 128 sequences, 11 warm-up steps and cosine decay from 0.00005 to 0.00000008.

I also checked whether either version had lost ground on general text. On held-out FineWeb-Edu, perplexity rose from 21.495 to 21.652 with masking and 21.660 without it, roughly 0.7%. In a separate single-seed check, WikiText-2 went from 37.010 to 37.082 and 37.084. Python code went from 438.673 to 425.689 and 425.594. Neither change cleared the evaluation suite's threshold. These [masked](https://github.com/yashb98/BuildFromScratch/blob/fe18745556e4877a0d2e804e15e423999fd40bb2/Qwen3-0.6B/experiments/2026-06-27_qwen3-0.6b_sft-3seed/eval/sft_seed0/suite_results.json) and [control](https://github.com/yashb98/BuildFromScratch/blob/fe18745556e4877a0d2e804e15e423999fd40bb2/Qwen3-0.6B/experiments/2026-06-27_qwen3-0.6b_sft-3seed/eval/ctrl_seed0/suite_results.json) spot checks cover only those datasets.

</details>

## The check I'd run first next time

Before training, I would pass the same checkpoint through both evaluation paths. I would compare the document IDs, the positions being marked and the number of tokens that contributed to each score. Equal counts alone can still hide two different sets of positions.

Here’s a small check for an evaluation script. Give every scored token an address made of the document ID and its position within that document. In this example both lists contain two addresses.

```python
left = [("doc7", 3), ("doc7", 4)]
right = [("doc7", 2), ("doc7", 4)]

print(len(left) == len(right))  # True
print(sorted(left) == sorted(right))  # False
```

Both runs scored position 4. One scored position 3 and the other scored position 2. Sorting puts the addresses in the same order for comparison and keeps any duplicate entries. If those lists differ, I’d stop before comparing the scores.

In my training logs, even the count would have caught it. Both numbers were on line seven.

[Inspect the corrected scores](https://github.com/yashb98/BuildFromScratch/blob/fe18745556e4877a0d2e804e15e423999fd40bb2/Qwen3-0.6B/experiments/2026-06-27_qwen3-0.6b_sft-3seed/reasoning_verdict.json) · [Follow the scoring loop](https://github.com/yashb98/BuildFromScratch/blob/fe18745556e4877a0d2e804e15e423999fd40bb2/Qwen3-0.6B/experiments/2026-06-27_qwen3-0.6b_sft-3seed/reasoning_eval.py#L112-L136) · [See the other checks from this study](what-the-gates-caught.html)
