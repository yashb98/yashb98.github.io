# What the GB10 runs measured

[Benchmark overview](../README.md) · [Download the table](../vllm-gb10.csv) · [Inspect the durations](../vllm-gb10-timings.csv)

**Workload.** I sampled the [ScreenSpot-v2 web split](https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2/tree/5efbb1f1b5463a575f2eb7bc30fe29e49c15f93c) using four distinct screenshots for each source and target-type combination. A model response counted as a hit when a single integer point on a 0–1000 scale fell inside or on the boundary of the target rectangle after normalisation.

**Runtime.** One NVIDIA GB10 served [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/tree/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b) and the [FP8 checkpoint](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-FP8/tree/9cdc6310a8cb770ce18efaf4e9935334512aee45) with vLLM v0.25.1. The runtime dtype was bfloat16 in both cases. Startup weight allocations were 16.69 and 10.31 GiB respectively. These figures exclude subsequent memory use such as the KV cache.

## Direct prediction

Each worker took the next target as soon as its previous request finished. After warm-up, each setting replayed 32 targets twice, rotating the second pass by half the list. The client capped the long edge, preserved the aspect ratio and sent RGB JPEGs. The processor could resize them again.

| Weights | Cap (px) | Workers | Hits | Correct/s | First text p95 (s) | End p95 (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 896 | 1 | 52/64 | 0.808 | 0.295 | 1.021 |
| BF16 | 896 | 4 | 52/64 | 2.249 | 0.778 | 1.595 |
| BF16 | 448 | 1 | 14/64 | 0.239 | 0.206 | 0.944 |
| BF16 | 448 | 4 | 13/64 | 0.790 | 0.347 | 1.061 |
| FP8 | 896 | 1 | 50/64 | 1.219 | 0.213 | 0.661 |
| FP8 | 896 | 4 | 51/64 | 3.246 | 0.589 | 1.076 |
| FP8 | 448 | 1 | 14/64 | 0.397 | 0.124 | 0.581 |
| FP8 | 448 | 4 | 16/64 | 1.546 | 0.215 | 0.662 |

## Crop refinement and shared prefix

| BF16 condition | Workers | Hits | Correct/s | First text p95 (s) | End p95 (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Crop · 448 px | 1 | 50/64 | 0.424 | 0.205 | 1.899 |
| Prefix cache off · 896 px | 4 | 19/30 | 1.308 | 1.232 | 2.115 |
| Prefix cache on · 896 px | 4 | 19/30 | 1.666 | 0.800 | 1.579 |

**Crop.** The first prediction selected a square measuring 45% of the shorter original dimension. I ran the model again on that crop and mapped its prediction back to the full screenshot. Every recorded attempt used two calls. The completion timer includes crop preparation and the second call.

**Shared prefix.** Two requests primed the server. The remaining 30 targets ran once per condition, with the same guide placed before each image. Compare caching on with caching off within this pair. Comparing either with the direct runs would also change the prompt, sample and pass count.

## Reconstructing the numbers

- **Attempts.** Eight direct rows × 64, one crop row × 64 and two prefix rows × 30 give 636 attempts. The extra 64 crop calls bring the total to 700 timed model calls. Warm-up and priming are excluded. The runs reported zero serving errors.
- **Throughput.** Divide successful clicks by the sum of timed pass wall times. The four-worker BF16 run at 896 px produced 52 hits in 23.120312 seconds, or 2.249 correct clicks/s. Summing overlapping request durations would count the same server time multiple times.
- **First text.** Measure from request start until the first nonempty streamed content. A role-only event does not count. This client measurement includes transport and decoding on the client.
- **P95.** Sort durations and select the observation at rank `ceil(0.95 × n)`, counting from one. That is rank 61 for 64 attempts or rank 29 for 30. First-content and completion durations are ranked separately.
- **Rounding.** The recorded values for the headline completion times are 1.021352 and 1.595467 s. Their difference is 0.574115 s. The CSV stores seconds. The README rounds the difference to milliseconds.

The [checker](../check.py) verifies condition coverage, counts, timing bounds, worker capacity, consistent allocations per checkpoint and arithmetic. Durations are rounded to microseconds and sorted by condition and completion time. The checker cannot infer hit counts, wall times or hardware from the timing file alone. Use `python3 plot.py --check` to verify the chart or `python3 plot.py` to regenerate it.

[Start a new run](live-run.md) · [Compare the pairs interactively](https://yashb98.github.io/vllm-gb10.html#results)
