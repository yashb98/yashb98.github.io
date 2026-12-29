# Verify a vLLM screenshot benchmark on GB10

How many correct clicks can one GPU return each second? At a maximum input edge of 896 pixels with BF16 weights, four concurrent workers delivered **2.78×** the correct clicks per second of one worker. Each run scored 52 of 64 attempts correctly. The p95 completion time rose by **0.574115 seconds**.

## Check the recorded measurements offline

Unzip the download, open a terminal in the extracted folder and use Python 3.9 or newer. These commands run locally without a GPU, API key, model or network connection.

```sh
python3 check.py
python3 benchmark.py
python3 -m unittest -v test_benchmark.py
```

1. [check.py](check.py) reads [the aggregate table](vllm-gb10.csv) and [the timing pairs](vllm-gb10-timings.csv). The expected result is 11 settings, 636 attempts and 700 reported model calls. All 22 p95 values and 11 throughput calculations should match.
2. [benchmark.py](benchmark.py) feeds six [synthetic examples](fixture.json) through its stream parser and click scorer. This verifies behaviour on split text chunks, boundary clicks, misses and invalid answers. It does not time a model.
3. [The tests](test_benchmark.py) also cover warm-up, pass order, crop geometry, error handling and broken summaries. The optional JPEG test skips if Pillow is absent.

| BF16, 896 px | Correct / attempts | Wall time (s) | Correct / s | p95 first text (s) | p95 completion (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 worker | 52 / 64 | 64.389651 | 0.807583 | 0.295285 | 1.021352 |
| 4 workers | 52 / 64 | 23.120312 | 2.249105 | 0.778023 | 1.595467 |

### What the files establish

Each timing row holds the five settings needed to match the aggregate table, followed by first-content and completion durations in seconds. Values come from the recorded attempts and are rounded to six decimals. Rows are sorted by completion time within each setting. They carry no identifiers, input text, images, predictions, labels, timestamps or execution order.

- **p95** uses nearest rank. Sort each duration column separately within a setting and read rank `ceil(0.95 × n)`, counting from one. This is the 61st of 64 observations or the 29th of 30. The paired first-content and completion percentiles can come from different attempts.
- **Correct clicks per second** divides the reported correct count by the sum of timed pass wall times. Adding individual response times would count overlapping work more than once.
- **Calls** count one model invocation per direct or prefix attempt. Each of the 64 measured crop attempts invoked the model twice. Thus 636 attempts produced 700 calls, excluding warm-up.
- **Scope**. The timing pairs let you recompute the published percentiles. Correctness, wall times, model allocation, server settings and call counts are reported observations. The checker verifies arithmetic and consistency. It cannot independently rescore historical clicks, verify hardware or recover elapsed wall time from overlapping durations.

The direct runs replayed 32 targets twice, so each 64-attempt result covers 32 distinct quality examples. The cache comparison used a different prompt and 30 timed targets. Compare those two rows with each other. These measurements describe one machine and workload.

## Optional experiment with your own images

The included client adapts the original workload for a new local run. It prints summary statistics and omits raw model replies, images, per-request records and server telemetry. It does not recreate the original input sample. For the data source, see [ScreenSpot-v2 at the recorded revision](https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2/tree/5efbb1f1b5463a575f2eb7bc30fe29e49c15f93c). The original web sample took four distinct screenshots per source and target-type combination.

### 1. Prepare a local manifest

Use images you have permission to process. Create `cases.json` next to your images. The following is an illustrative schema. Replace the example with instructions and labels for your own screenshots.

```json
[
  {"image": "example.png", "instruction": "Find the blue button", "bbox": [0.2, 0.3, 0.4, 0.6]}
]
```

Coordinates are `[left, top, right, bottom]` divided by width or height, in the range 0–1. Convert pixel boxes expressed as `[x, y, width, height]` to corners before normalising. Use one row per distinct target. The server receives the image and instruction. Only the client sees the target box. Prefix mode needs at least three rows, including two reserved for priming.

### 2. Start a local server

Only live mode requires Pillow (9.1 or newer) and a compatible vLLM server. For the Linux Docker example, use a host with NVIDIA container support and sufficient GPU memory. The image and weights are large downloads. Run this only if you intend to provision a model server.

```sh
model=Qwen/Qwen3-VL-8B-Instruct
revision=0c351dd01ed87e9c1b53cbc748cba10e6187ff3b
docker run --rm --gpus all --ipc=host -p 127.0.0.1:8000:8000 \
  vllm/vllm-openai:v0.25.1 "$model" --served-model-name "$model" --revision "$revision" \
  --dtype bfloat16 --max-model-len 4096 --max-num-seqs 8 \
  --max-num-batched-tokens 4096 --gpu-memory-utilization 0.5 \
  --mm-processor-cache-gb 0 --limit-mm-per-prompt '{"image":1,"video":0}' \
  --no-enable-prefix-caching
```

For the [FP8 checkpoint](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-FP8/tree/9cdc6310a8cb770ce18efaf4e9935334512aee45), restart the server with `model=Qwen/Qwen3-VL-8B-Instruct-FP8` and `revision=9cdc6310a8cb770ce18efaf4e9935334512aee45`. Both checkpoints use the same bfloat16 runtime setting.

### 3. Compare configurations

In a separate terminal with an isolated Python environment, install Pillow. Only `--live` sends requests. The client connects to the local IPv4 loopback address on port 8000 by default. The server may log prompts or requests.

```sh
python3 -m pip install "Pillow>=9.1"
python3 benchmark.py --live cases.json --checkpoint BF16 --cap 896 --workers 1
python3 benchmark.py --live cases.json --checkpoint BF16 --cap 896 --workers 4
```

- **Direct.** Repeat with `--cap 448`, and with `--checkpoint FP8` on the matching server, to cover the eight direct settings.
- **Crop.** Run `python3 benchmark.py --live cases.json --mode predicted_crop --cap 448 --workers 1` on BF16. The first point selects a square with side length 45% of the shorter image dimension, clipped to fit. The client remaps the refined click into the original frame. The timing includes both calls and crop preparation. First text comes from the first call.
- **Shared prefix.** Run `python3 benchmark.py --live cases.json --mode shared_prefix --cap 896 --workers 4 --passes 1` on BF16 twice. Start each comparison with a fresh server. Switch from `--no-enable-prefix-caching` to `--enable-prefix-caching` for the second run. The server controls caching. Record that setting separately.

The client prepares RGB JPEGs with Lanczos resizing, quality 95 and no chroma subsampling. It requests streaming completions with temperature 0, seed 43 and up to 32 generated tokens. A worker takes another case as soon as its previous attempt finishes. The second pass rotates the input order by half the list. Ordinary warm-up reuses up to one example per worker. Prefix priming uses the first two examples and excludes both from timing.

A single parsed integer coordinate pair between 0 and 1000 is mapped to the unit square. A hit includes the rectangle's boundary. In crop mode, no initial point means no second call. An invalid refinement retains the coarse point. Neither condition occurred in the recorded crop run. Serving errors count as misses and are excluded from latency percentiles. A failed warm-up stops the experiment. Compare fresh results only after checking serving errors, the checkpoint and the server configuration.
