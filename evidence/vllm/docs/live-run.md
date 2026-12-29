# Measure a new screenshot workload

[Overview](../README.md) · [Recorded conditions](results.md) · [Client](../benchmark.py)

Use this guide for a new experiment with your own labelled images. The client adapts the GB10 setup. The original inputs and per-example labels are unavailable here. To verify the published table offline, run `python3 check.py` instead.

## 1. Prepare a local manifest

From the repository root, create a `workload/` directory with your images and `cases.json`. Replace the illustrative rows below with real cases. Use images and instructions you have permission to process. A compatible local server may log its requests.

```json
[
  {"image":"01.png","instruction":"Open the blue folder","bbox":[0.2,0.3,0.4,0.6]},
  {"image":"02.png","instruction":"Show the basket","bbox":[0.8,0.1,0.9,0.2]},
  {"image":"03.png","instruction":"Open the font menu","bbox":[0.1,0.2,0.2,0.3]},
  {"image":"04.png","instruction":"Find the map","bbox":[0.5,0.4,0.6,0.5]},
  {"image":"05.png","instruction":"Go back","bbox":[0.1,0.1,0.2,0.2]},
  {"image":"06.png","instruction":"Save this note","bbox":[0.6,0.8,0.7,0.9]}
]
```

Use one row per target. Image paths resolve relative to the manifest folder and must stay inside it. Boxes are `[left, top, right, bottom]` in the unit square. For a pixel rectangle, divide x coordinates by the original width and y coordinates by the original height. The client scores the box locally.

Four workers need at least four timed cases. Shared-prefix runs reserve the first two for priming, so use at least six for four workers. Six cases are a smoke test. For the same counts as the study, supply 32 distinct targets.

## 2. Start the model server

The example below targets a compatible Linux GPU host with Docker, NVIDIA container support and sufficient memory. Container and model downloads can be large. Bind the port to loopback. Run the client on the same host.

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

For [FP8](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-FP8/tree/9cdc6310a8cb770ce18efaf4e9935334512aee45), restart with `model=Qwen/Qwen3-VL-8B-Instruct-FP8` and `revision=9cdc6310a8cb770ce18efaf4e9935334512aee45`. Keep the server dtype at bfloat16 and pass `--checkpoint FP8` to the client. Confirm the selected checkpoint and cache settings in the server logs.

## 3. Run the client

In a second terminal at the repository root, install Pillow in a local Python environment. Save each run in a separate file. Only `--live` makes HTTP requests and the destination is always 127.0.0.1. The default port is 8000.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install "Pillow>=9.1"
mkdir -p runs
python3 benchmark.py --live workload/cases.json --checkpoint BF16 --cap 896 --workers 1 --prefix-cache off > runs/bf16-896-w1.json
python3 benchmark.py --live workload/cases.json --checkpoint BF16 --cap 896 --workers 4 --prefix-cache off > runs/bf16-896-w4.json
```

**Direct prediction.** Compare one and four workers at each image cap, 896 and 448 px, under each matching checkpoint. Keep the same cases and order. The client prepares JPEGs with Lanczos resizing, quality 95 and no chroma subsampling. Requests stream up to 32 tokens with temperature 0 and seed 43. An untimed warm-up uses one example per worker. In the default two-pass run the second pass starts halfway down the list.

**Crop refinement.** Use the BF16 server with prefix caching disabled.

```sh
python3 benchmark.py --live workload/cases.json --mode predicted_crop --cap 448 --workers 1 --prefix-cache off
```

An invalid first point skips the second call. A completed refinement whose text has no valid point retains the coarse point. If a request fails, the attempt counts as an error. First-content latency refers to the first request. End-to-end latency includes crop preparation when a second call is made.

**Shared prefix.** Use a fresh BF16 server for each run. Start with caching disabled. Stop the server after the first command and restart with `--enable-prefix-caching` in place of `--no-enable-prefix-caching` before running the second.

```sh
python3 benchmark.py --live workload/cases.json --mode shared_prefix --cap 896 --workers 4 --passes 1 --prefix-cache off
```

```sh
python3 benchmark.py --live workload/cases.json --mode shared_prefix --cap 896 --workers 4 --passes 1 --prefix-cache on
```

The `--prefix-cache` argument records your declaration in `declared_prefix_cache`. It does not query or configure vLLM. It is required in shared-prefix mode and optional otherwise.

## 4. Read the JSON

Start with `attempts`, `model_calls`, `serving_errors` and `latency_samples`. A valid response that misses the target contributes to latency. Timed request failures count as misses and consume wall time, but contribute no latency sample. Empty or incomplete streams are errors. With zero valid responses both percentiles are null. Failed warm-up stops the experiment. Any measured serving errors make the client exit with status 1 after writing its summary.

For each comparison, record the hardware, engine version, server flags, model revision and manifest version separately. The client returns aggregate statistics. It does not export raw prompts, images or model outputs. Keep a new experiment separate from the two recorded CSVs.
