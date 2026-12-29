# vLLM serving benchmarks on NVIDIA GB10

I served Qwen3-VL-8B on one GB10 and asked it to locate buttons, links and icons in screenshots. How many correct clicks can the server deliver per second, and how long does a user wait?

**Four workers delivered 2.78× as many correct clicks per second as one.** Both scored 52/64. The cost was 574 ms more at the 95th percentile of completion time. This comparison used BF16 weights and an 896 px image cap.

[Explore the results](https://yashb98.github.io/vllm-gb10.html#results) · [Read the client](benchmark.py) · [Run your own workload](docs/live-run.md)

![One versus four workers. Correct clicks per second increased from 0.808 to 2.249. P95 completion rose from 1.021 to 1.595 seconds.](docs/concurrency.svg)

## Verify the measurements on a laptop

From the repository root, use Python 3.9 or newer. The offline checks need only the standard library. They never contact a model or download weights.

```sh
python3 check.py
python3 benchmark.py
python3 -m unittest -v
```

- [check.py](check.py) recomputes 22 latency percentiles from [636 timing pairs](vllm-gb10-timings.csv) and checks 11 throughput calculations against the [run summaries](vllm-gb10.csv).
- [benchmark.py](benchmark.py) defaults to six synthetic examples. They exercise streaming and click scoring without measuring a GPU.
- The [client tests](test_benchmark.py) cover request timing, errors, crop coordinates and cache priming. The [data tests](test_results.py) check that corrupted results fail validation. The JPEG test skips if Pillow is absent.

## What changed the result?

| Change | Observed effect |
| --- | --- |
| Reduce the image cap | With four BF16 workers, 448 px cut p95 from 1.595 to 1.061 s. Hits fell from 52 to 13 out of 64, so correct clicks per second also fell. |
| Use FP8 weights | At 896 px with four workers, FP8 delivered the highest measured rate, **3.246 correct clicks/s**, with 51/64 hits. BF16 scored 52/64. |
| Refine the initial click | With one BF16 worker at 448 px, a second call on a crop raised hits from 14 to 50 out of 64. P95 rose from 0.944 to 1.899 s. |
| Cache a shared prefix | On a separate pair of 30 attempts, caching lowered p95 from 2.115 to 1.579 s with 19/30 hits in both runs. The prompt differed from the direct runs. |

For a queue of independent tasks, I would start with the four-worker 896 px runs. For an interactive tool, I would first set a latency budget and check the hit rate at that budget. For example, at four BF16 workers the smaller images finished sooner but delivered only 0.790 correct clicks/s, down from 2.249.

## Scope and data

I used 32 distinct web targets from ScreenSpot-v2. The 636 attempts include repeats and comparisons across settings. This is one machine and a fixed sample. A one-click difference is weak evidence for a quality ranking.

The two CSVs contain aggregate counts and anonymised timings. They omit screenshots, instructions, predictions, labels and execution order. You can verify the recorded percentiles and throughput arithmetic. Rescoring historical clicks or independently recovering wall time would require additional data.

[All 11 settings and methodology](docs/results.md) · [New measurements with vLLM](docs/live-run.md) · [Chart source](plot.py) · [Portfolio](https://yashb98.github.io/)
