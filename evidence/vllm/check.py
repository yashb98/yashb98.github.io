#!/usr/bin/env python3
"""Verify the published GB10 timing table offline. Python 3.9+, standard library."""

import argparse
import csv
import math
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
KEY = ("checkpoint", "mode", "long_edge_cap_px", "concurrency", "prefix_cache")
TIMES = ("first_content_s", "completion_s")
SUMMARY = KEY + ("distinct_targets", "passes", "attempts", "model_calls", "correct",
                 "serving_errors", "wall_s", "p95_first_content_s", "p95_completion_s",
                 "correct_per_s", "model_load_gib")
EXPECTED = set(product(("BF16", "FP8"), ("direct",), ("448", "896"), ("1", "4"), ("off",)))
EXPECTED.add(("BF16", "predicted_crop", "448", "1", "off"))
EXPECTED.update(("BF16", "shared_prefix", "896", "4", cache) for cache in ("on", "off"))


def p95(values):
    """Nearest rank, including the smallest value at rank one."""
    return sorted(values)[math.ceil(0.95 * len(values)) - 1]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = KEY + TIMES if path.name == "vllm-gb10-timings.csv" else SUMMARY
        require(tuple(reader.fieldnames or ()) == columns, f"Unexpected columns in {path.name}")
        for line, row in enumerate(reader, start=2):
            require(None not in row and None not in row.values(), f"Bad row at {path.name}:{line}")
            key = tuple(row[k] for k in KEY)
            require(key in EXPECTED, f"Unknown condition at {path.name}:{line}")
            yield key, row


def check(directory=HERE):
    groups = defaultdict(list)
    for key, row in load_rows(directory / "vllm-gb10-timings.csv"):
        first, end = (Decimal(row[name]) for name in TIMES)
        require(first.is_finite() and end.is_finite() and 0 < first <= end,
                "Impossible duration pair")
        groups[key].append((first, end))

    results = {}
    loads = {}
    attempts = calls = 0
    for key, row in load_rows(directory / "vllm-gb10.csv"):
        label = " ".join(key)
        require(key not in results, f"Duplicate summary for {label}")
        targets, passes = (30, 1) if key[1] == "shared_prefix" else (32, 2)
        n = targets * passes
        count = n * (2 if key[1] == "predicted_crop" else 1)
        for col, expected in (("distinct_targets", targets), ("passes", passes),
                              ("attempts", n), ("model_calls", count), ("serving_errors", 0)):
            require(int(row[col]) == expected, f"Unexpected {col} for {label}")
        require(len(groups[key]) == n, f"Wrong timing count for {label}")
        correct, wall = int(row["correct"]), Decimal(row["wall_s"])
        require(0 <= correct <= n and wall.is_finite() and wall > 0, f"Invalid totals for {label}")
        load = Decimal(row["model_load_gib"])
        require(load.is_finite() and load > 0 and loads.get(key[0], load) == load,
                f"Invalid or inconsistent model load for {label}")
        loads[key[0]] = load
        # Workers overlap, but total request time cannot exceed worker capacity.
        # Each duration in the public file is rounded to the nearest microsecond.
        completed = [pair[1] for pair in groups[key]]
        epsilon = Decimal("0.0000005")
        require(max(completed) <= wall + epsilon and
                sum(completed) <= int(key[3]) * wall + n * epsilon,
                f"Durations exceed worker capacity for {label}")
        rate = Decimal(correct) / wall
        require(f"{rate:.6f}" == row["correct_per_s"], f"Throughput mismatch for {label}")
        first, end = (p95(series) for series in zip(*groups[key]))
        for name, value in zip(TIMES, (first, end)):
            require(value == Decimal(row["p95_" + name]), f"p95 mismatch for {label} {name}")
        results[key] = (first, end, rate)
        attempts += n
        calls += count
    require(set(results) == EXPECTED, "Incomplete set of conditions")
    require((attempts, calls) == (636, 700), "Unexpected attempt or call totals")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=HERE, help="Directory holding both CSVs")
    try:
        results = check(parser.parse_args().directory)
    except (OSError, ValueError, KeyError, InvalidOperation, csv.Error) as exc:
        parser.exit(1, f"Check failed: {exc}\n")
    print("Weights / mode / cap / workers / cache       p95 first (s)   p95 end (s)  correct/s")
    for key, (first, end, rate) in results.items():
        print(f"{' '.join(key):44} {first:13.6f} {end:13.6f} {rate:10.6f}")
    print("OK  11 settings, 636 timing pairs, 700 reported model calls.")
    print("All 22 p95s and 11 throughput calculations match the published precision.")
