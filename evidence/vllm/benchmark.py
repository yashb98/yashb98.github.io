#!/usr/bin/env python3
"""Screen grounding benchmark. Defaults to a synthetic, offline scoring check."""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from http.client import HTTPConnection, HTTPException
from io import BytesIO
import json
from math import ceil
from pathlib import Path
import re
from time import perf_counter

POINT = re.compile(r"(\[|\()\s*([0-9]{1,4})\s*,\s*([0-9]{1,4})\s*(\]|\))")
MODEL = "Qwen/Qwen3-VL-8B-Instruct"


def point(text):
    matches = POINT.findall(text)
    if len(matches) != 1:
        return None
    left, raw_x, raw_y, right = matches[0]
    x, y = int(raw_x), int(raw_y)
    if left + right not in ("[]", "()") or x > 1000 or y > 1000:
        return None
    return x / 1000, y / 1000


def hit(prediction, box):
    if prediction is None:
        return False
    x, y = prediction
    left, top, right, bottom = box
    return left <= x <= right and top <= y <= bottom


def read_stream(lines, start):
    """Parse vLLM chat completion events. Ignore role and usage-only chunks."""
    parts, first, finished = [], None, False
    for line in lines:
        if not line.startswith(b"data:"):
            continue
        event = line[5:].strip()
        if event == b"[DONE]":
            break
        payload = json.loads(event)
        if "error" in payload:
            raise ValueError("Server returned a stream error")
        for choice in payload.get("choices", []):
            part = choice.get("delta", {}).get("content")
            if part:
                if not isinstance(part, str):
                    raise ValueError("Expected text in streamed content")
                if first is None:
                    first = perf_counter() - start
                parts.append(part)
            reason = choice.get("finish_reason")
            if reason == "error":
                raise ValueError("Server reported a failed completion")
            if reason:
                finished = True
    else:
        raise ValueError("Stream ended before [DONE]")
    if not finished:
        raise ValueError("Missing final choice")
    text = "".join(parts)
    if not text.strip():
        raise ValueError("Empty completion")
    return point(text), first


def offline(path):
    """Feed synthetic text chunks through the same decoder without HTTP or images."""
    tests = json.loads(path.read_text(encoding="utf-8"))
    if not tests:
        raise ValueError("Empty fixture")
    for i, case in enumerate(tests, 1):
        events = []
        for text in case["chunks"]:
            msg = {"choices": [{"delta": {"content": text}}]}
            events.append(b"data: " + json.dumps(msg).encode())
        events += [b'data: {"choices":[{"finish_reason":"stop"}]}', b"data: [DONE]"]
        prediction, _ = read_stream(events, perf_counter())
        if hit(prediction, case["bbox"]) != case["expected"]:
            raise ValueError(f"Scoring disagreement on synthetic case {i}")
    print(f"OK  {len(tests)} synthetic scoring checks. No network or performance measurements.")


def common_prefix():
    sections = ("menus", "search", "product links", "filters", "tabs", "buttons", "forms", "navigation")
    return "Screenshot grounding guide\n" + "\n".join(
        f"For {section}, read the text and identify the element the user named. "
        "Use the visual evidence in this screenshot. Choose the centre of the actionable element. "
        "Ignore browser chrome and unrelated decoration unless the request explicitly refers to them. "
        "Positions are relative to the full image. Use integers from zero to one thousand for both axes."
        for section in sections
    )


def prepare(case, options, crop=None):
    from PIL import Image

    with Image.open(case["image"]) as original:
        size = original.size
        image = (original.crop(crop) if crop else original).convert("RGB")
    image.thumbnail((options.cap, options.cap), Image.Resampling.LANCZOS)
    data = BytesIO()
    image.save(data, "JPEG", quality=95, subsampling=0)
    url = "data:image/jpeg;base64," + base64.b64encode(data.getvalue()).decode("ascii")
    content = [{"type": "text", "text": common_prefix()}] if options.mode == "shared_prefix" else []
    content += [
        {"type": "image_url", "image_url": {"url": url}},
        {"type": "text", "text": f"What is the click point for this instruction: {case['instruction']}? "
         "Return only [x,y] as integer coordinates normalised to 0–1000 in the full image."},
    ]
    body = {"model": MODEL + ("-FP8" if options.checkpoint == "FP8" else ""),
            "messages": [{"role": "user", "content": content}],
            "temperature": 0, "seed": 43, "max_tokens": 32, "stream": True,
            "stream_options": {"include_usage": True}}
    return case, size, json.dumps(body).encode()


def request(body, port):
    # Only an explicit live run connects, and only to the loopback address.
    connection = HTTPConnection("127.0.0.1", port, timeout=180)
    start = perf_counter()
    try:
        connection.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
        with connection.getresponse() as response:
            if response.status != 200:
                raise ValueError(f"HTTP {response.status}")
            prediction, first = read_stream(response, start)
    finally:
        connection.close()
    return prediction, first, perf_counter() - start


def crop_box(prediction, size):
    width, height = size
    side = max(1, round(min(size) * 0.45))
    x, y = prediction
    left = min(max(0, round(x * width - side / 2)), width - side)
    top = min(max(0, round(y * height - side / 2)), height - side)
    return left, top, left + side, top + side


@dataclass
class Result:
    correct: bool
    calls: int
    first: float = None
    elapsed: float = None
    error: bool = False


def attempt(entry, options):
    case, size, body = entry
    start, calls = perf_counter(), 1
    try:
        prediction, first, elapsed = request(body, options.port)
        if options.mode == "predicted_crop" and prediction is not None:
            box = crop_box(prediction, size)
            refined_body = prepare(case, options, box)[2]
            calls += 1
            local, _, _ = request(refined_body, options.port)
            if local is not None:
                x, y, right, bottom = box
                prediction = ((x + local[0] * (right - x)) / size[0],
                              (y + local[1] * (bottom - y)) / size[1])
            elapsed = perf_counter() - start
        return Result(hit(prediction, case["bbox"]), calls, first, elapsed)
    except (OSError, ValueError, HTTPException, AttributeError, TypeError):
        return Result(False, calls, error=True)


def p95(values):
    ordered = sorted(v for v in values if v is not None)
    return ordered[ceil(len(ordered) * 0.95) - 1] if ordered else None


def validate_workload(count, options):
    priming = 2 if options.mode == "shared_prefix" else 0
    if priming and options.prefix_cache not in ("on", "off"):
        raise ValueError("Shared prefix runs require --prefix-cache on or --prefix-cache off")
    if count < options.workers + priming:
        raise ValueError(
            f"Provide at least {options.workers + priming} examples for {options.mode} "
            f"({options.workers} workers and {priming} reserved for priming)"
        )


def run(entries, options):
    """Warm up, then time each closed-loop pass as a whole."""
    validate_workload(len(entries), options)
    work = entries
    results, wall = [], 0.0
    with ThreadPoolExecutor(max_workers=options.workers) as pool:
        def send(entry):
            return attempt(entry, options)

        if options.mode == "shared_prefix":
            warm = [send(entry) for entry in entries[:2]]
            work = entries[2:]
        else:
            warm = list(pool.map(send, entries[:min(options.workers, 4)]))
        if any(r.error for r in warm):
            raise ValueError("Warm-up failed. Check the loopback server, model and input settings.")
        for repeat in range(options.passes):
            offset = len(work) // 2 if repeat % 2 else 0
            window = work[offset:] + work[:offset]
            start = perf_counter()
            results.extend(pool.map(send, window))
            wall += perf_counter() - start
    correct = sum(r.correct for r in results)
    errors = sum(r.error for r in results)
    return dict(checkpoint=options.checkpoint, mode=options.mode, long_edge_cap_px=options.cap,
                declared_prefix_cache=options.prefix_cache,
                concurrency=options.workers, passes=options.passes, targets=len(work),
                attempts=len(results), model_calls=sum(r.calls for r in results),
                correct=correct, serving_errors=errors, latency_samples=len(results) - errors,
                wall_s=wall, correct_per_s=correct / wall,
                p95_first_content_s=p95(r.first for r in results),
                p95_completion_s=p95(r.elapsed for r in results))


def live(options):
    root = options.live.resolve().parent
    cases = json.loads(options.live.read_text(encoding="utf-8"))
    if not isinstance(cases, list):
        raise ValueError("Expected a JSON list of examples")
    # Reject impossible configurations before loading or encoding any images.
    validate_workload(len(cases), options)
    entries = []
    for case in cases:
        path = (root / case["image"]).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError("Images must be files in the manifest directory or below it")
        x, y, right, bottom = case["bbox"]
        if not (0 <= x < right <= 1 and 0 <= y < bottom <= 1 and case["instruction"].strip()):
            raise ValueError("Expected a normalised rectangle and a nonempty instruction")
        entries.append(prepare(dict(case, image=path), options))
    summary = run(entries, options)
    print(json.dumps(summary, indent=2))
    return int(summary["serving_errors"] > 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fixture", type=Path, help="Synthetic scoring examples")
    mode.add_argument("--live", type=Path, help="Send examples from a local manifest to a local vLLM server")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--checkpoint", choices=("BF16", "FP8"), default="BF16")
    parser.add_argument("--mode", choices=("direct", "predicted_crop", "shared_prefix"), default="direct")
    parser.add_argument("--prefix-cache", choices=("on", "off"),
                        help="Record the server setting you selected. Required for live shared_prefix runs. "
                             "Does not configure or query the server.")
    parser.add_argument("--cap", type=int, default=896, choices=(448, 896))
    parser.add_argument("--workers", type=int, default=1, choices=(1, 4))
    parser.add_argument("--passes", type=int, default=2, choices=(1, 2))
    args = parser.parse_args()
    try:
        if not args.live:
            offline(args.fixture or Path(__file__).with_name("fixture.json"))
            return 0
        if not 1 <= args.port <= 65535:
            parser.error("Invalid local port")
        return live(args)
    except ImportError:
        parser.exit(1, "Live image preparation requires Pillow 9.1 or newer.\n")
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
        parser.exit(1, f"Could not run benchmark: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
