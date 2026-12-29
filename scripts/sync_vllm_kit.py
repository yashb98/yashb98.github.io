"""Refresh the public offline kit from a local checkout of llm-inference-benchmarks."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

SITE = Path(__file__).resolve().parents[1]
FILES = ("README.md", "benchmark.py", "check.py", "plot.py", "test_benchmark.py",
         "test_results.py", "fixture.json", "vllm-gb10.csv", "vllm-gb10-timings.csv",
         "docs/concurrency.svg", "docs/live-run.md", "docs/results.md")


def sync(source):
    payload = {name: (source / name).read_bytes() for name in FILES}
    if payload["vllm-gb10.csv"] != (SITE / "data" / "vllm-gb10.csv").read_bytes():
        raise ValueError("The site and client must describe the same measurements.")
    kit = SITE / "evidence" / "vllm"
    (kit / "docs").mkdir(parents=True, exist_ok=True)
    with ZipFile(kit / "vllm-gb10-kit.zip", "w") as archive:
        for name, data in payload.items():
            (kit / name).write_bytes(data)
            info = ZipInfo(name)
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data, compress_type=ZIP_DEFLATED)
    print(f"Updated {len(payload)} public files and the verification ZIP.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository", type=Path)
    sync(parser.parse_args().repository)
