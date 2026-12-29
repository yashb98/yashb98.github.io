"""The public CSVs should fail loudly if a column, run or measurement changes."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import check


class EvidenceTests(unittest.TestCase):
    def verify_edit(self, field, value, error, timings=False):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for timing, file in [(False, "vllm-gb10.csv"), (True, "vllm-gb10-timings.csv")]:
                source = (check.HERE / file).read_bytes()
                if timing != timings:
                    (root / file).write_bytes(source)
                    continue
                rows = list(csv.reader(source.decode().splitlines()))
                if field == "header":
                    rows[0][-1] = value
                elif field == "duplicate":
                    rows.append(rows[1])
                elif field == "remove":
                    rows.pop()
                else:
                    rows[1][rows[0].index(field)] = value
                with (root / file).open("w", newline="") as stream:
                    csv.writer(stream).writerows(rows)
            with self.assertRaisesRegex(ValueError, error):
                check.check(root)

    def test_aggregate_columns(self):
        self.verify_edit("header", "peak_memory", "columns")

    def test_timing_columns(self):
        self.verify_edit("header", "first_content_s", "columns", timings=True)

    def test_duplicate_summary(self):
        self.verify_edit("duplicate", None, "Duplicate summary")

    def test_missing_timing(self):
        self.verify_edit("remove", None, "timing count", timings=True)

    def test_impossible_duration(self):
        self.verify_edit("completion_s", "0", "Impossible duration", timings=True)

    def test_worker_capacity(self):
        self.verify_edit("wall_s", "2", "capacity")

    def test_model_load(self):
        for value in ("NaN", "-3", "30"):
            with self.subTest(value=value):
                self.verify_edit("model_load_gib", value, "model load")

    def test_incorrect_rate(self):
        self.verify_edit("correct_per_s", "1.234567", "Throughput mismatch")

    def test_nonfinite_latency(self):
        self.verify_edit("first_content_s", "NaN", "Impossible duration", timings=True)


if __name__ == "__main__":
    unittest.main()
