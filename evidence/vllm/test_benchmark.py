"""Offline tests. No request reaches a socket, including the transport test."""

from argparse import Namespace
from contextlib import redirect_stderr, redirect_stdout
from io import BytesIO, StringIO
import json
from pathlib import Path
import unittest
from unittest.mock import MagicMock, patch

import benchmark as client
import check

HERE = Path(__file__).resolve().parent


def options(mode="direct", workers=1, passes=2, prefix_cache=None):
    return Namespace(checkpoint="BF16", mode=mode, workers=workers, passes=passes, cap=896,
                     port=8000, prefix_cache=prefix_cache)


class ScoringTests(unittest.TestCase):
    def test_fixture_never_connects(self):
        with patch.object(client, "HTTPConnection", side_effect=AssertionError), redirect_stdout(StringIO()):
            client.offline(HERE / "fixture.json")

    def test_one_point_and_inclusive_edges(self):
        box = [0, 0.2, 0.8, 1]
        self.assertTrue(client.hit(client.point("click [800, 1000]"), box))
        self.assertFalse(client.hit(client.point("(0, 199)"), box))
        for invalid in ("[1, 0.5]", "[5,-3]", "[5,6] [5,6]", "(1001,0)", "[5,6)", "(5,6]", ""):
            self.assertIsNone(client.point(invalid))

    def test_transport_and_first_nonempty_content(self):
        wire = [
            b'data: {"choices":[{"delta":{"role":"assistant"}}]}',
            b'data: {"choices":[{"delta":{"content":"["}}]}',
            b'data: {"choices":[{"delta":{"content":"10,20]"},"finish_reason":"stop"}]}',
            b'data: {"choices":[],"usage":{}}', b'data: [DONE]',
        ]
        response = MagicMock(status=200)
        response.__iter__.return_value = iter(wire)
        with patch.object(client, "HTTPConnection") as http, \
                patch.object(client, "perf_counter", side_effect=[10, 10.25, 11]):
            http.return_value.getresponse.return_value.__enter__.return_value = response
            self.assertEqual(client.request(b"{}", 8000), ((0.01, 0.02), 0.25, 1))
            http.assert_called_once_with("127.0.0.1", 8000, timeout=180)
            self.assertEqual(http.return_value.request.call_args.args[:2], ("POST", "/v1/chat/completions"))
            http.return_value.close.assert_called_once()

    def test_bad_stream(self):
        for wire in ([b'data: {"error":{}}'], [b"data: [DONE]"]):
            with self.assertRaises(ValueError):
                client.read_stream(wire, 0)

    def test_stream_requires_both_finish_and_done(self):
        answer = b'data: {"choices":[{"delta":{"content":"[12,34]"}}]}'
        finish = b'data: {"choices":[{"finish_reason":"stop"}]}'
        done = b"data: [DONE]"
        for wire in ([answer, finish], [answer, done], [answer], []):
            with self.subTest(wire=wire), self.assertRaises(ValueError):
                client.read_stream(wire, 0)

    def test_empty_or_failed_completion_is_a_serving_error(self):
        for delta in ({}, {"role": "assistant"}, {"content": ""}, {"content": "   "}):
            choice = {"delta": delta, "finish_reason": "stop"}
            wire = [b"data: " + json.dumps({"choices": [choice]}).encode(), b"data: [DONE]"]
            with self.subTest(delta=delta), self.assertRaisesRegex(ValueError, "Empty completion"):
                client.read_stream(wire, 0)
        error = b'data: {"choices":[{"delta":{"content":"[1,2]"},"finish_reason":"error"}]}'
        with self.assertRaisesRegex(ValueError, "failed completion"):
            client.read_stream([error, b"data: [DONE]"], 0)

    def test_nonempty_invalid_prediction_is_a_timed_miss(self):
        wire = [b'data: {"choices":[{"delta":{"content":"[5,6)"},"finish_reason":"stop"}]}',
                b"data: [DONE]"]
        with patch.object(client, "perf_counter", return_value=10.25):
            self.assertEqual(client.read_stream(wire, 10), (None, 0.25))

    def test_crop_edges(self):
        self.assertEqual(client.crop_box((1, 1), (200, 100)), (155, 55, 200, 100))
        self.assertEqual(client.crop_box((0, 0), (200, 100)), (0, 0, 45, 45))

    def test_crop_remap_and_first_content(self):
        entry = ({"bbox": [0.77, 0.55, 0.79, 0.56]}, (200, 100), b"")
        with patch.object(client, "prepare", return_value=entry), \
                patch.object(client, "request", side_effect=[((1, 1), 0.2, 1), ((0, 0), 0.1, 0.5)]), \
                patch.object(client, "perf_counter", side_effect=[2, 3.75]):
            result = client.attempt(entry, options("predicted_crop"))
        self.assertEqual(result, client.Result(True, 2, 0.2, 1.75))

    def test_invalid_first_prediction_skips_crop(self):
        with patch.object(client, "request", return_value=(None, 0.2, 1)):
            outcome = client.attempt(({"bbox": [0, 0, 1, 1]}, (100, 100), b""), options("predicted_crop"))
        self.assertEqual(outcome, client.Result(False, 1, 0.2, 1))

    def test_invalid_refinement_retains_the_coarse_prediction(self):
        entry = ({"bbox": [0.1, 0.1, 0.3, 0.3]}, (200, 100), b"")
        with patch.object(client, "prepare", return_value=entry), \
                patch.object(client, "request", side_effect=[((0.2, 0.2), 0.2, 1), (None, 0.1, 0.5)]), \
                patch.object(client, "perf_counter", side_effect=[2, 3.75]):
            result = client.attempt(entry, options("predicted_crop"))
        self.assertEqual(result, client.Result(True, 2, 0.2, 1.75))

    def test_failed_refinement_counts_both_calls_and_fails_the_attempt(self):
        entry = ({"bbox": [0, 0, 1, 1]}, (200, 100), b"")
        with patch.object(client, "prepare", return_value=entry), \
                patch.object(client, "request", side_effect=[((0.2, 0.2), 0.2, 1), TimeoutError()]):
            result = client.attempt(entry, options("predicted_crop"))
        self.assertEqual(result, client.Result(False, 2, error=True))

    def test_failed_call_is_a_miss(self):
        with patch.object(client, "request", side_effect=TimeoutError):
            outcome = client.attempt(({}, (100, 100), b""), options())
        self.assertEqual(outcome, client.Result(False, 1, error=True))

    def test_jpeg_payload_if_pillow_available(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow is optional for offline use")
        example = BytesIO()
        Image.new("RGB", (1000, 500)).save(example, "PNG")
        case = {"image": example, "instruction": "Find a square", "bbox": [0, 0, 1, 1]}
        _, size, body = client.prepare(case, options("shared_prefix"))
        payload = json.loads(body)
        self.assertEqual(size, (1000, 500))
        self.assertNotIn("bbox", body.decode())
        content = payload["messages"][0]["content"]
        self.assertEqual([m["type"] for m in content], ["text", "image_url", "text"])
        encoded = content[1]["image_url"]["url"].split(",", 1)[1]
        with Image.open(BytesIO(client.base64.b64decode(encoded))) as image:
            self.assertEqual((image.format, image.size), ("JPEG", (896, 448)))


class MeasurementTests(unittest.TestCase):
    def test_nearest_rank(self):
        for n, rank in ((1, 1), (20, 19), (30, 29), (64, 61)):
            self.assertEqual(client.p95(range(n, 0, -1)), rank)
            self.assertEqual(check.p95(range(n, 0, -1)), rank)

    def test_warmup_rotation_and_wall_time(self):
        result = client.Result(True, 1, 0.5, 1)
        with patch.object(client, "attempt", return_value=result) as stub, \
                patch.object(client, "perf_counter", side_effect=[2, 6, 9, 15]):
            summary = client.run([1, 2, 3, 4], options())
        self.assertEqual([c.args[0] for c in stub.call_args_list], [1, 1, 2, 3, 4, 3, 4, 1, 2])
        self.assertEqual(summary["correct_per_s"], 8 / 10)
        self.assertEqual(summary["attempts"], 8)

    def test_prefix_priming_is_excluded(self):
        for cache in ("off", "on"):
            with self.subTest(cache=cache), \
                    patch.object(client, "attempt", return_value=client.Result(False, 1, 1, 2)) as stub:
                summary = client.run(list(range(32)), options("shared_prefix", 4, 1, cache))
                self.assertEqual((stub.call_count, summary["attempts"], summary["model_calls"]), (32, 30, 30))
                self.assertEqual(summary["declared_prefix_cache"], cache)

    def test_too_few_timed_cases_fails_before_warmup(self):
        for mode, required in (("direct", 4), ("predicted_crop", 4), ("shared_prefix", 6)):
            with self.subTest(mode=mode), patch.object(client, "attempt") as send:
                opts = options(mode, 4, 1, "off")
                with self.assertRaisesRegex(ValueError, f"at least {required} examples"):
                    client.run(list(range(required - 1)), opts)
                send.assert_not_called()
                send.return_value = client.Result(False, 1, 0.1, 0.4)
                self.assertEqual(client.run(list(range(required)), opts)["attempts"], 4)

    def test_shared_prefix_cli_needs_cache_declaration_before_loading_images(self):
        args = ["benchmark.py", "--live", str(HERE / "fixture.json"), "--mode", "shared_prefix"]
        stderr = StringIO()
        with patch("sys.argv", args), patch.object(client, "prepare") as prepare, \
                redirect_stderr(stderr), self.assertRaises(SystemExit) as exit_status:
            client.main()
        self.assertEqual(exit_status.exception.code, 1)
        self.assertIn("--prefix-cache", stderr.getvalue())
        prepare.assert_not_called()

    def test_live_cli_records_cache_declaration_and_excludes_priming_cases(self):
        args = ["benchmark.py", "--live", str(HERE / "cases.json"), "--mode", "shared_prefix",
                "--prefix-cache", "off", "--workers", "4", "--passes", "1"]
        manifest = [{"image": "fixture.json", "bbox": [0, 0, 1, 1], "instruction": f"Click {i}"}
                    for i in range(6)]
        output = StringIO()
        with patch("sys.argv", args), patch.object(Path, "read_text", return_value=json.dumps(manifest)), \
                patch.object(client, "prepare", return_value=({"bbox": [0, 0, 1, 1]}, (100, 100), b"")), \
                patch.object(client, "request", return_value=((0.5, 0.5), 0.1, 0.2)) as send, \
                redirect_stdout(output):
            self.assertEqual(client.main(), 0)
        summary = json.loads(output.getvalue())
        self.assertEqual(send.call_count, 6)
        self.assertEqual(summary["declared_prefix_cache"], "off")
        self.assertEqual((summary["attempts"], summary["latency_samples"], summary["correct"]), (4, 4, 4))

    def test_errors_count_in_attempts_but_not_latency_samples(self):
        hit = client.Result(True, 1, 0.25, 1)
        miss = client.Result(False, 1, 0.4, 2)
        failed = client.Result(False, 1, error=True)
        with patch.object(client, "attempt", side_effect=[hit, hit, failed, miss]), \
                patch.object(client, "perf_counter", side_effect=[2, 12]):
            summary = client.run([1, 2, 3], options(passes=1))
        self.assertIsNone(summary["declared_prefix_cache"])
        self.assertEqual((summary["attempts"], summary["correct"], summary["serving_errors"]), (3, 1, 1))
        self.assertEqual(summary["correct_per_s"], 1 / 10)
        self.assertEqual(summary["latency_samples"], 2)
        self.assertEqual((summary["p95_first_content_s"], summary["p95_completion_s"]), (0.4, 2))

    def test_failed_warmup_aborts_without_measurement(self):
        with patch.object(client, "attempt", return_value=client.Result(False, 1, error=True)) as stub:
            with self.assertRaisesRegex(ValueError, "Warm-up failed"):
                client.run([1], options())
        self.assertEqual(stub.call_count, 1)

    def test_failed_live_attempt_returns_nonzero_and_null_percentiles(self):
        args = ["benchmark.py", "--live", str(HERE / "cases.json"), "--passes", "1"]
        manifest = [{"image": "fixture.json", "bbox": [0, 0, 1, 1], "instruction": "Click"}]
        output = StringIO()
        with patch("sys.argv", args), patch.object(Path, "read_text", return_value=json.dumps(manifest)), \
                patch.object(client, "prepare", return_value=({}, (100, 100), b"")), \
                patch.object(client, "attempt", side_effect=[
                    client.Result(True, 1, 0.1, 0.5), client.Result(False, 1, error=True)
                ]), redirect_stdout(output):
            self.assertEqual(client.main(), 1)
        summary = json.loads(output.getvalue())
        self.assertEqual((summary["attempts"], summary["latency_samples"], summary["serving_errors"]), (1, 0, 1))
        self.assertIsNone(summary["p95_first_content_s"])
        self.assertIsNone(summary["p95_completion_s"])

    def test_check_published_tables(self):
        result = check.check()
        self.assertEqual(len(result), 11)

    def test_corrupted_percentile_fails(self):
        original = check.load_rows

        def wrong(path):
            for key, row in original(path):
                if path.name == "vllm-gb10.csv":
                    row["p95_completion_s"] = "0"
                yield key, row

        with patch.object(check, "load_rows", wrong), self.assertRaisesRegex(ValueError, "p95 mismatch"):
            check.check()


if __name__ == "__main__":
    unittest.main()
