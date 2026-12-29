"""Offline tests. No request reaches a socket, including the transport test."""

from argparse import Namespace
from contextlib import redirect_stdout
from io import BytesIO, StringIO
import json
from pathlib import Path
import unittest
from unittest.mock import MagicMock, patch

import benchmark as client
import check

HERE = Path(__file__).resolve().parent


def options(mode="direct", workers=1, passes=2):
    return Namespace(checkpoint="BF16", mode=mode, workers=workers, passes=passes, cap=896, port=8000)


class ScoringTests(unittest.TestCase):
    def test_fixture_never_connects(self):
        with patch.object(client, "HTTPConnection", side_effect=AssertionError), redirect_stdout(StringIO()):
            client.offline(HERE / "fixture.json")

    def test_one_point_and_inclusive_edges(self):
        box = [0, 0.2, 0.8, 1]
        self.assertTrue(client.hit(client.point("click [800, 1000]"), box))
        self.assertFalse(client.hit(client.point("(0, 199)"), box))
        for invalid in ("[1, 0.5]", "[5,-3]", "[5,6] [5,6]", "(1001,0)", ""):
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
        with patch.object(client, "attempt", return_value=client.Result(False, 1, 1, 2)) as stub:
            summary = client.run(list(range(32)), options("shared_prefix", workers=4, passes=1))
        self.assertEqual((stub.call_count, summary["attempts"], summary["model_calls"]), (32, 30, 30))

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
