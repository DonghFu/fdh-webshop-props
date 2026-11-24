"""Log-only fix with the actual pinned AppWorld CPU dependencies."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from appworld.requester import RequestTracker
from benchmark.appworld_runtime_compat import install, ELLIPSIS_LOG_MARKER


class AppWorldLogCompatibilityTest(unittest.TestCase):
    def test_real_encoder_reproduces_then_logs_ellipsis_without_mutating_call(self):
        tracker = RequestTracker()
        tracker.add_request(
            "get", "/amazon/products", dict(query=[Ellipsis, "actual string"])
        )
        tracker.num_requests_reset_on = 1
        original = RequestTracker.save
        before = deepcopy(tracker.requests)
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "api_calls.jsonl"
            try:
                with self.assertRaises(ValueError):
                    tracker.save(str(target))
                install()
                tracker.save(str(target))
                record = json.loads(target.read_text())
                self.assertEqual(
                    record["data"]["query"], [ELLIPSIS_LOG_MARKER, "actual string"]
                )
                self.assertEqual(tracker.requests, before)
                self.assertIs(tracker.requests[0]["data"]["query"][0], Ellipsis)
                self.assertEqual(tracker.num_requests_reset_on, 1)
                first = RequestTracker.save
                install()
                self.assertIs(RequestTracker.save, first)
                # Disk/infrastructure errors still abort rather than being hidden.
                with patch(
                    "appworld.requester.write_jsonl", side_effect=OSError("disk full")
                ):
                    with self.assertRaisesRegex(OSError, "disk full"):
                        tracker.save(str(target))
            finally:
                RequestTracker.save = original

    def test_ordinary_requests_keep_the_original_json_log_bytes(self):
        tracker = RequestTracker()
        tracker.add_request("get", "/amazon/products", dict(query="normal", limit=3))
        original = RequestTracker.save
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "api_calls.jsonl"
            try:
                tracker.save(str(target))
                before = target.read_bytes()
                install()
                tracker.save(str(target))
                self.assertEqual(target.read_bytes(), before)
            finally:
                RequestTracker.save = original


if __name__ == "__main__":
    unittest.main()
