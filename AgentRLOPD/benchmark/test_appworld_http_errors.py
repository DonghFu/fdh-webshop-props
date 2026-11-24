"""Actual local HTTP failures remain fatal, correlated and never replayed."""

import gzip
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import pickle
import tempfile
from threading import Thread
import unittest

from agent_system.appworld_client import AppWorldClient, AppWorldHTTPError
from benchmark.appworld_failure_audit import collect


class AppWorldHTTPErrorTest(unittest.TestCase):
    def test_execute_500_preserves_context_and_is_not_retried_or_rewarded(self):
        calls = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                calls.append(self.path)
                self.rfile.read(int(self.headers["Content-Length"]))
                body = b"Internal Server Error"
                self.send_response(500)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        with HTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                client = AppWorldClient(
                    f"http://127.0.0.1:{server.server_port}", "fixture"
                )
                client.task_id = "synthetic_1"
                client.current_experiment = "fixture/episode_000001"
                with self.assertRaises(AppWorldHTTPError) as caught:
                    client.step("print(1)")
                self.assertEqual(calls, ["/execute"])
                self.assertFalse(client.done)
                self.assertEqual(caught.exception.status, 500)
                restored = pickle.loads(pickle.dumps(caught.exception))
                self.assertIn("synthetic_1", str(restored))
                self.assertIn("step=1", str(restored))
                self.assertIn(client.url, str(restored))
                self.assertEqual(restored.endpoint, "/execute")
            finally:
                server.shutdown()
                thread.join()

    def test_audit_collects_error_server_logs_with_literal_dollar_path(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "repo"
            run = root / "checkpoints/appworld_1p7b_full_$_fixture/rlsd"
            (run / "servers").mkdir(parents=True)
            (run / "train.log").write_text("HTTP 500\n")
            (run / "failed.json").write_text("{}")
            (run / "servers/server_0.log").write_text(
                "Traceback\nValueError: fixture\n"
            )
            (run / "servers/server_1.log").write_text("normal startup\n")
            output = Path(directory) / "return"
            result = collect(root, output)
            self.assertEqual(result["runs"][0]["server_error_logs"], ["server_0.log"])
            self.assertEqual(len(result["files"]), 3)
            self.assertEqual((run / "train.log").read_text(), "HTTP 500\n")
            for record in result["files"]:
                self.assertEqual(
                    gzip.decompress((output / record["returned"]).read_bytes()),
                    Path(record["source"]).read_bytes(),
                )


if __name__ == "__main__":
    unittest.main()
