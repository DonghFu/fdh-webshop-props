"""Real TCP/child-process lifecycle checks, without models or AppWorld data."""

import json
import errno
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from benchmark.appworld_servers import ServerPool
from agent_system.appworld_client import AppWorldClient
from agent_system.appworld_protocol import ENGINE_VERSION

POPEN = subprocess.Popen
CHILD = r"""
import http.server,json,socket,sys,os,signal,time
fd=int(sys.argv[1])
class Handler(http.server.BaseHTTPRequestHandler):
 def do_GET(self):
  data=json.dumps({'message':'AppWorld test listener'}).encode()
  self.send_response(200);self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
 def log_message(self,*args): pass
server=http.server.HTTPServer(('127.0.0.1',0),Handler,bind_and_activate=False)
server.socket.close();server.socket=socket.socket(fileno=fd);server.server_address=server.socket.getsockname()
if os.environ.get('APPWORLD_TEST_HOLD_FD')=='1' and os.fork()==0:
 signal.signal(signal.SIGTERM,signal.SIG_IGN)
 while True: time.sleep(30)
server.serve_forever()
"""


class AppWorldServerLifecycleTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "source_manifest.json").write_text("{}")
        self.audit = patch(
            "benchmark.appworld_servers.subprocess.check_output",
            return_value=json.dumps({"engine_version": ENGINE_VERSION}),
        )
        self.audit.start()
        self.created = []

    def tearDown(self):
        self.audit.stop()
        self.temp.cleanup()

    def spawn(self, cmd, **kw):
        self.assertTrue(kw["start_new_session"])
        fd = int(cmd[cmd.index("--fd") + 1])
        self.assertEqual(kw["pass_fds"], (fd,))
        p = POPEN([sys.executable, "-u", "-c", CHILD, str(fd)], **kw)
        self.created.append(p)
        return p

    def pool(self, name, count=2, port=0):
        return ServerPool(
            sys.executable,
            self.root,
            self.root / name,
            count,
            base_port=port,
            startup_timeout=5,
        )

    def assert_released(self, urls):
        for url in urls:
            # Killing a descendant delivers a signal; its fd is released when
            # the kernel schedules exit, not synchronously in killpg().
            deadline = time.monotonic() + 2
            while True:
                try:
                    with socket.socket() as sock:
                        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                        sock.bind(("127.0.0.1", int(url.rsplit(":", 1)[1])))
                        sock.listen()
                    break
                except OSError as exc:
                    if exc.errno != errno.EADDRINUSE or time.monotonic() >= deadline:
                        raise
                    time.sleep(0.02)
        self.assertTrue(all(p.poll() is not None for p in self.created))

    def test_busy_foreign_port_is_untouched_and_inherited_listener_works(self):
        with socket.socket() as foreign:
            foreign.bind(("127.0.0.1", 0))
            foreign.listen()
            port = foreign.getsockname()[1]
            with patch(
                "benchmark.appworld_servers.subprocess.Popen", side_effect=self.spawn
            ):
                with self.pool("busy", port=port) as pool:
                    urls = list(pool.urls)
                    self.assertEqual(len(set(urls)), 2)
                    self.assertNotIn(f"http://127.0.0.1:{port}", urls)
                    for url in urls:
                        self.assertIn(
                            "AppWorld",
                            AppWorldClient(url, "test").request("/")["message"],
                        )
                    record = json.loads(pool.path.read_text())
                    self.assertEqual(record["allocation"], "inherited-listener-fd-v1")
                self.assert_released(urls)
                # The unrelated listener still owns its port after our cleanup.
                with socket.create_connection(("127.0.0.1", port), timeout=1):
                    pass

    def test_consecutive_methods_reuse_preferred_port_after_http_connections(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        with patch(
            "benchmark.appworld_servers.subprocess.Popen", side_effect=self.spawn
        ):
            for i in range(3):
                with self.pool(f"method_{i}", count=1, port=port) as pool:
                    self.assertEqual(pool.urls, [f"http://127.0.0.1:{port}"])
                    AppWorldClient(pool.urls[0], "test").request("/")
                self.assert_released(pool.urls)

    def test_simultaneous_auto_pools_are_disjoint(self):
        with patch(
            "benchmark.appworld_servers.subprocess.Popen", side_effect=self.spawn
        ):
            with self.pool("first") as first:
                with self.pool("second") as second:
                    self.assertFalse(set(first.urls) & set(second.urls))
                    self.assertEqual(len(set(first.urls + second.urls)), 4)
            self.assert_released(first.urls + second.urls)

    def test_partial_startup_failure_reaps_previous_server_and_closes_logs(self):
        def fail_second(cmd, **kw):
            if self.created:
                p = POPEN([sys.executable, "-c", "raise SystemExit(3)"], **kw)
                self.created.append(p)
                return p
            return self.spawn(cmd, **kw)

        pool = self.pool("failure")
        with patch(
            "benchmark.appworld_servers.subprocess.Popen", side_effect=fail_second
        ):
            with self.assertRaisesRegex(RuntimeError, "exited"):
                with pool:
                    pass
        self.assertTrue(all(log.closed for log in pool.logs))
        self.assert_released(pool.urls)

    @unittest.skipUnless(hasattr(__import__("os"), "fork"), "POSIX process groups")
    def test_cleanup_releases_fd_held_by_sigterm_ignoring_descendant(self):
        with patch.dict("os.environ", {"APPWORLD_TEST_HOLD_FD": "1"}):
            with patch(
                "benchmark.appworld_servers.subprocess.Popen", side_effect=self.spawn
            ):
                with self.pool("descendant", count=1) as pool:
                    urls = list(pool.urls)
                self.assert_released(urls)


if __name__ == "__main__":
    unittest.main()
