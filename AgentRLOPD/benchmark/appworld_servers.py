"""Own a per-run pool of isolated official simulator processes; no global kill."""

from concurrent.futures import ThreadPoolExecutor
import errno
import hashlib
import json
import os
from pathlib import Path
import socket
import signal
import subprocess
import time

from agent_system.appworld_protocol import ENGINE_VERSION
from agent_system.appworld_client import AppWorldClient


class ServerPool:
    def __init__(self, python, root, output, count, base_port=0, startup_timeout=180):
        self.python = str(python)
        self.root = Path(root).resolve()
        self.output = Path(output).resolve()
        self.count = count
        self.base_port = base_port
        self.startup_timeout = startup_timeout
        self.processes = []
        self.logs = []
        self.urls = []
        if self.count < 1 or not 0 <= self.base_port <= 65535:
            raise ValueError("Expected a positive server count and port in 0..65535")

    def _listener(self, index):
        """Reserve a real listener until the child inherits its descriptor.

        REUSEADDR handles connections left in TIME_WAIT after an owned server
        exits. A live listener is never reused: fall back to an OS-selected
        free port. Do not close a test socket and race another process to bind.
        """
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            preferred = self.base_port + index if self.base_port else 0
            if preferred > 65535:
                preferred = 0
            try:
                sock.bind(("127.0.0.1", preferred))
                sock.listen(socket.SOMAXCONN)
            except OSError as exc:
                if exc.errno != errno.EADDRINUSE or preferred == 0:
                    raise
                sock.close()
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind(("127.0.0.1", 0))
                sock.listen(socket.SOMAXCONN)
                print(
                    f"[appworld] port {preferred} occupied; assigned {sock.getsockname()[1]}",
                    flush=True,
                )
            return sock
        except BaseException:
            sock.close()
            raise

    def __enter__(self):
        # Capture the actual independent CPU runtime without importing it in
        # the GPU process. Digests reveal no decrypted benchmark contents.
        audit = """import json,sys,hashlib
from importlib.metadata import version,distribution
from pathlib import Path
root=Path(distribution('appworld').locate_file('appworld'))
files=['environment.py','serve/environment.py','evaluator.py','requester.py','.source/apps.bundle']
print(json.dumps(dict(engine_version=version('appworld'),python=sys.version,
packages={n:version(n) for n in ['appworld','pydantic','fastapi','sqlmodel','SQLAlchemy','ipython','freezegun','polyfactory','pendulum']},
engine_sha256={n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in files})))
"""
        self.runtime = json.loads(
            subprocess.check_output([self.python, "-c", audit], text=True)
        )
        compatibility = Path(__file__).with_name("appworld_runtime_compat.py")
        self.runtime["agentrl_logging_compatibility"] = dict(
            id="request-log-ellipsis-v1",
            sha256=hashlib.sha256(compatibility.read_bytes()).hexdigest(),
        )
        found = self.runtime["engine_version"]
        if found != ENGINE_VERSION:
            raise ValueError(f"Expected AppWorld {ENGINE_VERSION}, got {found}")
        if not (self.root / "source_manifest.json").is_file():
            raise FileNotFoundError("Prepare AppWorld data first")
        self.output.mkdir(parents=True, exist_ok=False)
        try:
            for i in range(self.count):
                log = (self.output / f"server_{i}.log").open("w")
                self.logs.append(log)
                env = dict(
                    os.environ,
                    APPWORLD_ROOT=str(self.root),
                    PYTHONPATH="",
                    PYTHONUNBUFFERED="1",
                    PYTHONDONTWRITEBYTECODE="1",
                    OMP_NUM_THREADS="1",
                    OPENBLAS_NUM_THREADS="1",
                    MKL_NUM_THREADS="1",
                )
                with self._listener(i) as listener:
                    port = listener.getsockname()[1]
                    self.urls.append(f"http://127.0.0.1:{port}")
                    self.processes.append(
                        subprocess.Popen(
                            [
                                self.python,
                                str(
                                    Path(__file__).with_name("appworld_server_entry.py")
                                ),
                                "--fd",
                                str(listener.fileno()),
                                "--no-access-log",
                                "--log-level",
                                "warning",
                            ],
                            cwd=self.root,
                            env=env,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            pass_fds=(listener.fileno(),),
                            start_new_session=True,
                        )
                    )
                if (i + 1) % 8 == 0:
                    self._wait(range(i - 7, i + 1))
            self._wait(range((self.count // 8) * 8, self.count))
            path = self.output / "pool.json"
            path.write_text(
                json.dumps(
                    dict(
                        engine_version=found,
                        allocation="inherited-listener-fd-v1",
                        requested_base_port=self.base_port,
                        urls=self.urls,
                        pids=[p.pid for p in self.processes],
                    ),
                    indent=2,
                )
                + "\n"
            )
            self.path = path
            (self.output / "runtime.json").write_text(
                json.dumps(self.runtime, indent=2) + "\n"
            )
            print(
                f"[appworld] {self.count} isolated servers ready; pool={path}",
                flush=True,
            )
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def _wait(self, indices):
        def ready(i):
            deadline = time.monotonic() + self.startup_timeout
            client = AppWorldClient(self.urls[i], "readiness", timeout=2)
            while time.monotonic() < deadline:
                if self.processes[i].poll() is not None:
                    raise RuntimeError(f"AppWorld server {i} exited; see {self.output}")
                try:
                    if "AppWorld" in client.request("/").get("message", ""):
                        return
                except (OSError, ValueError):
                    pass
                time.sleep(0.2)
            raise TimeoutError(f"AppWorld server {i} startup timeout")

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(ready, indices))

    def __exit__(self, *exc):
        def owned_group(p, sig):
            # Every Popen above creates a new session/group. Never inspect or
            # terminate processes belonging to someone else's listener.
            try:
                os.killpg(p.pid, sig)
            except ProcessLookupError:
                pass

        for p in self.processes:
            owned_group(p, signal.SIGTERM)
        deadline = time.monotonic() + 10
        for p in self.processes:
            try:
                p.wait(timeout=max(0.01, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                owned_group(p, signal.SIGKILL)
                p.wait()
        # Clear descendants that retained a listening fd after the leader
        # exited. SIGTERM/kill above is scoped to our newly created groups.
        for p in self.processes:
            owned_group(p, signal.SIGKILL)
        for log in self.logs:
            log.close()
