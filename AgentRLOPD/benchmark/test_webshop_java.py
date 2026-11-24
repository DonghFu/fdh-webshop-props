"""Regression tests for Conda symlinks, nested JDKs and explicit JVM overrides."""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from benchmark.webshop_java import configure_java, locate_java
from benchmark.webshop_matrix import build_command, render_script, resolve_config


def fake_jdk(home, legacy=False):
    home.mkdir(parents=True, exist_ok=True)
    library = home / ("jre/lib/amd64/server/libjvm.so" if legacy else "lib/server/libjvm.so")
    library.parent.mkdir(parents=True, exist_ok=True)
    library.write_bytes(b"JVM fixture")
    java = home / "bin/java"
    java.parent.mkdir(parents=True, exist_ok=True)
    java.write_text("#!/bin/sh\nexit 0\n")
    java.chmod(0o755)
    return library


class WebshopJavaTest(unittest.TestCase):
    def test_conda_java_symlink_does_not_make_prefix_java_home(self):
        with tempfile.TemporaryDirectory() as tmp:
            prefix = Path(tmp) / "verl-webshop"
            home = prefix / "lib/jvm"
            library = fake_jdk(home)
            (prefix / "bin").mkdir()
            (prefix / "bin/java").symlink_to(home / "bin/java")
            environment = {"CONDA_PREFIX": str(prefix), "JAVA_HOME": str(prefix),
                           "PATH": str(prefix / "bin")}
            self.assertEqual(locate_java(environment, Path(tmp) / "system"), (home.resolve(), library.resolve()))

    def test_valid_previous_java_home_wins_over_active_conda(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = Path(tmp) / "working JDK"
            active = Path(tmp) / "active"
            expected = fake_jdk(old)
            fake_jdk(active / "lib/jvm")
            environment = {"JAVA_HOME": str(old), "CONDA_PREFIX": str(active), "PATH": ""}
            self.assertEqual(locate_java(environment, Path(tmp) / "system"), (old.resolve(), expected.resolve()))

    def test_explicit_jvm_path_and_legacy_jdk(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "jdk8"
            library = fake_jdk(home, legacy=True)
            environment = {"JAVA_HOME": str(home), "JVM_PATH": str(library), "PATH": ""}
            self.assertEqual(locate_java(environment), (home.resolve(), library.resolve()))
            environment["JAVA_HOME"] = str(Path(tmp) / "wrong")
            self.assertEqual(locate_java(environment), ((home / "jre").resolve(), library.resolve()))

    def test_launcher_script_reports_real_java_home(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "real"
            library = fake_jdk(home)
            wrapper = Path(tmp) / "bin/java"
            wrapper.parent.mkdir()
            wrapper.write_text(f"#!/bin/sh\nprintf '    java.home = {home}\\n' >&2\n")
            wrapper.chmod(0o755)
            environment = {"PATH": str(wrapper.parent), "JAVA_HOME": str(Path(tmp) / "wrong")}
            self.assertEqual(locate_java(environment, Path(tmp) / "system"), (home.resolve(), library.resolve()))

    def test_no_jvm_fails_with_actionable_diagnostic(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, "No existing libjvm.so found"):
                locate_java({"PATH": "", "CONDA_PREFIX": tmp}, Path(tmp) / "system")

    def test_jvm_reaches_training_shell_and_ray_workers(self):
        with tempfile.TemporaryDirectory(prefix="jdk quoted ") as tmp:
            home = Path(tmp) / "java"
            library = fake_jdk(home)
            with patch.dict(os.environ, {"JAVA_HOME": str(home), "JVM_PATH": str(library)}):
                variables = configure_java()
                command = build_command("4b", "grpo", Path(tmp) / "training")
                config = resolve_config(command, "grpo")
                for key, value in variables.items():
                    self.assertEqual(config.ray_init.runtime_env.env_vars[key], value)
                code = "import os, json; print(json.dumps([os.environ['JAVA_HOME'], os.environ['JVM_PATH']]))"
                fake = command[:2] + ["-c", code] + command[4:]
                # Run the saved script in a process whose inherited paths are
                # wrong: its explicit exports must still restore the selected JVM.
                script = render_script(fake, "grpo")
                environment = dict(os.environ, JAVA_HOME="wrong", JVM_PATH="wrong")
                result = subprocess.run(["bash"], input=script, text=True, capture_output=True,
                                        env=environment, check=True)
                import json
                self.assertEqual(json.loads(result.stdout), [str(home.resolve()), str(library.resolve())])


if __name__ == "__main__":
    unittest.main()
