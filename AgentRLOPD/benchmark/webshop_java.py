"""Locate an existing Linux JVM without mistaking a Conda prefix for JAVA_HOME."""

import argparse
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys


def jvm_in(home):
    home = Path(home).expanduser().resolve()
    for pattern in ("lib/server/libjvm.so", "jre/lib/server/libjvm.so",
                    "jre/lib/*/server/libjvm.so", "lib/*/server/libjvm.so",
                    "jre/lib/*/default/libjvm.so"):
        for library in sorted(home.glob(pattern)):
            if library.is_file() and library.stat().st_size:
                return library.resolve()
    return None


def home_for_library(library):
    # Works for JDK 9+ lib/server and JDK 8 jre/lib/<arch>/server layouts.
    for parent in library.parents:
        if parent.name == "lib":
            return parent.parent
    return library.parent


def locate_java(environment=None, system_root=Path("/usr/lib/jvm")):
    environment = os.environ if environment is None else environment
    explicit = environment.get("JVM_PATH")
    if explicit:
        library = Path(explicit).expanduser().resolve()
        if library.is_file() and library.stat().st_size:
            home = home_for_library(library)
            supplied = environment.get("JAVA_HOME")
            if supplied and jvm_in(supplied) == library:
                home = Path(supplied).expanduser().resolve()
            return home, library

    homes = []
    for key in ("JAVA_HOME", "JDK_HOME", "JRE_HOME"):
        if environment.get(key):
            homes.append(Path(environment[key]).expanduser())
    java = shutil.which("java", path=environment.get("PATH", ""))
    if java:
        homes.append(Path(java).resolve().parent.parent)
    if environment.get("CONDA_PREFIX"):
        prefix = Path(environment["CONDA_PREFIX"])
        homes.extend((prefix / "lib/jvm", prefix / "jre", prefix))
        homes.extend(sorted((prefix / "lib/jvm").glob("*")))
    # First prefer the caller's existing valid JVM; do not override it merely
    # because the currently active Conda environment has a java executable.
    for home in homes:
        library = jvm_in(home)
        if library:
            return home.resolve(), library

    # A java executable can be a launcher script instead of a symlink. Ask the
    # executable for its real runtime home rather than infer it from bin/java.
    if java:
        try:
            result = subprocess.run([java, "-XshowSettings:properties", "-version"],
                                    env=dict(environment), capture_output=True, text=True, timeout=15)
            match = re.search(r"^\s*java\.home\s*=\s*(.+)$", result.stderr, re.MULTILINE)
            if result.returncode == 0 and match:
                home = Path(match.group(1).strip())
                library = jvm_in(home)
                if library:
                    return home.resolve(), library
        except (OSError, subprocess.TimeoutExpired):
            pass
    for home in sorted(Path(system_root).glob("*")):
        library = jvm_in(home)
        if library:
            return home.resolve(), library
    raise RuntimeError(
        "No existing libjvm.so found. JAVA_HOME=%r; JVM_PATH=%r; CONDA_PREFIX=%r; java=%r. "
        "Set JAVA_HOME to the actual Java installation and JVM_PATH to its libjvm.so "
        "(not to the Conda environment root). No packages were changed."
        % (environment.get("JAVA_HOME"), explicit, environment.get("CONDA_PREFIX"), java))


def configure_java(environment=None):
    environment = os.environ if environment is None else environment
    home, library = locate_java(environment)
    environment["JAVA_HOME"] = str(home)
    environment["JVM_PATH"] = str(library)
    print(f"[Java] JAVA_HOME={home}; JVM_PATH={library}", file=sys.stderr, flush=True)
    return {key: environment[key] for key in ("JAVA_HOME", "JVM_PATH")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shell", action="store_true", help="Print safely quoted Bash exports")
    args = parser.parse_args()
    try:
        variables = configure_java()
    except RuntimeError as exc:
        parser.exit(1, f"[Java error] {exc}\n")
    if args.shell:
        for key, value in variables.items():
            print(f"export {key}={shlex.quote(value)}")


if __name__ == "__main__":
    main()
