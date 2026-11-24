"""Collect a CPU-only WebShop/JVM report without changing installed packages."""

import argparse
from datetime import datetime
import importlib.metadata
import os
from pathlib import Path
import shutil
import subprocess
import sys

from benchmark.webshop_java import home_for_library, locate_java


ROOT = Path(__file__).resolve().parents[1]
WEBSHOP = Path("agent_system/environments/env_package/webshop/webshop")


def command(argv, environment=None, timeout=30):
    try:
        result = subprocess.run(argv, env=environment, cwd=ROOT, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                errors="replace", timeout=timeout)
        return result.returncode, result.stdout
    except subprocess.TimeoutExpired as exc:
        output = exc.stdout or ""
        if isinstance(output, bytes):
            output = output.decode(errors="replace")
        return 124, output + "\nTIMEOUT\n"
    except OSError as exc:
        return 127, str(exc) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "analysis/webshop_environment.txt")
    parser.add_argument("--jvm", type=Path, action="append", default=[],
                        help="Also test this exact libjvm.so path (repeatable)")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as report:
        def emit(value):
            print(value, flush=True)
            print(value, file=report, flush=True)

        def run(label, argv, environment=None, timeout=30):
            code, output = command(argv, environment, timeout)
            emit(f"\n[{label}] exit={code}\n{output.rstrip()}")
            return code, output

        emit(f"WebShop diagnostic: {datetime.now().isoformat()}\nrepository={ROOT}")
        emit(f"python={sys.executable}\nversion={sys.version}\nplatform={sys.platform}")
        for key in ("CONDA_DEFAULT_ENV", "CONDA_PREFIX", "JAVA_HOME", "JDK_HOME", "JRE_HOME",
                    "JVM_PATH", "LD_LIBRARY_PATH", "PYTHONPATH", "_JAVA_OPTIONS", "JAVA_TOOL_OPTIONS"):
            emit(f"{key}={os.environ.get(key, '<unset>')}")
        run("Git revision", ["git", "log", "-1", "--format=%h %s"])
        conda = os.environ.get("CONDA_EXE") or shutil.which("conda")
        if conda:
            run("Conda environments", [conda, "env", "list"])
            run("Installed OpenJDK", [conda, "list", "openjdk"])
        for package in ("pyserini", "pyjnius", "torch", "vllm", "ray", "spacy"):
            try:
                dist = importlib.metadata.distribution(package)
                emit(f"package {package}: {dist.version}; location={dist.locate_file('')}")
            except importlib.metadata.PackageNotFoundError:
                emit(f"package {package}: MISSING")
        java = shutil.which("java")
        emit(f"java on PATH={java}; resolved={Path(java).resolve() if java else None}")
        if java:
            run("Java runtime settings", [java, "-XshowSettings:properties", "-version"])
        libraries = set(path.expanduser().resolve() for path in args.jvm)
        try:
            home, library = locate_java()
            emit(f"launcher selection: JAVA_HOME={home}; JVM_PATH={library}")
            libraries.add(library)
        except Exception as exc:
            emit(f"launcher selection FAILED: {type(exc).__name__}: {exc}")
        # Search runtime directories only; never traverse model/data/checkpoint trees.
        roots = [Path("/root/miniconda3"), Path("/usr/lib/jvm"), Path("/opt"), Path("/usr/local/lib/jvm")]
        prefix = os.environ.get("CONDA_PREFIX")
        if prefix:
            roots.append(Path(prefix))
        roots = sorted(set(path for path in roots if path.is_dir()))
        if roots:
            _, output = run("Existing JVM libraries", ["find", *map(str, roots),
                             "-name", "libjvm.so", "-print"], timeout=60)
            libraries.update(Path(line).resolve() for line in output.splitlines()
                             if line.startswith("/") and Path(line).is_file())
        index_paths = []
        for repository in (ROOT, Path("/gemini/space/sqs1/SDAR")):
            for name in ("items_shuffle.json", "items_ins_v2.json", "items_human_ins.json"):
                path = repository / WEBSHOP / "data" / name
                emit(f"data: {path}; resolved={path.resolve()}; exists={path.is_file()}")
            index = repository / WEBSHOP / "search_engine/indexes"
            segments = sorted(path.name for path in index.glob("segments_*"))
            emit(f"index: {index}; resolved={index.resolve()}; segments={segments}")
            if segments and index.resolve() not in index_paths:
                index_paths.append(index.resolve())
        # One fresh process per JVM: JNI cannot switch runtimes after initialization.
        probe = '''
import ctypes, json, os, traceback
try:
    ctypes.CDLL(os.environ["JVM_PATH"])
    print("native libjvm load: OK", flush=True)
    from pyserini.search.lucene import LuceneSearcher
    from jnius import autoclass
    system = autoclass("java.lang.System")
    print("JNI java.home:", system.getProperty("java.home"), flush=True)
    print("JNI java.version:", system.getProperty("java.version"), flush=True)
    print("Pyserini Lucene import: OK", flush=True)
    for path in json.loads(os.environ["WEBSHOP_DIAGNOSTIC_INDEXES"]):
        searcher = None
        try:
            searcher = LuceneSearcher(path)
            hits = searcher.search("shoes", k=1)
            print("index:", path, "documents:", searcher.num_docs,
                  "hits:", len(hits), flush=True)
        except Exception:
            traceback.print_exc()
        finally:
            if searcher is not None:
                searcher.close()
except Exception:
    traceback.print_exc()
    raise SystemExit(1)
'''
        import json
        for library in sorted(libraries):
            environment = dict(os.environ)
            environment.update(JAVA_HOME=str(home_for_library(library)), JVM_PATH=str(library),
                               WEBSHOP_DIAGNOSTIC_INDEXES=json.dumps(list(map(str, index_paths))))
            run(f"JVM + Lucene probe: {library}", [sys.executable, "-u", "-c", probe],
                environment, timeout=60)
        if not libraries:
            emit("No libjvm.so found in the searched directories. Supply --jvm if installed elsewhere.")
        emit("\nReport complete. Probes did not install packages or start training/Ray.")
    print(f"Saved: {args.output.resolve()}")


if __name__ == "__main__":
    main()
