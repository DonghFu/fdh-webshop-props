"""Return bounded existing AppWorld crash evidence, without models or simulator calls."""

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import re


def collect(root, output, max_runs=24):
    root = Path(root).resolve()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    logs = [
        p
        for p in (root / "checkpoints").glob("appworld_*/*/train.log")
        if p.is_file()
        and not p.is_symlink()
        and not p.parent.is_symlink()
        and not p.parent.parent.is_symlink()
    ]
    logs.sort(
        key=lambda p: ((p.parent / "failed.json").exists(), p.stat().st_mtime_ns),
        reverse=True,
    )
    manifest = dict(
        utc=datetime.now(timezone.utc).isoformat(),
        root=str(root),
        runs=[],
        files=[],
        errors=[],
        skipped=[],
        modified_training=False,
        raw_bytes=0,
    )
    budget = 64 * 1024 * 1024

    def copy(source, run, limit):
        if not source.is_file() or source.is_symlink():
            return
        try:
            with source.open("rb") as stream:
                before = source.stat()
                offset = max(0, before.st_size - limit)
                stream.seek(offset)
                data = stream.read(min(before.st_size, limit))
                after = source.stat()
            if manifest["raw_bytes"] + len(data) > budget:
                manifest["skipped"].append(
                    dict(source=str(source), reason="64MiB total cap")
                )
                return
            ident = hashlib.sha256(str(run).encode()).hexdigest()[:16]
            target = output / "runs" / ident / (str(source.relative_to(run)) + ".gz")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(gzip.compress(data, mtime=0))
            manifest["files"].append(
                dict(
                    source=str(source),
                    returned=str(target.relative_to(output)),
                    source_bytes=before.st_size,
                    tail_offset=offset,
                    copied_bytes=len(data),
                    copied_sha256=hashlib.sha256(data).hexdigest(),
                    changed_while_reading=(before.st_size, before.st_mtime_ns)
                    != (after.st_size, after.st_mtime_ns),
                )
            )
            manifest["raw_bytes"] += len(data)
        except OSError as exc:
            manifest["errors"].append(dict(source=str(source), error=str(exc)))

    for log in logs[:max_runs]:
        run = log.parent
        record = dict(
            path=str(run), failed=(run / "failed.json").exists(), server_error_logs=[]
        )
        manifest["runs"].append(record)
        for name in (
            "launch.json",
            "resolved.yaml",
            "failed.json",
            "completed.json",
            "latest_checkpointed_iteration.txt",
            "preflight.json",
            "servers/pool.json",
            "servers/runtime.json",
        ):
            copy(run / name, run, 256 * 1024)
        copy(log, run, 2 * 1024 * 1024)
        for server in sorted((run / "servers").glob("server_*.log")):
            if server.is_symlink() or (run / "servers").is_symlink():
                continue
            try:
                with server.open("rb") as stream:
                    stream.seek(max(0, server.stat().st_size - 65536))
                    tail = stream.read(65536)
                if re.search(rb"Traceback|ERROR|Exception|Error:|exception", tail):
                    record["server_error_logs"].append(server.name)
                    copy(server, run, 1024 * 1024)
            except OSError as exc:
                manifest["errors"].append(dict(source=str(server), error=str(exc)))
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )
    print(
        f"[appworld-crash] runs={len(manifest['runs'])} files={len(manifest['files'])} "
        f"server_error_logs={sum(len(r['server_error_logs']) for r in manifest['runs'])}; {output}",
        flush=True,
    )
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    collect(args.root, args.output)


if __name__ == "__main__":
    main()
