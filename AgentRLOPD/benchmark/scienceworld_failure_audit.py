"""Read-only, bounded ScienceWorld 8B traceback/config collection for Git return."""

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import re

METHODS = {"grpo", "gigpo", "rlsd", "sdar", "stepopsd", "agentopsd", "esopd"}
METADATA = ("launch.json", "resolved.yaml", "es_opd_resolved.yaml", "failed.json",
            "completed.json", "exit.json", "latest_checkpointed_iteration.txt")


def collect(root, output, max_runs=32):
    root = Path(root).resolve()
    output = Path(output)

    def safe(path):
        return path.is_file() and not path.is_symlink() and path.resolve() == path.absolute()

    runs = set()
    for batch in (root / "checkpoints").glob("scienceworld*"):
        if batch.is_symlink() or not batch.is_dir():
            continue
        parents = [batch / "8b"]
        if re.search(r"(?:^|_)8b(?:_|$)", batch.name, re.I):
            parents.append(batch)
        for parent in parents:
            if parent.is_symlink() or not parent.is_dir():
                continue
            for run in parent.iterdir():
                if (run.name in METHODS and run.is_dir() and not run.is_symlink()
                        and run.resolve() == run.absolute()):
                    runs.add(run)
    if not runs:
        raise FileNotFoundError(f"No ScienceWorld 8B method directories under {root / 'checkpoints'}; check the shared mount")

    def recent(run):
        stamps = [p.stat().st_mtime_ns for p in run.iterdir() if safe(p)]
        return max(stamps, default=0)

    ordered = sorted(runs, key=lambda p: ((p / "failed.json").is_file(), recent(p)), reverse=True)
    output.mkdir(parents=True, exist_ok=False)
    manifest = dict(utc=datetime.now(timezone.utc).isoformat(), root=str(root),
                    runs=[], files=[], errors=[], skipped=[], raw_bytes=0,
                    modified_training=False, read_model_weights=False)
    budget = 96 * 1024 * 1024

    def copy(source, limit, tail=False):
        if not safe(source):
            return
        try:
            with source.open("rb") as stream:
                before = source.stat()
                offset = max(0, before.st_size - limit) if tail else 0
                stream.seek(offset)
                data = stream.read(min(limit, before.st_size))
                after = source.stat()
            if manifest["raw_bytes"] + len(data) > budget:
                manifest["skipped"].append(dict(source=str(source), reason="96MiB total cap"))
                return
            relative = str(source.relative_to(root))
            suffix = ".tail.gz" if tail else ".gz"
            target = output / "files" / (relative + suffix)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(gzip.compress(data, mtime=0))
            manifest["files"].append(dict(source=str(source), returned=str(target.relative_to(output)),
                source_bytes=before.st_size, offset=offset, copied_bytes=len(data),
                copied_sha256=hashlib.sha256(data).hexdigest(),
                changed_while_reading=(before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns)))
            manifest["raw_bytes"] += len(data)
        except OSError as exc:
            manifest["errors"].append(dict(source=str(source), error=str(exc)))

    for run in ordered[:max_runs]:
        manifest["runs"].append(dict(path=str(run), method=run.name,
            failed=(run / "failed.json").is_file(), completed=(run / "completed.json").is_file()))
        for name in METADATA:
            copy(run / name, 512 * 1024)
        # The opening configuration and the last traceback can both be useful.
        copy(run / "train.log", 128 * 1024)
        copy(run / "train.log", 4 * 1024 * 1024, tail=True)
        for parent in (run.parent, run.parent.parent):
            for name in ("scienceworld_preflight.json", "launch.log"):
                path = parent / name
                if not any(f["source"] == str(path) for f in manifest["files"]):
                    copy(path, 512 * 1024, tail=name.endswith(".log"))
    for run in ordered[max_runs:]:
        manifest["skipped"].append(dict(source=str(run), reason="max_runs cap"))
    launches = [p for p in (root / "analysis").glob("scienceworld*8b*launch*") if safe(p)]
    for path in sorted(launches, key=lambda p: p.stat().st_mtime_ns, reverse=True)[:8]:
        copy(path, 2 * 1024 * 1024, tail=True)
    for name in ("benchmark/scienceworld_matrix.py", "agent_system/environments/env_package/scienceworld/envs.py",
                 "agent_system/environments/env_package/scienceworld/projection.py"):
        copy(root / name, 256 * 1024)
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(f"[scienceworld-crash] {len(manifest['runs'])} runs, {len(manifest['files'])} files; saved {output}", flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    collect(args.root, args.output)


if __name__ == "__main__":
    main()
