"""Read-only bounded collection, including failures BEFORE train.log exists.

Run on the developer machine with the shared repository mounted. No simulator,
CUDA, Torch, weight deserialization, package installs or process control.
"""
import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import re

METADATA = ("reference.json", "launch.json", "resolved.yaml", "es_opd_resolved.yaml", "exit.json",
            "failed.json", "completed.json", "latest_checkpointed_iteration.txt")
CODE = ("examples/webshop_comparison/run_remaining.sh", "benchmark/webshop_remaining.py",
        "benchmark/webshop_official_reference.py", "benchmark/webshop_data_manifest.py",
        "benchmark/webshop_java.py", "es_opd/core.py", "es_opd/trainer.py", "es_opd/validation.py",
        "verl/trainer/config/es_opd.yaml")


def collect(root, output, max_runs_per_model=2, max_launches=9, total_limit=96 * 1024**2):
    root, output = Path(root).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Use a fresh evidence directory: {output}")
    if not 1 <= max_runs_per_model <= 4 or not 1 <= max_launches <= 16 or total_limit < 1:
        raise ValueError("Invalid bounded collector limits")

    def safe(path):
        path = Path(path)
        return path.is_file() and not path.is_symlink() and path.resolve() == path.absolute() and path.is_relative_to(root)

    launches = [path for path in (root / "analysis").glob("webshop*esopd*launch*") if safe(path)]
    launches.sort(key=lambda p: p.stat().st_mtime_ns, reverse=True)
    groups = {"1p7b": [], "4b": [], "8b": []}
    for folder in (root / "checkpoints").glob("webshop_ref_*_esopd_*"):
        if folder.is_symlink() or not folder.is_dir() or folder.resolve() != folder.absolute():
            continue
        match = re.search(r"webshop_ref_(1p7b|1\.7b|4b|8b)_esopd_", folder.name)
        if match:
            groups[match[1].replace("1.7b", "1p7b")].append(folder)
    if not launches and not any(groups.values()):
        raise FileNotFoundError("No new WebShop ESOPD launch logs or cohorts found. "
                                "Check the shared mount and the actual output/log paths of the failed command.")
    output.mkdir(parents=True)
    manifest = dict(time_utc=datetime.now(timezone.utc).isoformat(), root=str(root),
                    runs=[], launch_logs=[], files=[], skipped=[], errors=[], raw_bytes=0,
                    modified_training=False, read_model_weights=False, used_gpu=False)
    copied = set()

    def save(source, limit, part="full"):
        if not safe(source) or (str(source), part) in copied:
            return
        copied.add((str(source), part))
        try:
            with source.open("rb") as stream:
                before = source.stat()
                offset = max(0, before.st_size - limit) if part == "tail" else 0
                stream.seek(offset)
                payload = stream.read(min(limit, before.st_size))
                after = source.stat()
            if manifest["raw_bytes"] + len(payload) > total_limit:
                manifest["skipped"].append(dict(source=str(source), reason="total byte cap"))
                return
            relative = str(source.relative_to(root))
            destination = output / "files" / (relative + (f".{part}.gz" if part != "full" else ".gz"))
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(gzip.compress(payload, mtime=0))
            manifest["raw_bytes"] += len(payload)
            manifest["files"].append(dict(source=str(source), returned=str(destination.relative_to(output)),
                offset=offset, source_bytes=before.st_size, copied_bytes=len(payload),
                truncated=offset > 0 or len(payload) < before.st_size,
                copied_sha256=hashlib.sha256(payload).hexdigest(),
                changed_while_reading=(before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns)))
        except OSError as exc:
            manifest["errors"].append(dict(source=str(source), error=str(exc)))

    for path in launches[:max_launches]:
        manifest["launch_logs"].append(str(path))
        save(path, 128 * 1024, "head")
        save(path, 4 * 1024**2, "tail")
    for path in launches[max_launches:]:
        manifest["skipped"].append(dict(source=str(path), reason="launch count cap"))
    for size, folders in groups.items():
        def recent(folder):
            stamps = [folder.stat().st_mtime_ns]
            for parent in (folder, folder / "esopd"):
                if parent.is_dir() and not parent.is_symlink():
                    stamps.extend(p.stat().st_mtime_ns for p in parent.iterdir() if safe(p))
            return max(stamps)
        folders.sort(key=recent, reverse=True)
        for folder in folders[:max_runs_per_model]:
            run = folder / "esopd"
            manifest["runs"].append(dict(model=size, cohort=str(folder), run=str(run),
                                         has_train_log=safe(run / "train.log")))
            for name in ("data_manifest.json", "completed.json"):
                save(folder / name, 4 * 1024**2)
            if run.is_dir() and not run.is_symlink():
                for name in METADATA:
                    save(run / name, 2 * 1024**2)
                save(run / "checkpoints/latest_checkpointed_iteration.txt", 128 * 1024)
                save(run / "train.log", 128 * 1024, "head")
                save(run / "train.log", 4 * 1024**2, "tail")
                # The isolated command can differ from the shared checkout.
                # Capture its actual ESOPD config/core and entry points only.
                for name in ("es_opd/core.py", "es_opd/validation.py", "es_opd/trainer.py",
                             "verl/trainer/config/es_opd.yaml", "verl/trainer/main_es_opd.py"):
                    save(run / "source" / name, 256 * 1024)
        for folder in folders[max_runs_per_model:]:
            manifest["skipped"].append(dict(source=str(folder), reason="per-model run cap"))
    for name in CODE:
        save(root / name, 512 * 1024)
    manifest["actual_log_file_count"] = sum(entry["source"].endswith((".txt", "train.log")) for entry in manifest["files"])
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(f"[webshop-esopd-crash] {len(manifest['runs'])} cohorts, "
          f"{len(manifest['launch_logs'])} launch logs, {len(manifest['files'])} files: {output}", flush=True)
    if manifest["errors"]:
        print(f"[webshop-esopd-crash] {len(manifest['errors'])} read errors; see manifest.json", flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    collect(args.root, args.output)


if __name__ == "__main__":
    main()
