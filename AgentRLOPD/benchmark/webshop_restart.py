"""Stop local 8B WebShop jobs and remove their artifacts before a fresh run.

Run in the original dedicated Linux training allocation. This cannot stop a
different container or scheduler allocation. No GPU worker is killed by name.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
RUN = re.compile(r"webshop_(?:1k|all)_8b_[A-Za-z0-9_]+")
METHOD_RUN = re.compile(r"(?:grpo|gigpo|rlsd|sdar|stepopsd|agentopsd|esopd)_webshop_8b_s\d+_full_script")


def cleanup_paths(root):
    paths = set()
    for folder in (root / "checkpoints", root / "analysis"):
        if folder.is_symlink():
            raise RuntimeError(f"Refusing cleanup through a symlink: {folder}")
        if not folder.exists():
            continue
        for path in folder.iterdir():
            name = path.name
            if folder.name == "checkpoints":
                if RUN.fullmatch(name):
                    paths.add(path)
                elif path.is_dir() and not path.is_symlink() and name.startswith("webshop_comparison"):
                    paths.update(p for p in path.iterdir() if METHOD_RUN.fullmatch(p.name))
            elif (name.startswith("webshop_model_probe_8b") or
                  re.fullmatch(r"webshop_(?:1k|all)_8b_[A-Za-z0-9_]+_launch\.(?:txt|log)", name)):
                paths.add(path)
    return sorted(paths)


def processes():
    records = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            # Split after comm, which can contain whitespace and parentheses.
            fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
            args = (entry / "cmdline").read_bytes().decode(errors="replace").split("\0")
            records[int(entry.name)] = {"ppid": int(fields[1]), "start": fields[19],
                                       "state": fields[0], "args": [a for a in args if a],
                                       "cwd": os.readlink(entry / "cwd")}
        except (OSError, ValueError, IndexError):
            continue
    return records


def is_8b_job(record, root):
    args = record["args"]
    text = " ".join(args)
    scoped = record["cwd"] == str(root) or record["cwd"].startswith(str(root) + "/") or str(root) in text
    if not scoped:
        return False
    # Ignore grep/edit/git commands containing these strings.
    executable = Path(args[0]).name if args else ""
    if not (executable.startswith("python") or executable in {"bash", "sh"}):
        return False
    return ("examples/webshop_comparison/run_8b.sh" in text or
            ("benchmark.webshop_matrix" in text and re.search(r"--model[ =]+8b\b", text) is not None) or
            (("verl.trainer.main_" in text or "examples/webshop_comparison" in text) and
             (RUN.search(text) is not None or METHOD_RUN.search(text) is not None)) or
            ("benchmark.webshop_model_probe" in text and "Qwen3-8B" in text))


def descendants(targets, records, excluded):
    targets = set(targets)
    while True:
        children = {pid for pid, rec in records.items() if rec["ppid"] in targets and pid not in excluded}
        if children <= targets:
            return targets
        targets |= children


def terminate(targets, records):
    if not targets:
        return
    def send(pid, sig):
        live = processes().get(pid)
        if live and live["start"] == records[pid]["start"] and live["state"] != "Z":
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass

    for pid in sorted(targets):
        send(pid, signal.SIGTERM)
    deadline = time.monotonic() + 20
    while targets and time.monotonic() < deadline:
        live = processes()
        targets = {pid for pid in targets if pid in live and live[pid]["start"] == records[pid]["start"] and live[pid]["state"] != "Z"}
        if targets:
            time.sleep(0.5)
    for pid in targets:
        send(pid, signal.SIGKILL)


def stop_8b_jobs(root, execute):
    records = processes()
    ancestors = {os.getpid()}
    current = os.getpid()
    while current in records and records[current]["ppid"] > 0:
        current = records[current]["ppid"]
        ancestors.add(current)
    targets = {pid for pid, rec in records.items() if pid not in ancestors and is_8b_job(rec, root)}
    foreign = [pid for pid, rec in records.items() if pid not in ancestors and pid not in targets and
               ("verl.trainer.main_" in " ".join(rec["args"]) or
                ("benchmark.webshop_matrix" in " ".join(rec["args"]) and "--model" in rec["args"])) and
               rec["args"] and Path(rec["args"][0]).name.startswith("python")]
    if foreign:
        raise RuntimeError(f"Other training drivers are active (PIDs {foreign}); use the dedicated old 8B allocation")
    # Identify only native Ray roots started in this repo. Descendants include
    # actor workers and agents. Do not import ray.scripts / Click or use `ray stop`:
    # that CLI fails during Sentinel deepcopy in the user's existing environment.
    ray_roots = {pid for pid, rec in records.items() if pid not in ancestors and rec["args"] and
                 Path(rec["args"][0]).name in {"raylet", "gcs_server"} and "/ray/" in rec["args"][0] and
                 (rec["cwd"] == str(root) or rec["cwd"].startswith(str(root) + "/"))}
    targets = descendants(targets, records, ancestors)
    ray_targets = descendants(ray_roots, records, ancestors)
    print(f"[restart] old local 8B process PIDs: {sorted(targets)}", flush=True)
    print(f"[restart] repository-local Ray process PIDs: {sorted(ray_targets)}", flush=True)
    if execute:
        # Stop launchers first so they cannot launch the next comparison method.
        terminate(targets, records)
        terminate(ray_targets - targets, records)


def require_idle_gpus():
    devices = os.environ.get("WEBSHOP_GPU_DEVICES", "0,1,2,3,4,5,6,7")
    if len(devices.split(",")) != 8 or len(set(devices.split(","))) != 8:
        raise RuntimeError("Fresh comparison requires eight distinct GPU identifiers")
    deadline = time.monotonic() + 30
    while True:
        result = subprocess.run(["nvidia-smi", "-i", devices, "--query-gpu=index,memory.used",
                                 "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True)
        rows = result.stdout.strip().splitlines()
        if len(rows) == 8 and all(int(row.split(",")[-1]) <= 1024 for row in rows):
            return
        if time.monotonic() >= deadline:
            raise RuntimeError("GPUs are still occupied; no data deleted or new run started. " + result.stdout.strip())
        time.sleep(1)


def remove_old_artifacts(root):
    for path in cleanup_paths(root):
        print(f"[restart] deleting: {path}", flush=True)
        if path.is_symlink() or path.is_file():
            path.unlink()
        else:
            shutil.rmtree(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="stop old local jobs and DELETE scoped 8B artifacts")
    args = parser.parse_args()
    if not Path("/proc/self/stat").exists():
        raise RuntimeError("Run this script in the original Linux 8B training allocation")
    paths = cleanup_paths(ROOT)
    for path in paths:
        print(f"[restart] delete: {path}", flush=True)
    stop_8b_jobs(ROOT, args.execute)
    if not args.execute:
        print("[restart] plan only; no processes stopped or files deleted")
        return
    require_idle_gpus()
    # Discover once more after old launchers stop, in case a method created data.
    remove_old_artifacts(ROOT)
    print("[restart] old 8B artifacts removed; ready for fresh training", flush=True)


if __name__ == "__main__":
    main()
