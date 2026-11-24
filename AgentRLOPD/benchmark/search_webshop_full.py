"""Run one full Search-QA or WebShop comparison using example-derived recipes."""

import argparse
from datetime import datetime, timezone
import json
import os
import shlex
import subprocess

from benchmark.search_webshop_smoke import (
    METHODS, ROOT, WEBSHOP_DATA, available_port,
    RETRIEVER_GPU_DEVICES, preflight, require_file, retriever_command, search_paths, wait_for_retriever,
)
from benchmark.search_webshop_example_recipe import example_training_command


OUTPUT_ROOTS = {
    "search": ROOT / "checkpoints" / "search_comparison",
    "webshop": ROOT / "checkpoints" / "webshop_comparison",
}


def full_training_command(task, size, method, output_dir, train_file, test_file, search_url=None):
    return example_training_command(task, size, method, output_dir, train_file,
                                    test_file, search_url=search_url)


def prepare_webshop_data(output_dir):
    from datasets import Dataset

    data_dir = output_dir / "data"
    data_dir.mkdir(parents=True)
    for split, count in (("train", 16), ("test", 128)):
        rows = [{"data_source": "text", "prompt": [{"role": "user", "content": ""}],
                 "ability": "agent", "extra_info": {"split": split, "index": index}}
                for index in range(count)]
        Dataset.from_list(rows).to_parquet(str(data_dir / f"{split}.parquet"))
    return data_dir


def stream_training(command, output_dir):
    environment = os.environ.copy()
    # Parent bufsize=1 does not unbuffer the child's Python stdout.
    environment["PYTHONUNBUFFERED"] = "1"
    environment["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"
    environment["NO_PROXY"] = "127.0.0.1,localhost"
    environment["no_proxy"] = environment["NO_PROXY"]
    environment["PYTHONPATH"] = str(ROOT) + (":" + environment["PYTHONPATH"] if environment.get("PYTHONPATH") else "")
    log_path = output_dir / "train.log"
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=ROOT, env=environment,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, bufsize=1)
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            status = process.wait()
        except BaseException:
            process.terminate()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            raise
        finally:
            process.stdout.close()
    if status:
        raise RuntimeError(f"Training exited {status}; see {log_path}")


def run(task, size, method, dry_run=False):
    if task not in {"search", "webshop"} or size not in {"4b", "8b"} or method not in METHODS:
        raise ValueError((task, size, method))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = OUTPUT_ROOTS[task] / f"{method}_{task}_{size}_s0_full_{stamp}_{os.getpid()}"
    if dry_run:
        data_dir = search_paths()[1] if task == "search" else output_dir / "data"
        command = full_training_command(task, size, method, output_dir,
                                        data_dir / "train.parquet", data_dir / "test.parquet")
        print(shlex.join(command))
        return

    preflight(task, size, method)
    if task == "webshop":
        for filename in ("items_shuffle.json", "items_ins_v2.json"):
            require_file(WEBSHOP_DATA / filename)
    output_dir.mkdir(parents=True)
    retriever = None
    try:
        if task == "search":
            data_root, data_dir, retriever_model = search_paths()
            port = available_port()
            retriever_log = output_dir / "retriever.log"
            environment = os.environ.copy()
            environment["CUDA_VISIBLE_DEVICES"] = RETRIEVER_GPU_DEVICES
            environment["NO_PROXY"] = "127.0.0.1,localhost"
            environment["no_proxy"] = environment["NO_PROXY"]
            with retriever_log.open("w", encoding="utf-8") as log:
                retriever = subprocess.Popen(
                    retriever_command(data_root, retriever_model, port),
                    cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT)
                search_url = wait_for_retriever(retriever, port, retriever_log)
        else:
            data_dir = prepare_webshop_data(output_dir)
            search_url = None

        command = full_training_command(task, size, method, output_dir,
                                        data_dir / "train.parquet", data_dir / "test.parquet", search_url)
        print("Training command:", shlex.join(command), flush=True)
        stream_training(command, output_dir)
        (output_dir / "completed.json").write_text(
            json.dumps({"method": method, "task": task, "model": size,
                        "stage": "full", "status": "completed"}, indent=2) + "\n")
        print(f"FULL RUN FINISHED: {method}/{task}/{size}; log: {output_dir / 'train.log'}", flush=True)
    finally:
        if retriever is not None and retriever.poll() is None:
            retriever.terminate()
            try:
                retriever.wait(timeout=10)
            except subprocess.TimeoutExpired:
                retriever.kill()
                retriever.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=("search", "webshop"))
    parser.add_argument("--model", required=True, choices=("4b", "8b"))
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    run(args.task, args.model, args.method, args.dry_run)


if __name__ == "__main__":
    main()
