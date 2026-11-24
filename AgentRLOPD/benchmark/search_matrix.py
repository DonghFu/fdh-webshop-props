"""Shared Search-QA paper recipes for Qwen3-1.7B/4B/8B.

Keep the previously working topology: GPUs 0-3 train; 4-7 shard GPU FAISS.
One owned retriever serves the sequential methods. Never stop unrelated jobs,
invoke Git/Ray CLI, install dependencies, or delete existing checkpoints.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from types import SimpleNamespace

from benchmark.search_webshop_full import full_training_command, stream_training
from benchmark.search_webshop_smoke import (METHODS as BASE_METHODS, ROOT, RETRIEVER_GPU_DEVICES,
    available_port, model_path, preflight, retriever_command, search_paths, wait_for_retriever)

METHODS = (*BASE_METHODS, "esopd")
MODEL_SIZES = ("1.7b", "4b", "8b")


def model_tag(size):
    return "1p7b" if size == "1.7b" else size


def output_directory(root, size, method, seed):
    return root / f"{method}_search_{model_tag(size)}_s{seed}_full_paper"


def esopd_base_command(size, output):
    """Keep the previously selected FKL Route v2; share the Search run envelope."""
    from es_opd.launch import make_overrides
    args = SimpleNamespace(env="search", preset="fkl_route_v2", seed=0,
        model=str(model_path(size)), name=output.name, smoke=False, v2=False,
        resume=False, fork_from=None)
    overrides = make_overrides(args, [])
    overrides.extend([
        "algorithm.es_opd.reuse_distribution_forward=True",
        "algorithm.es_opd.policy_global_token_mean=True",
        "algorithm.es_opd.forward_micro_batch_size=1",
        "trainer.project_name=search_comparison",
        f"trainer.default_local_dir={output}",
        "actor_rollout_ref.rollout.name=vllm",
    ])
    # make_overrides already declares some of these keys. Use a single canonical
    # key/value, preserving Hydra add semantics from the original declaration.
    values = {}
    for item in overrides:
        key, value = item.split("=", 1)
        canonical = key.lstrip("+")
        previous = values.get(canonical, (key, None))[0]
        values[canonical] = (previous, value)
    return [sys.executable, "-m", "verl.trainer.main_es_opd",
            *[key + "=" + value for key, value in values.values()]]


def paper_training_command(size, method, output, search_url, steps=150, seed=0, episode_metrics=False):
    if size not in MODEL_SIZES or method not in METHODS or steps < 1:
        raise ValueError((size, method, steps))
    _, data, _ = search_paths()
    original = (esopd_base_command(size, output) if method == "esopd" else
                full_training_command("search", size, method, output,
                                      data / "train.parquet", data / "test.parquet", search_url))
    options = dict(arg.split("=", 1) for arg in original[3:])
    # SDAR Table 3, AgentOPSD Tables 3-4, and original Search Qwen3 recipes.
    # GiGPO preserves its published Search example's 256x5 budget and KL .001.
    options.update({
        "data.train_batch_size": "256" if method == "gigpo" else "128",
        "data.val_batch_size": "512",
        "data.max_prompt_length": "4096", "data.max_response_length": "512",
        "env.rollout.n": "5" if method == "gigpo" else "8",
        "env.max_steps": "4", "env.history_length": "4", "env.seed": str(seed),
        "actor_rollout_ref.actor.optim.lr": "1e-6",
        "actor_rollout_ref.actor.optim.lr_warmup_steps_ratio": "0.1",
        "actor_rollout_ref.actor.ppo_mini_batch_size": "512" if method == "gigpo" else "256",
        "actor_rollout_ref.actor.use_kl_loss": "True",
        "actor_rollout_ref.actor.kl_loss_coef": "0.001" if method == "gigpo" else "0.01",
        "actor_rollout_ref.actor.entropy_coeff": "0" if method == "gigpo" else "0.001",
        "actor_rollout_ref.actor.clip_ratio": "0.2",
        "actor_rollout_ref.actor.clip_ratio_low": "0.2",
        "actor_rollout_ref.actor.clip_ratio_high": "0.24" if method == "agentopsd" else "0.2",
        "actor_rollout_ref.rollout.temperature": "1.0",
        "actor_rollout_ref.rollout.val_kwargs.temperature": "0.4",
        "actor_rollout_ref.rollout.val_kwargs.do_sample": "True",
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu": "1",
        "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu": "1",
        "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu": "1",
        "actor_rollout_ref.rollout.tensor_model_parallel_size": "2",
        "actor_rollout_ref.rollout.gpu_memory_utilization": "0.4",
        "actor_rollout_ref.rollout.enforce_eager": "True",
        "actor_rollout_ref.rollout.free_cache_engine": "True",
        "+env.search.max_workers": "8",
        "trainer.n_gpus_per_node": "4", "trainer.nnodes": "1",
        "trainer.total_training_steps": str(steps), "trainer.total_epochs": str(steps),
        "trainer.test_freq": str(steps), "trainer.val_before_train": "True",
        "+trainer.log_progress": "True",
        "trainer.save_freq": "10", "trainer.max_actor_ckpt_to_keep": "2",
        "++actor_rollout_ref.actor.checkpoint.serial_rank_saves": "True",
        "trainer.experiment_name": output.name,
    })
    if method == "agentopsd":
        options.update({
            "+algorithm.opsd.granularity": "turn", "+algorithm.opsd.belief_mult": "True",
            "+algorithm.opsd.signed": "True", "+algorithm.opsd.mult_lambda": "0.5",
            "+algorithm.opsd.mult_band": "0.2", "+algorithm.opsd.belief_decay_gamma": "0.95",
            "+algorithm.opsd.warmdown_steps": "-1",
        })
    if episode_metrics:
        options["+trainer.report_episode_metrics"] = "True"
    if method == "esopd":
        options.update({"data.train_files": str(data / "train.parquet"),
                        "data.val_files": str(data / "test.parquet"),
                        "env.search.search_url": search_url or "http://127.0.0.1:8000/retrieve"})
        # ES base already contains these without '+'; do not duplicate them.
        for key in list(options):
            if key.startswith("+") and key.lstrip("+") in options:
                options[key.lstrip("+")] = options.pop(key)
    # RLSD's Search skill adaptation retains SDAR's public warmdown=100.
    # The original multimodal RLSD paper's 50-step setting is a different task.
    return original[:3] + [f"{key}={value}" for key, value in options.items()]


def resolve(command):
    from hydra import compose, initialize_config_dir
    with initialize_config_dir(config_dir=str(ROOT / "verl/trainer/config"), version_base=None):
        config = compose(config_name="es_opd" if command[2].endswith("main_es_opd") else "ppo_trainer",
                         overrides=command[3:])
    if command[2].endswith("main_es_opd"):
        from es_opd.validation import validate_config
        validate_config(config)
    return config


def check_idle_allocation():
    result = subprocess.run(["nvidia-smi", "-i", "0,1,2,3,4,5,6,7",
        "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True)
    rows = result.stdout.strip().splitlines()
    if len(rows) != 8 or any(int(row.split(",")[-1]) > 1024 for row in rows):
        raise RuntimeError("Use an idle eight-GPU allocation; no existing jobs were stopped. " + result.stdout.strip())


def dataset_profile(processed):
    from collections import Counter
    import pyarrow.parquet as pq
    profiles = {}
    for split in ("train", "test"):
        path = processed / f"{split}.parquet"
        file = pq.ParquetFile(path)
        sources = Counter()
        if "data_source" in file.schema_arrow.names:
            for batch in file.iter_batches(columns=["data_source"]):
                sources.update(str(item) for item in batch.column(0).to_pylist())
        profiles[split] = {"path": str(path), "rows": file.metadata.num_rows,
                           "data_sources": dict(sources), "columns": file.schema_arrow.names}
    return profiles


def run(args):
    from omegaconf import OmegaConf
    output_root = args.output_root.resolve()
    commands = [(method, output_directory(output_root, args.model, method, args.seed))
                for method in args.methods]
    # Validate all configs first; --dry-run never loads models or launches services.
    for method, output in commands:
        command = paper_training_command(args.model, method, output, "http://127.0.0.1:8000/retrieve", args.steps, args.seed,
                                         getattr(args, "episode_metrics", False))
        resolve(command)
        if args.dry_run:
            print(shlex.join(command), flush=True)
        elif output.exists() and any(output.iterdir()):
            raise FileExistsError(f"Nonempty run: {output}; use a new --output-root")
    if args.dry_run:
        return
    for method in args.methods:
        preflight("search", args.model, "sdar" if method == "esopd" else method)
    check_idle_allocation()
    data_root, processed, e5 = search_paths()
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "dataset_profile.json").write_text(json.dumps(dataset_profile(processed), indent=2) + "\n")
    port = available_port()
    retriever_log = output_root / "retriever.log"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=RETRIEVER_GPU_DEVICES,
               NO_PROXY="127.0.0.1,localhost", no_proxy="127.0.0.1,localhost")
    retriever_args = retriever_command(data_root, e5, port)
    revision = os.environ.get("SEARCH_CODE_REVISION", "").strip()
    if not revision:
        stamp = ROOT / ".search_code_revision"
        revision = stamp.read_text().strip() if stamp.is_file() else None
    with retriever_log.open("w") as log:
        retriever = subprocess.Popen(retriever_args, cwd=ROOT, env=env,
                                     stdout=log, stderr=subprocess.STDOUT)
        try:
            search_url = wait_for_retriever(retriever, port, retriever_log)
            for method, output in commands:
                if retriever.poll() is not None:
                    raise RuntimeError(f"Retriever exited {retriever.returncode}; see {retriever_log}")
                command = paper_training_command(args.model, method, output, search_url, args.steps, args.seed,
                                                 getattr(args, "episode_metrics", False))
                config = resolve(command)
                output.mkdir(parents=True)
                OmegaConf.save(config, output / "resolved.yaml", resolve=True)
                if method == "esopd":
                    OmegaConf.save(config, output / "es_opd_resolved.yaml", resolve=True)
                script = "#!/usr/bin/env bash\nset -eo pipefail\ncd " + shlex.quote(str(ROOT)) + "\n"
                script += "export CUDA_VISIBLE_DEVICES=0,1,2,3\nexport NO_PROXY=127.0.0.1,localhost\nexport no_proxy=$NO_PROXY\n"
                script += "export PYTHONPATH=" + shlex.quote(str(ROOT)) + '"${PYTHONPATH:+:$PYTHONPATH}"\n'
                script += shlex.join(command) + "\n"
                (output / "launch.sh").write_text(script)
                metadata = {"model": args.model, "method": method, "steps": args.steps, "seed": args.seed,
                    "command": command, "git_commit": revision, "recipe": "paper_search_20261013",
                    "training_gpus": "0,1,2,3", "retriever_gpus": RETRIEVER_GPU_DEVICES,
                    "retriever_command": retriever_args, "retriever_log": str(retriever_log),
                    "processed_dataset": str(processed), "time_utc": datetime.now(timezone.utc).isoformat(),
                    "launcher_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
                if method == "esopd":
                    metadata["esopd_preset"] = "fkl_route_v2"
                (output / "launch.json").write_text(json.dumps(metadata, indent=2) + "\n")
                print(f"[search] {args.model}/{method}; log={output / 'train.log'}", flush=True)
                try:
                    stream_training(command, output)
                except BaseException as exc:
                    (output / "failed.json").write_text(json.dumps({"error": str(exc)}) + "\n")
                    raise
                (output / "completed.json").write_text(json.dumps({**metadata, "status": "completed"}, indent=2) + "\n")
        finally:
            if retriever.poll() is None:
                retriever.terminate()
                try:
                    retriever.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    retriever.kill()
                    retriever.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=lambda value: value.replace("1p7b", "1.7b"), choices=MODEL_SIZES)
    parser.add_argument("--methods", nargs="+", choices=METHODS)
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--episode-metrics", action="store_true", help="Also report outcomes once per trajectory; legacy metric keys remain")
    args = parser.parse_args()
    # Keep the historical six-method default for 4B/8B and the requested
    # seven-method default for 1.7B. Explicit --methods works identically.
    args.methods = args.methods if args.methods is not None else list(METHODS if args.model == "1.7b" else BASE_METHODS)
    if args.steps < 1 or len(args.methods) != len(set(args.methods)):
        parser.error("steps must be positive; methods must be distinct")
    run(args)


if __name__ == "__main__":
    main()
