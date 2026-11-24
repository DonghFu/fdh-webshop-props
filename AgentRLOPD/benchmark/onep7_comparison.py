"""Qwen3-1.7B ALFWorld launcher and compatibility entry for shared Search runs.

Full 150-update runs; ALFWorld uses eight training GPUs, Search uses four
training GPUs and an owned four-GPU FAISS retriever. No installation/Git/stop
commands, no deletion and no weight sharing between methods.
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

from benchmark import alfworld_matrix
from benchmark import search_matrix
from benchmark.search_matrix import check_idle_allocation, dataset_profile, paper_training_command
from benchmark.search_webshop_smoke import (ROOT, RETRIEVER_GPU_DEVICES, available_port,
    model_path, preflight as search_preflight, retriever_command, search_paths, wait_for_retriever)

METHODS = ("grpo", "gigpo", "rlsd", "sdar", "stepopsd", "agentopsd", "esopd")


def replace_options(original, updates):
    """Preserve each original Hydra key's add/replace semantics; avoid duplicates."""
    values, keys = [], set()
    for arg in original:
        key, sep, value = arg.partition("=")
        if not sep:
            raise ValueError(arg)
        canonical = key.lstrip("+")
        if canonical in keys:
            raise ValueError(f"Duplicate Hydra key: {canonical}")
        keys.add(canonical)
        values.append(key + "=" + (json.dumps(updates[canonical], separators=(",", ":"))
                                   if canonical in updates else value))
    values.extend("++" + key + "=" + json.dumps(value, separators=(",", ":"))
                  for key, value in updates.items() if key not in keys)
    return values


def build_command(task, method, output, seed=0, steps=150, search_url=None, episode_metrics=False):
    if task not in {"alfworld", "search"} or method not in METHODS or steps < 1:
        raise ValueError((task, method, steps))
    output = Path(output)
    if task == "search":
        command = paper_training_command("1.7b", method, output, search_url, steps, seed, episode_metrics)
        return [command[0], "-u", *command[1:]]
    if method == "esopd":
        from es_opd.launch import make_overrides
        args = SimpleNamespace(env=task, preset="fkl_route_v2", seed=seed, model=str(model_path("1.7b")),
                               name=output.name, smoke=False, v2=task == "alfworld", resume=False, fork_from=None)
        original = make_overrides(args, [])
        entry = "verl.trainer.main_es_opd"
    else:
        _, original_command = alfworld_matrix.build_command(method, "1.7b", "full", seed)
        entry, original = original_command[2], original_command[3:]
    updates = {
        "actor_rollout_ref.model.path": str(model_path("1.7b")),
        "data.apply_chat_template_kwargs.enable_thinking": False,
        "actor_rollout_ref.rollout.name": "vllm",
        "actor_rollout_ref.rollout.tensor_model_parallel_size": 2,
        "actor_rollout_ref.rollout.enforce_eager": True,
        "actor_rollout_ref.rollout.free_cache_engine": True,
        "actor_rollout_ref.rollout.enable_chunked_prefill": False,
        "actor_rollout_ref.actor.checkpoint.serial_rank_saves": True,
        "trainer.logger": ["console"], "trainer.default_local_dir": str(output),
        "trainer.project_name": f"{task}_1p7b_comparison", "trainer.experiment_name": output.name,
        "trainer.total_training_steps": steps, "trainer.total_epochs": steps,
        "trainer.resume_mode": "disable", "trainer.save_freq": 10,
        "trainer.max_actor_ckpt_to_keep": 2, "trainer.report_episode_metrics": True,
        "trainer.log_progress": True,
    }
    if task == "alfworld":
        directory = ROOT / "data/alfworld_comparison/full"
        updates.update({
            "data.train_files": str(directory / "train.parquet"),
            "data.val_files": str(directory / "test.parquet"),
            "data.train_batch_size": 16, "data.val_batch_size": 128,
            "data.max_prompt_length": 2048, "data.max_response_length": 512,
            "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu": 4,
            "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu": 8,
            "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu": 8,
            "actor_rollout_ref.rollout.gpu_memory_utilization": .5,
            "actor_rollout_ref.rollout.val_kwargs.do_sample": False,
            "actor_rollout_ref.rollout.val_kwargs.n": 1,
            "env.alfworld.fixed_eval": True, "env.alfworld.eval_panel_seed": 1000,
            "env.rollout.n": 8, "env.seed": seed, "env.max_steps": 50,
            "trainer.n_gpus_per_node": 8, "trainer.test_freq": 5,
        })
    if method == "esopd":
        updates.update({"algorithm.es_opd.reuse_distribution_forward": True,
                        "algorithm.es_opd.policy_global_token_mean": True,
                        "algorithm.es_opd.forward_micro_batch_size": 4 if task == "alfworld" else 1})
    if method == "agentopsd":
        updates["algorithm.opsd.group_prior_source"] = "episode_success"
    return [sys.executable, "-u", "-m", entry, *replace_options(original, updates)]


def resolve(command):
    from hydra import compose, initialize_config_dir
    with initialize_config_dir(config_dir=str(ROOT / "verl/trainer/config"), version_base=None):
        config = compose(config_name="es_opd" if command[3].endswith("main_es_opd") else "ppo_trainer",
                         overrides=command[4:])
    if command[3].endswith("main_es_opd"):
        from es_opd.validation import validate_config
        validate_config(config)
    return config


def stream_training(command, output, task):
    environment = dict(os.environ, PYTHONUNBUFFERED="1", CUDA_VISIBLE_DEVICES=(
        "0,1,2,3,4,5,6,7" if task == "alfworld" else "0,1,2,3"),
        NO_PROXY="127.0.0.1,localhost", no_proxy="127.0.0.1,localhost")
    environment["PYTHONPATH"] = str(ROOT) + (os.pathsep + environment["PYTHONPATH"] if environment.get("PYTHONPATH") else "")
    with (output / "train.log").open("w") as log:
        child = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True, bufsize=1)
        try:
            for line in child.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            status = child.wait()
        except BaseException:
            child.terminate()
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
            raise
        finally:
            child.stdout.close()
    if status:
        raise RuntimeError(f"Training exited {status}; see {output / 'train.log'}")


def preflight(task, methods):
    if os.getenv("CONDA_DEFAULT_ENV") != "verl-agent":
        raise RuntimeError("Use the existing verl-agent image for both tasks")
    if task == "alfworld":
        alfworld_matrix.preflight(["sdar"], ["1.7b"])
        if not list(model_path("1.7b").glob("*.safetensors")) and not list(model_path("1.7b").glob("*.bin")):
            raise FileNotFoundError("Qwen3-1.7B model weights are missing")
    else:
        search_preflight("search", "1.7b", "sdar")
    if any(m in methods for m in ("rlsd", "sdar", "agentopsd", "esopd")):
        if not (ROOT / "skills" / task).is_dir():
            raise FileNotFoundError(f"Missing skills/{task}")
    check_idle_allocation()


def run(args):
    if args.task == "search":
        return search_matrix.run(SimpleNamespace(model="1.7b", methods=args.methods,
            output_root=args.output_root, steps=args.steps, seed=args.seed, dry_run=args.dry_run,
            episode_metrics=getattr(args, "episode_metrics", False)))
    from omegaconf import OmegaConf
    output_root = args.output_root.resolve()
    folders = [(m, output_root / f"{m}_{args.task}_1p7b_s{args.seed}_full") for m in args.methods]
    for method, folder in folders:
        command = build_command(args.task, method, folder, args.seed, args.steps)
        resolve(command)
        if args.dry_run:
            print(shlex.join(command), flush=True)
        elif folder.exists() and any(folder.iterdir()):
            raise FileExistsError(f"Nonempty run: {folder}; use a new --output-root or omit an already completed method")
    if args.dry_run:
        return
    preflight(args.task, args.methods)
    output_root.mkdir(parents=True, exist_ok=True)
    if args.task == "alfworld":
        alfworld_matrix.prepare_data("full")
    else:
        (output_root / "dataset_profile.json").write_text(json.dumps(dataset_profile(search_paths()[1]), indent=2) + "\n")
    revision_path = ROOT / ".comparison_code_revision"
    revision = revision_path.read_text().strip() if revision_path.is_file() else None
    retriever, retriever_log, search_url = None, None, None
    try:
        if args.task == "search":
            data_root, _, e5 = search_paths()
            port = available_port()
            retriever_log = (output_root / "retriever.log").open("w")
            retriever = subprocess.Popen(retriever_command(data_root, e5, port), cwd=ROOT,
                env=dict(os.environ, CUDA_VISIBLE_DEVICES=RETRIEVER_GPU_DEVICES,
                         NO_PROXY="127.0.0.1,localhost", no_proxy="127.0.0.1,localhost"),
                stdout=retriever_log, stderr=subprocess.STDOUT)
            search_url = wait_for_retriever(retriever, port, output_root / "retriever.log")
        for method, folder in folders:
            if retriever is not None and retriever.poll() is not None:
                raise RuntimeError("Owned retriever exited; see retriever.log")
            command = build_command(args.task, method, folder, args.seed, args.steps, search_url)
            config = resolve(command)
            folder.mkdir(parents=True, exist_ok=False)
            OmegaConf.save(config, folder / "resolved.yaml", resolve=True)
            if method == "esopd":
                OmegaConf.save(config, folder / "es_opd_resolved.yaml", resolve=True)
            gpu_ids = "0,1,2,3,4,5,6,7" if args.task == "alfworld" else "0,1,2,3"
            script = "#!/usr/bin/env bash\nset -eo pipefail\ncd " + shlex.quote(str(ROOT)) + "\n"
            script += "export CUDA_VISIBLE_DEVICES=" + gpu_ids + "\nexport PYTHONUNBUFFERED=1\n"
            script += "export PYTHONPATH=" + shlex.quote(str(ROOT)) + '\"${PYTHONPATH:+:$PYTHONPATH}\"\n'
            script += shlex.join(command) + "\n"
            (folder / "launch.sh").write_text(script)
            metadata = {"task": args.task, "model": "1.7b", "method": method, "steps": args.steps,
                "seed": args.seed, "command": command, "git_commit": revision,
                "recipe": "onep7_comparison_20261016", "training_gpus": gpu_ids,
                "retriever_gpus": RETRIEVER_GPU_DEVICES if args.task == "search" else None,
                "episode_metrics": True, "agentopsd_prior": "episode_success" if method == "agentopsd" else None,
                "esopd_preset": "fkl_route_v2" if method == "esopd" else None,
                "launcher_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "time_utc": datetime.now(timezone.utc).isoformat()}
            (folder / "launch.json").write_text(json.dumps(metadata, indent=2) + "\n")
            print(f"[1.7B] START {args.task}/{method}; log={folder / 'train.log'}", flush=True)
            try:
                stream_training(command, folder, args.task)
                if args.task == "alfworld" and not (folder / "eval_panel.json").is_file():
                    raise RuntimeError("Training exited without a fixed ALFWorld evaluation panel")
            except BaseException as exc:
                (folder / "failed.json").write_text(json.dumps({"error": str(exc)}) + "\n")
                raise
            (folder / "completed.json").write_text(json.dumps({**metadata, "status": "completed"}, indent=2) + "\n")
    finally:
        if retriever is not None and retriever.poll() is None:
            retriever.terminate()
            try:
                retriever.wait(timeout=10)
            except subprocess.TimeoutExpired:
                retriever.kill()
                retriever.wait()
        if retriever_log is not None:
            retriever_log.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("alfworld", "search"), required=True)
    parser.add_argument("--methods", choices=METHODS, nargs="+", default=list(METHODS))
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--episode-metrics", action="store_true", help="Search: opt in to the same additional per-trajectory metrics as 4B/8B")
    args = parser.parse_args()
    if args.steps < 1 or len(args.methods) != len(set(args.methods)):
        parser.error("Require positive steps and distinct methods")
    run(args)


if __name__ == "__main__":
    main()
