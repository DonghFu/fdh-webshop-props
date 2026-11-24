"""Eight-GPU Qwen3 WebShop runs adapted from the checked-in method examples."""

import argparse
from datetime import datetime, timezone
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
from types import SimpleNamespace

from benchmark.search_webshop_example_recipe import _example_command, EXAMPLE_SCRIPTS
from benchmark.search_webshop_smoke import ROOT, WEBSHOP_DATA, model_path, require_file


METHODS = ("grpo", "gigpo", "rlsd", "sdar", "stepopsd", "agentopsd", "esopd")
OUTPUT_ROOT = ROOT / "checkpoints/webshop_comparison_1k"
AGENT_EXAMPLE = "examples/agentopsd_trainer/run_webshop_3b.sh"


def catalog_files(catalog):
    if catalog not in {"1k", "all"}:
        raise ValueError(f"Unknown WebShop catalog: {catalog}")
    suffix = "_1000" if catalog == "1k" else ""
    return [WEBSHOP_DATA / f"items_shuffle{suffix}.json",
            WEBSHOP_DATA / f"items_ins_v2{suffix}.json",
            WEBSHOP_DATA / "items_human_ins.json"]


def code_revision():
    """Read provenance supplied by the development machine; never run Git here."""
    revision = os.environ.get("WEBSHOP_CODE_REVISION", "").strip()
    if not revision:
        try:
            revision = (ROOT / ".webshop_code_revision").read_text(encoding="utf-8").strip()
        except OSError:
            return None
    if re.fullmatch(r"[0-9a-fA-F]{40}|[0-9a-fA-F]{64}", revision):
        return revision.lower()
    print("[provenance] Invalid development code revision; recording null", file=sys.stderr)
    return None


def source_for(method):
    if method == "esopd":
        return "examples/es_opd/run.sh"
    if method == "agentopsd":
        return AGENT_EXAMPLE
    return EXAMPLE_SCRIPTS["webshop"]["sdar" if method == "stepopsd" else method]


def build_command(size, method, output, seed=0, steps=150, resume=False, catalog="1k"):
    """Keep algorithm settings from the source; adapt resource/path/run settings."""
    output = Path(output)
    catalog_files(catalog)  # Reject invalid scales before composing any recipe.
    micro = 1 if size == "8b" else 4
    log_micro = 4 if size == "8b" else 8
    overrides = {
        "data.train_files": str(output / "data/train.parquet"),
        "data.val_files": str(output / "data/test.parquet"),
        "actor_rollout_ref.model.path": str(model_path(size)),
        "+data.apply_chat_template_kwargs.enable_thinking": False,
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu": micro,
        "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu": log_micro,
        "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu": log_micro,
        "actor_rollout_ref.rollout.name": "vllm",
        "actor_rollout_ref.rollout.tensor_model_parallel_size": 2,
        "actor_rollout_ref.rollout.gpu_memory_utilization": .45 if size == "8b" else .5,
        "actor_rollout_ref.rollout.enforce_eager": True,
        "actor_rollout_ref.rollout.free_cache_engine": True,
        "++actor_rollout_ref.actor.checkpoint.serial_rank_saves": True,
        "env.seed": seed,
        # SDAR's public WebShop example inherits use_small=True. A complete
        # training budget does not imply the million-product catalog.
        "env.webshop.use_small": catalog == "1k",
        "trainer.logger": ["console"],
        "trainer.project_name": "webshop_comparison",
        "trainer.experiment_name": output.name,
        "trainer.n_gpus_per_node": 8,
        "trainer.nnodes": 1,
        "trainer.total_epochs": steps,
        "trainer.total_training_steps": steps,
        "trainer.save_freq": 10,
        "trainer.test_freq": 5,
        "trainer.max_actor_ckpt_to_keep": 2,
        "trainer.ray_wait_register_center_timeout": 600,
        "trainer.resume_mode": "auto" if resume else "disable",
        "trainer.default_local_dir": str(output),
    }
    # Ray workers may attach to an existing local Ray server; pass the selected
    # JVM explicitly instead of relying on that server's startup environment.
    for key in ("JAVA_HOME", "JVM_PATH"):
        if os.environ.get(key):
            overrides[f"++ray_init.runtime_env.env_vars.{key}"] = os.environ[key]
    if method == "esopd":
        # Use the existing ESOPD example launcher configuration. --v2 itself is
        # ALFWorld-only; enable its environment-independent reductions explicitly.
        from es_opd.launch import make_overrides

        args = SimpleNamespace(env="webshop", preset="fkl_route_v2", seed=seed,
                               model=str(model_path(size)), name=output.name,
                               smoke=False, v2=False, resume=resume, fork_from=None)
        original = make_overrides(args, [])
        prefix = [sys.executable, "-u", "-m", "verl.trainer.main_es_opd"]
        overrides.update({
            "algorithm.es_opd.reuse_distribution_forward": True,
            "algorithm.es_opd.policy_global_token_mean": True,
            "algorithm.es_opd.forward_micro_batch_size": micro,
        })
        variables = {}
    else:
        _, variables, prefix, original = _example_command(
            "webshop", method, source_path=source_for(method))
        prefix.insert(1, "-u")
        if method == "stepopsd":
            prefix[-1] = "verl.trainer.main_step_opsd"
            original = [arg for arg in original if not arg.startswith("+algorithm.sdar.")]
            overrides.update({
                "+algorithm.step_opsd.mix_lambda": .2,
                "+algorithm.step_opsd.warmdown_steps": 50,
                "+algorithm.step_opsd.clip_eps": .2,
                "+algorithm.step_opsd.stale_refresh_steps": 10,
            })
        if method in {"rlsd", "sdar", "agentopsd"}:
            algorithm = "opsd" if method == "agentopsd" else method
            overrides[f"+algorithm.{algorithm}.skills_dir"] = str(ROOT / "skills/webshop")

    result, seen = [], set()
    for arg in original:
        key, sep, value = arg.partition("=")
        if not sep:
            raise ValueError(f"Unexpected example argument: {arg!r}")
        if key in overrides:
            value = json.dumps(overrides[key], ensure_ascii=False)
        else:
            value = re.sub(r"\$([A-Za-z_]\w*)", lambda m: variables[m.group(1)], value)
        result.append(f"{key}={value}")
        seen.add(key)
    result.extend(f"{key}={json.dumps(value, ensure_ascii=False)}"
                  for key, value in overrides.items() if key not in seen)
    return prefix + result


def resolve_config(command, method):
    from hydra import compose, initialize_config_dir

    with initialize_config_dir(config_dir=str(ROOT / "verl/trainer/config"), version_base=None):
        config = compose(config_name="es_opd" if method == "esopd" else "ppo_trainer",
                         overrides=command[4:])
    if method == "esopd":
        from es_opd.validation import validate_config
        validate_config(config)
    return config


def render_script(command, method):
    # The shell-only example settings below replace stale-process kills,
    # hard-coded proxies, placeholder WandB keys and unrelated conda activation.
    lines = ["#!/usr/bin/env bash", "set -eo pipefail",
             f"# Training options adapted from {source_for(method)}",
             f"cd {shlex.quote(str(ROOT))}",
             'export CUDA_VISIBLE_DEVICES="${WEBSHOP_GPU_DEVICES:-0,1,2,3,4,5,6,7}"',
             "export VLLM_ATTENTION_BACKEND=FLASH_ATTN",
             "export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1",
             "export TOKENIZERS_PARALLELISM=false DATASETS_MAX_WORKERS=1",
             'export _JAVA_OPTIONS="${_JAVA_OPTIONS:--XX:+UseSerialGC -Xss512k -Xmx1g}"',
             'export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}"',
             f'export PYTHONPATH={shlex.quote(str(ROOT))}"${{PYTHONPATH:+:$PYTHONPATH}}"']
    for key in ("JAVA_HOME", "JVM_PATH"):
        if os.environ.get(key):
            lines.append(f"export {key}={shlex.quote(os.environ[key])}")
    lines.append(shlex.join(command[:4]) + " " + chr(92))
    lines.extend("    " + shlex.quote(arg) + " " + chr(92) for arg in command[4:])
    lines.append('    "$@"')
    return "\n".join(lines) + "\n"


def preflight(size, method, catalog="1k"):
    import torch

    if torch.cuda.device_count() != 8:
        raise RuntimeError(f"Require 8 visible GPUs; found {torch.cuda.device_count()}")
    require_file(model_path(size) / "config.json")
    if not list(model_path(size).glob("*.safetensors")) and not list(model_path(size).glob("*.bin")):
        raise FileNotFoundError(f"No model weights: {model_path(size)}")
    for path in catalog_files(catalog):
        require_file(path)
    if importlib.util.find_spec("en_core_web_sm") is None:
        raise RuntimeError("WebShop reward requires spaCy en_core_web_sm in the training environment")
    # Preserve the author environment's num_products=None, hence indexes/.
    # Selecting the 1k product JSON does not silently change the search index.
    index = WEBSHOP_DATA.parent / "search_engine/indexes"
    if not index.is_dir() or not any(index.iterdir()):
        raise FileNotFoundError(f"Full-product Lucene index missing: {index}")
    for package in ("ray", "vllm", "flash_attn", "datasets", "gym", "pyserini"):
        module = importlib.import_module(package)
        print(f"[environment] {package}: {getattr(module, '__version__', 'installed')}", flush=True)
    from importlib.metadata import version
    print(f"[environment] pyserini version: {version('pyserini')}", flush=True)
    if method in {"rlsd", "sdar", "agentopsd", "esopd"}:
        require_file(ROOT / "skills/webshop/skill_mapping.json")
    # Exercise JNI and the actual full-product index before loading a policy.
    from pyserini.search.lucene import LuceneSearcher
    searcher = LuceneSearcher(str(index))
    try:
        if not searcher.search("shoes", k=1):
            raise RuntimeError(f"WebShop Lucene smoke query returned no results: {index}")
    finally:
        searcher.close()
    print(f"[preflight] {method}/{size}: 8 GPUs, model, catalog={catalog}, spaCy and Lucene passed", flush=True)


def verify_run_config(output, config):
    """Never reuse a run from a different catalog, objective or training budget."""
    from omegaconf import OmegaConf

    saved_path = output / "resolved.yaml"
    require_file(saved_path)
    saved = OmegaConf.to_container(OmegaConf.load(saved_path), resolve=True)
    current = OmegaConf.to_container(config, resolve=True)
    for item in (saved, current):
        item["trainer"].pop("resume_mode", None)
        # Correcting JVM discovery does not change the training objective.
        env_vars = item.get("ray_init", {}).get("runtime_env", {}).get("env_vars", {})
        for key in ("JAVA_HOME", "JVM_PATH"):
            env_vars.pop(key, None)
        if not env_vars and "ray_init" in item:
            runtime = item["ray_init"].get("runtime_env", {})
            runtime.pop("env_vars", None)
            if not runtime:
                item["ray_init"].pop("runtime_env", None)
            if not item["ray_init"]:
                item.pop("ray_init")
    if saved != current:
        raise ValueError(f"Run config differs from {saved_path}; match the original catalog, model, seed and steps or use a new --output-root")


def verify_resume(output, config):
    """Do not let resume=auto silently restart an incomplete or different run."""
    verify_run_config(output, config)
    tracker = output / "latest_checkpointed_iteration.txt"
    require_file(tracker)
    step = int(tracker.read_text().strip())
    checkpoint = output / f"global_step_{step}"
    for rank in range(8):
        for kind in ("model", "optim", "extra_state"):
            require_file(checkpoint / "actor" / f"{kind}_world_size_8_rank_{rank}.pt")
    require_file(checkpoint / "data.pt")
    if "es_opd" in config.algorithm:
        require_file(checkpoint / "es_opd_state.json")


def run_one(args, method):
    from omegaconf import OmegaConf

    output = Path(args.output_root).resolve() / f"{method}_webshop_{args.model}_s{args.seed}_full_script"
    occupied = output.exists() and any(output.iterdir())
    resuming = args.resume and occupied
    command = build_command(args.model, method, output, args.seed, args.steps, resuming, args.catalog)
    config = resolve_config(command, method)
    script = render_script(command, method)
    if args.dry_run:
        print(script, flush=True)
        return
    if (output / "completed.json").is_file():
        verify_run_config(output, config)
        print(f"SKIP completed: {output}", flush=True)
        return
    if occupied and not args.resume:
        raise FileExistsError(f"Nonempty run: {output}; use --resume or a new --output-root")
    if resuming:
        verify_resume(output, config)
    preflight(args.model, method, args.catalog)
    output.mkdir(parents=True, exist_ok=True)
    from benchmark.search_webshop_full import prepare_webshop_data
    prepare_webshop_data(output)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    launch = output / (f"resume_{stamp}.sh" if resuming else "launch.sh")
    launch.write_text(script, encoding="utf-8")
    OmegaConf.save(config, output / (f"resume_{stamp}.yaml" if resuming else "resolved.yaml"), resolve=True)
    if method == "esopd" and not resuming:
        OmegaConf.save(config, output / "es_opd_resolved.yaml", resolve=True)
    metadata = {"method": method, "model": args.model, "seed": args.seed, "steps": args.steps,
                "catalog": args.catalog, "use_small": bool(config.env.webshop.use_small),
                "catalog_files": [str(path) for path in catalog_files(args.catalog)],
                "search_index": str(WEBSHOP_DATA.parent / "search_engine/indexes"),
                "recipe_source": source_for(method), "command": command,
                "recipe_sha256": hashlib.sha256((ROOT / source_for(method)).read_bytes()).hexdigest(),
                "conda_env": os.getenv("CONDA_DEFAULT_ENV"), "resume": resuming,
                "git_commit": code_revision()}
    (output / (f"resume_{stamp}.json" if resuming else "launch.json")).write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    log_path = output / (f"resume_{stamp}.log" if resuming else "train.log")
    print(f"[run] {method}/{args.model}; script={launch}; log={log_path}", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(["bash", str(launch)], cwd=ROOT,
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
            process.wait()
            raise
    if status:
        (output / "failed.json").write_text(json.dumps({"exit_code": status, "log": str(log_path)}) + "\n")
        raise RuntimeError(f"Training exited {status}: {log_path}; later methods have not started")
    (output / "failed.json").unlink(missing_ok=True)
    (output / "completed.json").write_text(json.dumps({**metadata, "status": "completed"}, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("4b", "8b"))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--catalog", choices=("1k", "all"), default="1k",
                        help="1k: SDAR public example default; all: separate million-product experiment")
    parser.add_argument("--output-root", type=Path,
                        help="Default: checkpoints/webshop_comparison_<catalog>")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Resolve all configs without GPU/data or filesystem changes")
    args = parser.parse_args()
    if args.output_root is None:
        args.output_root = OUTPUT_ROOT if args.catalog == "1k" else ROOT / "checkpoints/webshop_comparison_all"
    if args.steps < 1 or len(args.methods) != len(set(args.methods)):
        parser.error("steps must be positive and methods must not contain duplicates")
    if not args.dry_run:
        from benchmark.webshop_java import configure_java
        configure_java()
    for method in args.methods:
        run_one(args, method)


if __name__ == "__main__":
    main()
