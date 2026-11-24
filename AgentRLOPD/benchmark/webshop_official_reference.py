"""Run pinned SDAR WebShop examples with labeled Qwen3 model extensions.

The machine-specific example header is not executed. The trainer command below
that header is copied verbatim, with a documented list of trailing overrides.
No checkout, package installation, index rebuild, Ray stop or checkpoint deletion.
"""

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "benchmark/upstream"
WEB = Path("agent_system/environments/env_package/webshop/webshop")
EXAMPLES = {
    "grpo": "examples/grpo_trainer/run_webshop_qwen3_1b.sh",
    "sdar": "examples/sdar_trainer/run_webshop_qwen3.sh",
    "gigpo": "examples/gigpo_trainer/run_webshop_qwen3.sh",
    "rlsd": "examples/rlsd_trainer/run_webshop_qwen3.sh",
}
VARIABLES = {"num_cpus_per_env_worker", "train_data_size", "val_data_size", "group_size",
             "sdar_coef", "gate_beta", "skill_all", "experiment_name", "mode"}
MODEL_PROFILES = {"1.7b": ("Qwen3-1.7B", 2048, 28), "4b": ("Qwen3-4B", 2560, 36),
                  "8b": ("Qwen3-8B", 4096, 36)}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def extract_snapshot(destination):
    manifest = json.loads((VENDOR / "SDAR_29dcb12.manifest.json").read_text())
    archive = VENDOR / manifest["archive"]
    if sha256(archive) != manifest["archive_sha256"]:
        raise ValueError("Official source archive checksum mismatch")
    destination.mkdir()  # Never reuse a possibly modified source directory.
    with tarfile.open(archive, "r:xz") as tar:
        members = tar.getmembers()
        for member in members:
            path = Path(member.name)
            if path.is_absolute() or ".." in path.parts or not (member.isdir() or member.isfile()):
                raise ValueError(f"Unsafe source archive member: {member.name}")
        tar.extractall(destination, members=members)
    for name, info in manifest["files"].items():
        if sha256(destination / name) != info["sha256"]:
            raise ValueError(f"Extracted source checksum mismatch: {name}")
    return manifest


def example_body(source, method):
    text = (source / EXAMPLES[method]).read_text()
    match = re.search(r"^python3 -m verl\.trainer\.[^\n]+", text, re.MULTILINE)
    if not match:
        raise ValueError("Original trainer command not found")
    assignments = ["ENGINE=vllm"]
    for line in text[:match.start()].splitlines():
        assignment = re.fullmatch(r"([A-Za-z_]\w*)=(.*)", line)
        if assignment and assignment[1] in VARIABLES:
            assignments.append(line)
    command = text[match.start():].strip()
    if not command.endswith("$@"):
        raise ValueError("Original example no longer ends in the expected override slot")
    return "\n".join(assignments) + "\n\n" + command + "\n"


def render_script(source, method):
    # Upstream ends with unquoted $@. Disable word splitting/globbing so the
    # original command can be retained even for paths containing spaces.
    return "#!/usr/bin/env bash\nset -eo pipefail\nset -f\nIFS=''\n" + example_body(source, method)


def overrides(output, model, mode, layout="example2", model_size="1.7b", training_steps=None, save_freq=None):
    # Only declared path/resource/budget overrides; no arbitrary Hydra passthrough.
    # Optimization, generation, seed, environment and SDAR keys stay upstream.
    changes = {
        "actor_rollout_ref.model.path": str(model),
        "data.train_files": str(output / "data/train.parquet"),
        "data.val_files": str(output / "data/test.parquet"),
        "trainer.logger": ["console"],
        "trainer.experiment_name": output.name,
        "trainer.default_local_dir": str(output / "checkpoints"),
        "trainer.resume_mode": "disable",
        "trainer.val_only": mode == "eval",
    }
    if layout == "paper8":
        changes["trainer.n_gpus_per_node"] = 8
    if model_size not in MODEL_PROFILES:
        raise ValueError(f"Unsupported model size: {model_size}")
    if model_size == "4b":
        # Preserve global batch/optimizer/loss settings; reduce activation and KV
        # memory using the sizes previously exercised on the user's 4B machine.
        changes.update({
            "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu": 4,
            "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu": 8,
            "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu": 8,
            "actor_rollout_ref.rollout.gpu_memory_utilization": .5,
        })
    elif model_size == "8b":
        changes.update({
            "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu": 1,
            "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu": 2,
            "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu": 2,
            "actor_rollout_ref.rollout.gpu_memory_utilization": .4,
            "actor_rollout_ref.rollout.enforce_eager": True,
            "actor_rollout_ref.rollout.free_cache_engine": True,
        })
    if training_steps is not None:
        if training_steps <= 0:
            raise ValueError("Training steps must be positive")
        changes["trainer.total_epochs"] = training_steps
        changes["trainer.total_training_steps"] = training_steps
    if save_freq is not None:
        if save_freq <= 0:
            raise ValueError("Checkpoint frequency must be positive")
        changes["trainer.save_freq"] = save_freq
        changes["trainer.max_actor_ckpt_to_keep"] = 2
    return changes


def apply_8b_runtime_compat(source):
    """Port only the previously verified output-head fix to the isolated source.

    Keep the pinned training algorithms and environment intact. Record before
    and after hashes; reject a changed patch site instead of silently omitting
    a worker-init or synchronization guard.
    """
    records = []
    patches = {
        "verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py": (
            '        engine_kwargs = {key: val for key, val in engine_kwargs.items() if val is not None}\n',
            '        from verl.utils.vllm_compat import configure_lm_head_compat\n'
            '        engine_kwargs = configure_lm_head_compat(model_hf_config, engine_kwargs)\n'),
        "verl/workers/sharding_manager/fsdp_vllm.py": (
            '        loaded_params = model.load_weights(((name, param.to(device, non_blocking=True).full_tensor() if isinstance(param, DTensor) else param) for name, param in updated_params.items()))\n',
            '        from verl.utils.vllm_compat import require_loaded_output_head\n'
            '        require_loaded_output_head(model, loaded_params)\n'),
    }
    for name, (anchor, addition) in patches.items():
        path = source / name
        previous = sha256(path)
        content = path.read_text()
        if content.count(anchor) != 1:
            raise ValueError(f"Untied-head compatibility patch site changed: {name}")
        path.write_text(content.replace(anchor, anchor + addition))
        records.append({"path": name, "upstream_sha256": previous, "local_sha256": sha256(path)})
    for name in ("verl/utils/vllm_compat.py", "verl/utils/vllm_compat_worker.py"):
        target = source / name
        if target.exists():
            raise FileExistsError(f"Unexpected existing compatibility module: {target}")
        shutil.copyfile(Path(__file__).resolve().parents[1] / name, target)
        records.append({"path": name, "upstream_sha256": None, "local_sha256": sha256(target)})
    return records


def prepare(output, model, method, mode, layout="example2", retrieval="original",
            model_size="1.7b", training_steps=None, save_freq=None):
    if retrieval not in {"original", "catalog1k"}:
        raise ValueError(f"Unsupported retrieval profile: {retrieval}")
    output.mkdir(parents=True, exist_ok=False)
    source = output / "source"
    manifest = extract_snapshot(source)
    runtime_compat = apply_8b_runtime_compat(source) if model_size == "8b" else []
    # Link only external assets absent from the git archive, without replacing
    # any upstream source files or the live checkout's data/index directories.
    links = []
    for relative in (WEB / "data", WEB / "search_engine/indexes", WEB / "search_engine/indexes_1k"):
        external = ROOT / relative
        if relative == WEB / "search_engine/indexes" and retrieval == "catalog1k":
            external = ROOT / WEB / "search_engine/indexes_1k"
        if not external.is_dir():
            if relative.name == "indexes_1k":
                continue
            raise FileNotFoundError(external)
        target = source / relative
        target.symlink_to(external, target_is_directory=True)
        links.append({"source": str(target), "read_existing_assets_at": str(external.resolve())})
    script = output / "official_command.sh"
    script.write_text(render_script(source, method))
    changes = overrides(output, model, mode, layout, model_size, training_steps, save_freq)
    command = ["bash", str(script)] + [f"{key}={json.dumps(value)}" for key, value in changes.items()]
    record = {
        "schema": "webshop-official-reference-v1", "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "upstream_repository": manifest["repository"], "upstream_commit": manifest["commit"],
        "archive_sha256": manifest["archive_sha256"], "verified_source_files": len(manifest["files"]),
        "method": method, "mode": mode, "layout": layout, "example": EXAMPLES[method],
        "model_size": model_size,
        "model_protocol": ("Released Qwen3-1.7B example" if model_size == "1.7b" else
                           f"{MODEL_PROFILES[model_size][0]} extension of the released 1.7B recipe; not a paper-reported model"),
        "runtime_compatibility_overlays": runtime_compat,
        "retrieval_profile": retrieval,
        "selected_index": str((ROOT / WEB / "search_engine" / ("indexes_1k" if retrieval == "catalog1k" else "indexes")).resolve()),
        "example_sha256": sha256(source / EXAMPLES[method]), "source_directory": str(source),
        "command": command, "trailing_overrides": changes, "external_asset_links": links,
        "skipped_header": "conda activation, pkill/ray stop, hardcoded proxies/JVM, placeholder W&B key, geometry3k download",
        "data_note": "16/128 text placeholder rows as in the official prepare.py text branch; WebShop supplies goals",
        "resource_note": "Original example has 2 GPUs; paper8 uses 8 (paper reports 8 H800). 1.7B keeps actor microbatch8/log-ref16/memory0.6; 4B uses4/8/0.5; 8B uses1/2/0.4 with eager/cache release and the recorded untied-head runtime fix. TP2 and global batch remain unchanged. Explicit budgets are recorded separately.",
        "paper_exact_split_verified": False,
        "limitations": "Training algorithms, projection, goal sampling, BM25 and evaluation unchanged. 8B additionally ports the recorded vLLM0.8.2 untied-head runtime fix and synchronization guard; it is not an unmodified upstream checkout. catalog1k changes only the isolated index binding; shared indexes are not modified.",
        "python": sys.executable,
    }
    (output / "reference.json").write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
    return record


def check_model(model, model_size="1.7b"):
    name, hidden, layers = MODEL_PROFILES[model_size]
    config = json.loads((model / "config.json").read_text())
    if (config.get("model_type") != "qwen3" or config.get("hidden_size") != hidden
            or config.get("num_hidden_layers") != layers or config.get("tie_word_embeddings") is not (model_size != "8b")):
        raise ValueError(f"This profile requires {name} with tie_word_embeddings={model_size != '8b'}; incompatible model config at {model}")
    if not list(model.glob("*.safetensors")):
        raise FileNotFoundError(f"Model weights missing: {model}")


def validate_matched_data_manifest(manifest, contract):
    """Require the already audited assets and exact small-index text before training."""
    if manifest.get("upstream_commit") != contract["upstream_commit"]:
        raise ValueError("Data audit used another upstream source version")
    for name, expected in contract["files"].items():
        actual = manifest["files"][name]
        if (actual["sha256"] != expected["server_observed_sha256"]
                or actual["bytes"] != expected["server_observed_bytes"]):
            raise ValueError(f"Data differs from the audited public-mirror copies: {name}")
    audit = manifest["index_content_audit"]
    probe = audit.get("probe", {})
    if (manifest.get("products") != 1000 or audit.get("actual_index_contents_verified") is not True
            or probe.get("num_docs") != 1000 or probe.get("exact_contents_matches") != 1000
            or probe.get("contents_mismatch_count") != 0 or probe.get("missing_ids") != []):
        raise ValueError("Matched 1k index content check did not pass; see data_manifest.json")
    if not all(row.get("current_matches_upstream") is True for row in manifest["function_sources"].values()):
        raise ValueError("Live product/goal functions differ from audited upstream")


def check_free_gpus(devices, count=2):
    ids = devices.split(",")
    if len(ids) != count or len(set(ids)) != count or not all(re.fullmatch(r"\d+", i) for i in ids):
        raise ValueError(f"This layout requires {count} distinct GPU indices")
    result = subprocess.run(["nvidia-smi", f"--id={devices}", "--query-gpu=index,memory.used",
                             "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True, timeout=10)
    rows = [r.split(",") for r in result.stdout.strip().splitlines()]
    if len(rows) != count or any(int(r[1]) > 1024 for r in rows):
        raise RuntimeError(f"Selected GPUs are occupied; use another allocation or idle GPUs. No jobs stopped.\n{result.stdout}")
    return result.stdout.strip()


def inspect_module_sources(source, environment):
    """Check regular and namespace packages in the actual subprocess path.

    Upstream agent_system has no __init__.py: its ModuleSpec.origin is correctly
    None. Validate all namespace search locations rather than skipping it.
    """
    code = """import importlib.util, json
result = {}
for name in ('verl', 'agent_system'):
    spec = importlib.util.find_spec(name)
    result[name] = None if spec is None else {
        'origin': spec.origin,
        'search_locations': list(spec.submodule_search_locations or []),
    }
print(json.dumps(result))
"""
    check = subprocess.run([sys.executable, "-c", code], cwd=source, env=environment,
                           text=True, capture_output=True, check=True)
    specs = json.loads(check.stdout.strip().splitlines()[-1])
    for name in ("verl", "agent_system"):
        spec = specs.get(name)
        expected = (source / name).resolve()
        if not spec:
            raise RuntimeError(f"Required source package missing: {name}; expected {expected}")
        locations = spec["search_locations"]
        origin = spec["origin"]
        if (not locations or any(Path(p).resolve() != expected for p in locations)
                or (origin is not None and not Path(origin).resolve().is_relative_to(expected))):
            raise RuntimeError(f"Wrong source imported for {name}: {spec}; expected {expected}")
    return specs


def execute(record, output, model, devices):
    check_model(model, record.get("model_size", "1.7b"))
    record["gpu_preflight"] = check_free_gpus(devices, 8 if record["layout"] == "paper8" else 2)
    source = Path(record["source_directory"])
    environment = os.environ.copy()
    # The pinned WebShop stack (Torch 2.6 / vLLM 0.8.2 sleep memory pool)
    # rejects expandable_segments=True during model loading, before training.
    # Reset both allocator aliases only in this new driver process. This also
    # covers direct run_remaining.sh use and stale terminal/Conda exports.
    allocator_keys = ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF")
    record["allocator_environment"] = {
        "policy": "pytorch_default_for_vllm_cumem",
        "removed": {key: environment.pop(key) for key in allocator_keys if key in environment},
    }
    if record["allocator_environment"]["removed"]:
        print("[reference] reset inherited PyTorch allocator options for vLLM CuMem compatibility", flush=True)
    from benchmark.webshop_java import configure_java
    configure_java(environment)
    # Ray's Unix socket paths have a small OS length limit; keep this path short
    # even when the shared output directory has a long experiment name.
    ray_tmp = "/tmp/wsref_" + hashlib.sha256(str(output).encode()).hexdigest()[:12]
    environment.update(CUDA_VISIBLE_DEVICES=devices, PYTHONPATH=str(source), PYTHONUNBUFFERED="1",
                       RAY_ADDRESS="local", RAY_TMPDIR=ray_tmp,
                       OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
                       TOKENIZERS_PARALLELISM="false", DATASETS_MAX_WORKERS="1")
    environment.setdefault("_JAVA_OPTIONS", "-XX:+UseSerialGC -Xss512k -Xmx1g")
    python3 = shutil.which("python3", path=environment.get("PATH"))
    if not python3 or Path(python3).resolve() != Path(sys.executable).resolve():
        raise RuntimeError(f"Original command uses python3={python3}, but runner uses {sys.executable}; activate the same Conda environment")
    record["execution_environment"] = {key: environment[key] for key in (
        "CUDA_VISIBLE_DEVICES", "PYTHONPATH", "RAY_ADDRESS", "RAY_TMPDIR", "JAVA_HOME", "JVM_PATH", "_JAVA_OPTIONS")}
    record["execution_environment"].update({key: environment.get(key) for key in allocator_keys})
    # Audit the imports in the actual subprocess search path before Ray starts.
    record["module_specs"] = inspect_module_sources(source, environment)
    record["module_origins"] = {name: spec["origin"] for name, spec in record["module_specs"].items()}
    record["model_config"] = json.loads((model / "config.json").read_text())
    record["package_versions"] = {}
    for name in ("torch", "vllm", "transformers", "ray", "pyserini", "pyjnius", "flash-attn", "gym"):
        try:
            record["package_versions"][name] = version(name)
        except PackageNotFoundError:
            record["package_versions"][name] = None
    from datasets import Dataset
    (output / "data").mkdir()
    for split, count in (("train", 16), ("test", 128)):
        rows = [{"data_source": "text", "prompt": [{"role": "user", "content": ""}], "ability": "agent",
                 "extra_info": {"split": split, "index": i}} for i in range(count)]
        path = output / f"data/{split}.parquet"
        Dataset.from_list(rows).to_parquet(str(path))
    (output / "reference.json").write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
    print(f"[reference] {record['method']} {record['mode']}: {source}", flush=True)
    with (output / "train.log").open("w") as log:
        process = subprocess.Popen(record["command"], cwd=source, env=environment,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            status = process.wait()
        except BaseException:
            process.terminate()  # Only this launched driver; no broad process kills.
            raise
    (output / "exit.json").write_text(json.dumps({"exit_code": status}) + "\n")
    if status:
        raise RuntimeError(f"Official reference failed with exit {status}; see {output / 'train.log'}")


def export_evidence(output, error=None):
    """Export small JSON evidence for the Git round trip; never include weights."""
    from analysis.alfworld_report import read_console
    from analysis.webshop_report import log_evidence
    metadata = json.loads((output / "reference.json").read_text())
    logs = [output / "train.log"] if (output / "train.log").is_file() else []
    snapshots, samples, issues = log_evidence(logs)
    payload = {
        "schema": "webshop-official-evidence-v1", "reference": metadata,
        "error": error, "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        "exit": json.loads((output / "exit.json").read_text()) if (output / "exit.json").is_file() else None,
        "metric_rows": [{"step": step, **values} for step, values in sorted(read_console(logs).items())],
        "exact_validation_snapshots": snapshots, "console_samples": samples, "issues": issues,
        "log_tail": logs[0].read_text(errors="replace")[-64000:] if logs else None,
        "config_files": [{"relative_path": str(path.relative_to(output)), "yaml": path.read_text()}
                         for path in sorted((output / "source/outputs").glob("*/*/.hydra/config.yaml"))],
        "metric_definitions": {"Acc": "100 * val/success_rate", "Score": "100 * val/webshop_task_score (not success_rate)"},
    }
    name_hash = hashlib.sha256(str(output).encode()).hexdigest()[:8]
    target = ROOT / "analysis" / f"webshop_official_{output.name}_{name_hash}.json"
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(target)
    print(f"[reference] Git-return evidence: {target}", flush=True)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=EXAMPLES)
    parser.add_argument("--mode", choices=("eval", "train"), default="eval")
    parser.add_argument("--model-size", choices=MODEL_PROFILES, default="1.7b")
    parser.add_argument("--model", type=Path, help="Default: MODELS_ROOT / selected model name")
    parser.add_argument("--training-steps", type=int, help="Explicit optimizer-step limit; otherwise retain the original example")
    parser.add_argument("--save-freq", type=int, help="Save every N steps and retain two actor checkpoints; otherwise retain original save_freq=-1")
    parser.add_argument("--layout", choices=("example2", "paper8"), default="example2")
    parser.add_argument("--retrieval", choices=("original", "catalog1k"), default="original",
                        help="catalog1k binds the isolated copy to the existing 1k index, keeping original code/BM25 unchanged")
    parser.add_argument("--gpus", help="Default 0,1 for example2 or 0 through 7 for paper8")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--export-only", type=Path, help="Export an existing run, including a still-running snapshot, without training")
    parser.add_argument("--execute", action="store_true", help="Otherwise only extract source and save the reviewable command")
    args = parser.parse_args()
    if args.export_only:
        export_evidence(args.export_only.resolve())
        return
    if not args.method or not args.output:
        parser.error("--method and --output are required unless --export-only is used")
    model_path = args.model or Path(os.environ.get("MODELS_ROOT", "/gemini/space/sqs1/models")) / MODEL_PROFILES[args.model_size][0]
    output, model = args.output.resolve(), model_path.resolve()
    record = prepare(output, model, args.method, args.mode, args.layout, args.retrieval,
                     args.model_size, args.training_steps, args.save_freq)
    print(f"[reference] Prepared {output / 'reference.json'}", flush=True)
    if args.execute:
        devices = args.gpus or ("0,1,2,3,4,5,6,7" if args.layout == "paper8" else "0,1")
        error = None
        try:
            execute(record, output, model, devices)
        except BaseException as exc:
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            export_evidence(output, error)


if __name__ == "__main__":
    main()
