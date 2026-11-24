"""Build ALFWorld runs from checked-in upstream example trainer commands.

The example is the source of training options. The overrides below are explicit
adaptations for local Qwen3-4B/8B, common evaluation, and checkpointing; these
runs must not be described as exact paper hyperparameter reproductions.
"""

import json
import re
import shlex
import sys
from pathlib import Path


EXAMPLES = {
    "grpo": "examples/grpo_trainer/run_alfworld_qwen3_4b.sh",
    "gigpo": "examples/gigpo_trainer/run_alfworld.sh",
    "rlsd": "examples/rlsd_trainer/run_alfworld_qwen3.sh",
    "sdar": "examples/sdar_trainer/run_alfworld_qwen3.sh",
    "agentopsd": "examples/agentopsd_trainer/run_alfworld_3b.sh",
    # No verified author StepOPSD script is available. This is only an
    # environment/optimizer template for the local paper-based implementation.
    "stepopsd": "examples/sdar_trainer/run_alfworld_qwen3.sh",
}


def _json_value(raw):
    if raw in ("True", "true"):
        return "true"
    if raw in ("False", "false"):
        return "false"
    try:
        json.loads(raw)
        return raw
    except ValueError:
        return json.dumps(raw)


def _example_args(root: Path, method: str, source_path=None):
    path = root / (source_path or EXAMPLES[method])
    lines = path.read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines)
                 if re.match(r"\s*python3? -m verl\.trainer\.", line))
    variables = {}
    for line in lines[:start]:
        match = re.match(r"\s*([A-Za-z_]\w*)=(.*)", line)
        if match:
            words = shlex.split(match.group(2), comments=True)
            if len(words) == 1 and "$" not in words[0]:
                variables[match.group(1)] = words[0]
    variables["ENGINE"] = "vllm"
    tokens = []
    for line in lines[start:]:
        continued = line.rstrip().endswith("\\")
        tokens.extend(shlex.split(line.strip().removesuffix("\\").strip()))
        if not continued:
            break
    if tokens[:2] != ["python3", "-m"] or not tokens[2].startswith("verl.trainer."):
        raise ValueError(f"Unsupported trainer command in {path}")
    return path, variables, tokens[2], tokens[3:]


def build_example_command(root, method, size, stage, seed, model, data_dir, output_dir):
    source = "examples/grpo_trainer/run_alfworld_qwen3_1b.sh" if size == "1.7b" and method == "grpo" else None
    path, variables, entry, args = _example_args(root, method, source)
    smoke = stage == "smoke"
    adaptations = {
        "data.train_files": str(data_dir / "train.parquet"),
        "data.val_files": str(data_dir / "test.parquet"),
        "data.train_batch_size": 8 if smoke else 16,
        "data.val_batch_size": 16 if smoke else 128,
        "actor_rollout_ref.model.path": str(model),
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu": 1 if size == "8b" else 4,
        "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu": 4 if size == "8b" else 8,
        "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu": 4 if size == "8b" else 8,
        "actor_rollout_ref.rollout.gpu_memory_utilization": .45 if size == "8b" else .5,
        "actor_rollout_ref.rollout.enforce_eager": True,
        "actor_rollout_ref.rollout.free_cache_engine": True,
        "actor_rollout_ref.rollout.val_kwargs.do_sample": False,
        "env.seed": seed,
        "env.max_steps": 8 if smoke else 50,
        "trainer.logger": ["console"],
        "trainer.project_name": "alfworld_comparison",
        "trainer.experiment_name": f"alfworld_{method}_{size}_s{seed}_{stage}_script",
        "trainer.n_gpus_per_node": 8,
        "trainer.nnodes": 1,
        "trainer.ray_wait_register_center_timeout": 600,
        "trainer.total_epochs": 150,
        "trainer.total_training_steps": 2 if smoke else 150,
        "trainer.save_freq": 10 if method == "stepopsd" else (1 if smoke else 10),
        "trainer.test_freq": 1 if smoke else 5,
        "trainer.val_before_train": not smoke,
        "trainer.default_local_dir": str(output_dir),
        "trainer.resume_mode": "disable",
        "+data.apply_chat_template_kwargs.enable_thinking": False,
        "+env.alfworld.fixed_eval": True,
        "+env.alfworld.eval_panel_seed": 1000,
    }
    if method == "stepopsd":
        entry = "verl.trainer.main_step_opsd"
        args = [arg for arg in args if not arg.startswith("+algorithm.sdar.")]
        adaptations.update({
            "+algorithm.step_opsd.mix_lambda": .2,
            "+algorithm.step_opsd.warmdown_steps": 50,
            "+algorithm.step_opsd.clip_eps": .2,
            "+algorithm.step_opsd.stale_refresh_steps": 10,
        })
    if method in {"rlsd", "sdar", "agentopsd"}:
        algorithm = "opsd" if method == "agentopsd" else method
        adaptations[f"+algorithm.{algorithm}.skills_dir"] = str(root / "skills/alfworld")

    result = []
    seen = set()
    for arg in args:
        if arg == "$@":
            continue
        key, sep, value = arg.partition("=")
        if not sep:
            raise ValueError(f"Unexpected trainer argument {arg!r} in {path}")
        if key in adaptations:
            value = adaptations[key]
        else:
            value = re.sub(r"\$([A-Za-z_]\w*)", lambda m: variables[m.group(1)], value)
        result.append(f"{key}={json.dumps(value, separators=(',', ':')) if not isinstance(value, str) else _json_value(value)}")
        seen.add(key)
    result.extend(f"{key}={json.dumps(value, separators=(',', ':'))}"
                  for key, value in adaptations.items() if key not in seen)
    return [sys.executable, "-m", entry, *result], str(path.relative_to(root))


def render_example_script(root: Path, method: str, command):
    """Patch the upstream shell script and run its original trainer invocation.

    Geometry3K preprocessing only supplies empty modality/size indicator rows;
    the matrix has prepared equivalent run-specific parquets. Hard-coded
    proxies, WandB placeholders, and ALFWORLD_DATA must not replace the caller.
    """
    path = root / EXAMPLES[method]
    lines = path.read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines)
                 if re.match(r"\s*python3? -m verl\.trainer\.", line))
    prefix = []
    skipping_prepare = False
    for line in lines[:start]:
        stripped = line.strip()
        if skipping_prepare:
            skipping_prepare = line.rstrip().endswith(chr(92))
            continue
        if stripped.startswith("python3 -m examples.data_preprocess.prepare"):
            prefix.append("# Indicator parquet data is prepared by benchmark.alfworld_matrix.")
            skipping_prepare = line.rstrip().endswith(chr(92))
            continue
        if stripped.startswith("export ALFWORLD_DATA="):
            prefix.append(': "${ALFWORLD_DATA:?Set ALFWORLD_DATA to the ALFWorld dataset}"')
            continue
        if method == "gigpo" and stripped == "export VLLM_ATTENTION_BACKEND=XFORMERS":
            # The Qwen3 ALFWorld GiGPO example in third_party/SEED uses FlashAttention.
            prefix.append("export VLLM_ATTENTION_BACKEND=FLASH_ATTN")
            continue
        if stripped.startswith(("export WANDB_API_KEY=", "export http_proxy=", "export https_proxy=")):
            continue
        prefix.append(line)
    if skipping_prepare:
        raise ValueError(f"Unterminated preprocessing command in {path}")
    if command[1] != "-m" or not command[2].startswith("verl.trainer."):
        raise ValueError("Expected a trainer module command")

    adapted = {arg.partition("=")[0]: arg for arg in command[3:]}
    trainer = [f"python3 -m {command[2]} " + chr(92)]
    original_keys = set()
    for line in lines[start + 1:]:
        match = re.match(r"(\s*)(\+?[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)=", line)
        if not match:
            raise ValueError(f"Unexpected example trainer line in {path}: {line!r}")
        key = match.group(2)
        if method == "stepopsd" and key.startswith("+algorithm.sdar."):
            continue
        original_keys.add(key)
        if key in adapted:
            line = match.group(1) + shlex.quote(adapted[key])
        else:
            line = line.replace("$@", "").rstrip()
        if line.rstrip().endswith(chr(92)):
            trainer.append(line)
        else:
            trainer.append(line.rstrip() + " " + chr(92))
    for arg in command[3:]:
        if arg.partition("=")[0] not in original_keys:
            trainer.append("    " + shlex.quote(arg) + " " + chr(92))
    trainer.append('    "$@"')
    return "\n".join(["#!/usr/bin/env bash", "set -eo pipefail",
                      f"# Adapted from {EXAMPLES[method]}", *prefix,
                      "", *trainer, ""])
