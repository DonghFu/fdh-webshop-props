"""Sequential model/method runs on the audited, isolated WebShop catalog1k.

GiGPO/RLSD execute the pinned upstream examples. StepOPSD/AgentOPSD/ESOPD
use local trainer implementations on the same pinned WebShop environment,
projection, task sampling, reward and skills. Local overlays are fully recorded.
No installation, shared index mutation, process cleanup or checkpoint reuse.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

from benchmark import webshop_official_reference as reference
from benchmark.search_webshop_example_recipe import _example_command
from es_opd.validation import configure_preset

ROOT = reference.ROOT
METHODS = ("gigpo", "rlsd", "stepopsd", "agentopsd", "esopd")
ALL_METHODS = ("grpo", "gigpo", "rlsd", "sdar", "stepopsd", "agentopsd", "esopd")
CUSTOM = {"stepopsd", "agentopsd", "esopd"}


def apply_rlsd_stability(record, output, model_size):
    """Explicit opt-in optimizer variant, with unchanged upstream RLSD math."""
    if record['method'] != 'rlsd' or model_size != '8b':
        raise ValueError('RLSD stability profile requires RLSD with Qwen3-8B')
    updates = {'actor_rollout_ref.actor.optim.lr': 3e-7,
               'actor_rollout_ref.actor.kl_loss_coef': .02,
               'trainer.validation_data_dir': str(output/'validation_diagnostics')}
    source = Path(record['source_directory'])
    path = source/'verl/trainer/ppo/ray_trainer.py'
    before = reference.sha256(path)
    text = path.read_text()
    anchor = '            sample_outputs.extend(output_texts)\n'
    if text.count(anchor) != 1:
        raise ValueError('Pinned validation diagnostic insertion site changed')
    path.write_text(text.replace(anchor, anchor +
        '            from verl.utils.webshop_validation_diagnostics import record_validation_outputs\n'
        '            record_validation_outputs(output_texts, self.config.trainer.get("validation_data_dir"), self.global_steps)\n'))
    shutil.copyfile(ROOT/'benchmark/webshop_validation_diagnostics.py',
                    source/'verl/utils/webshop_validation_diagnostics.py')
    record['diagnostic_overlay'] = {'path': 'verl/trainer/ppo/ray_trainer.py',
        'before_sha256': before, 'after_sha256': reference.sha256(path),
        'helper_sha256': reference.sha256(source/'verl/utils/webshop_validation_diagnostics.py')}
    record['command'].extend(k+'='+json.dumps(v) for k,v in updates.items())
    record['trailing_overrides'].update(updates)
    record.update(stability_profile='rlsd_8b_stable_v1', implementation='local_method_overlay',
        method_protocol='Pinned upstream RLSD; optimizer stability variant, not the original recipe',
        stability_note='LR 1e-6 -> 3e-7; reference KL coefficient .01 -> .02. Lambda .5, warmdown100, clip .2, data, reward, projection, train and eval sampling unchanged. Validation outputs are measured without changing actions or rewards.')
    (output/'reference.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
    return record


def local_overlay(source):
    """Copy trainer code into this new run, never the environment/projection.

    The collector differs only by outcome bookkeeping and an inactive
    ScienceWorld branch. Preserve all upstream WebShop environment and reward
    files, including the original think-tag validity rule used by GRPO/SDAR.
    """
    candidates = []
    for package in ("verl", "es_opd"):
        candidates.extend(p for p in (ROOT / package).rglob("*") if p.is_file()
            and not p.is_symlink() and not {"__pycache__", "tests", ".pytest_cache"}.intersection(p.parts)
            and p.suffix not in {".pyc", ".pyo"} and p.name != ".DS_Store")
    candidates.extend(ROOT / p for p in ("agent_system/group_success.py", "agent_system/episode_metrics.py",
                                       "agent_system/multi_turn_rollout/rollout_loop.py"))
    records = []
    for original in sorted(set(candidates)):
        relative = original.relative_to(ROOT)
        target = source / relative
        previous = reference.sha256(target) if target.is_file() else None
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, target)
        records.append({"path": str(relative), "upstream_sha256": previous,
                        "local_sha256": reference.sha256(target)})
    return records


def adapted_command(source, output, model, method, steps, model_size="1.7b"):
    _, variables, _, original = _example_command("webshop", "sdar", source / reference.EXAMPLES["sdar"])
    original = [item for item in original if not item.startswith("+algorithm.sdar.")]
    updates = reference.overrides(output, model, "train", "paper8", model_size, steps, 10)
    updates["actor_rollout_ref.rollout.name"] = "vllm"
    updates["++actor_rollout_ref.actor.checkpoint.serial_rank_saves"] = True
    entry = {"stepopsd": "main_step_opsd", "agentopsd": "main_opsd", "esopd": "main_es_opd"}[method]
    skills = str(source / "skills/webshop")
    if method == "stepopsd":
        algorithm = {"mix_lambda": .2, "warmdown_steps": 50, "clip_eps": .2, "stale_refresh_steps": 10}
        updates.update({"+algorithm.step_opsd." + k: v for k, v in algorithm.items()})
    elif method == "agentopsd":
        algorithm = {"v0_prior": .5, "belief_mult": True, "mult_lambda": .5, "granularity": "token",
            "signed": True, "skills_dir": skills, "skill_all": False, "group_prior_source": "episode_success"}
        updates.update({"+algorithm.opsd." + k: v for k, v in algorithm.items()})
    else:
        # ESOPD projects student/teacher vocabulary distributions, unlike the
        # sampled-logprob SDAR example. Its micro=8 profile OOMed on H100 80GB
        # at the first backward (returned Oct25 trace). Accumulate micro=1
        # contributions over the unchanged global PPO minibatch instead.
        updates.update({
            "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu": 1,
            "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu": 2,
            "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu": 2,
            "actor_rollout_ref.rollout.gpu_memory_utilization": .4,
            "actor_rollout_ref.rollout.enforce_eager": True,
            "actor_rollout_ref.rollout.free_cache_engine": True,
        })
        algorithm = configure_preset({}, "fkl_route_v2")
        algorithm.update(skills_dir=skills, reuse_distribution_forward=True,
                         policy_global_token_mean=True, forward_micro_batch_size=1)
        updates.update({"algorithm.es_opd." + k: v for k, v in algorithm.items()})
    seen, options = set(), []
    for arg in original:
        key, value = arg.split("=", 1)
        if key in updates:
            value = json.dumps(updates[key])
        else:
            value = re.sub(r"\$([A-Za-z_]\w*)", lambda m: variables[m[1]], value)
        options.append(key + "=" + value)
        seen.add(key)
    options.extend(key + "=" + json.dumps(value) for key, value in updates.items() if key not in seen)
    return [sys.executable, "-u", "-m", "verl.trainer." + entry, *options], updates


def prepare_method(output, model, method, steps, model_size="1.7b"):
    # The reference prepares links to the matched index in an isolated snapshot.
    base = "sdar" if method in CUSTOM else method
    record = reference.prepare(output, model, base, "train", "paper8", "catalog1k", model_size, steps, 10)
    record["git_commit"] = (ROOT / ".webshop_code_revision").read_text().strip() if (ROOT / ".webshop_code_revision").is_file() else None
    if method in CUSTOM:
        source = Path(record["source_directory"])
        record["local_overlays"] = local_overlay(source)
        command, updates = adapted_command(source, output, model, method, steps, model_size)
        from hydra import compose, initialize_config_dir
        from omegaconf import OmegaConf
        with initialize_config_dir(config_dir=str(source / "verl/trainer/config"), version_base=None):
            config = compose(config_name="es_opd" if method == "esopd" else "ppo_trainer", overrides=command[4:])
        if method == "esopd":
            from es_opd.validation import validate_config
            validate_config(config)
            OmegaConf.save(config, output / "es_opd_resolved.yaml", resolve=True)
        OmegaConf.save(config, output / "resolved.yaml", resolve=True)
        (output / "launch.sh").write_text("#!/usr/bin/env bash\nset -eo pipefail\n" + shlex.join(command) + "\n")
        record.update(method=method, command=command, trailing_overrides=updates,
            implementation="local_method_overlay", base_example=record["example"],
            method_protocol="Local implementation adapted to the released WebShop recipe; not verbatim official method code",
            limitations="Pinned WebShop environment/projection/reward/goal sampling and skills retained; local trainer and outcome-metadata overlays listed explicitly. Exact paper split unverified.")
    snapshot = json.loads((reference.VENDOR / "SDAR_29dcb12.manifest.json").read_text())
    protected = {name: info["sha256"] for name, info in snapshot["files"].items()
        if name.startswith(("agent_system/environments/", "agent_system/reward_manager/", "skills/webshop/"))}
    for name, expected in protected.items():
        if reference.sha256(Path(record["source_directory"]) / name) != expected:
            raise ValueError(f"Pinned environment/reward/skills changed: {name}")
    record["verified_environment_reward_skill_files"] = len(protected)
    (output / "reference.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    return record


def validate_existing_root(root, methods, model_size="1.7b"):
    """Permit absent method siblings only in the matching audited cohort."""
    if not root.is_dir() or root.is_symlink():
        raise ValueError(f"Append requires an existing real cohort directory: {root}")
    for method in methods:
        child = root / method
        if child.exists() or child.is_symlink():
            raise FileExistsError(f"Method already exists; no overwrite or resume: {child}")
    contract = json.loads((ROOT / "analysis/webshop_published_data_contract_20261015.json").read_text())
    manifest = json.loads((root / "data_manifest.json").read_text())
    reference.validate_matched_data_manifest(manifest, contract)
    baselines = [root / method / "reference.json" for method in ("grpo", "sdar")
                 if (root / method / "reference.json").is_file()]
    if not baselines:
        raise ValueError("Append requires an existing GRPO/SDAR reference.json proving the cohort model/profile")
    for path in baselines:
        record = json.loads(path.read_text())
        if (record.get("model_size") != model_size or record.get("retrieval_profile") != "catalog1k"
                or record.get("upstream_commit") != contract["upstream_commit"]):
            raise ValueError(f"Existing cohort is not the matched {model_size.replace('b', 'B')} control: {path}")


def run(args):
    root = args.output_root.resolve()
    model_size = getattr(args, "model_size", "1.7b")
    stability = getattr(args, 'rlsd_stability', False)
    if stability and (model_size != '8b' or 'rlsd' not in args.methods):
        raise ValueError('--rlsd-stability requires --model-size 8b and --methods including rlsd')
    model = Path(os.environ.get("MODELS_ROOT", "/gemini/space/sqs1/models")) / reference.MODEL_PROFILES[model_size][0]
    append = getattr(args, "append", False)
    if root.exists():
        if not append:
            raise FileExistsError(f"Use a NEW output root, or --append for new method siblings: {root}")
        validate_existing_root(root, args.methods, model_size)
    elif append:
        raise FileNotFoundError(f"--append requires the previous cohort directory: {root}")
    if args.execute:
        reference.check_model(model, model_size)
        reference.check_free_gpus("0,1,2,3,4,5,6,7", 8)
    root.mkdir(parents=True, exist_ok=append)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f") + f"_{os.getpid()}"
    audit_file = root / (f"data_manifest_remaining_{stamp}.json" if append else "data_manifest.json")
    if args.execute:
        subprocess.run([sys.executable, "-u", "-m", "benchmark.webshop_data_manifest",
            "--probe-index-content", "--output", str(audit_file)], cwd=ROOT, check=True)
        manifest = json.loads(audit_file.read_text())
        contract = json.loads((ROOT / "analysis/webshop_published_data_contract_20261015.json").read_text())
        reference.validate_matched_data_manifest(manifest, contract)
    plans = [(method, root / method) for method in args.methods]
    prepared = [(output, prepare_method(output, model, method, args.steps) if model_size == "1.7b" else
                 prepare_method(output, model, method, args.steps, model_size=model_size)) for method, output in plans]
    if stability:
        for output, record in prepared:
            if record['method'] == 'rlsd':
                apply_rlsd_stability(record, output, model_size)
    if not args.execute:
        print(f"Prepared {len(prepared)} methods without training: {root}")
        return
    for output, record in prepared:
        print(f"[remaining] START {record['method']} / {model.name}; log={output / 'train.log'}", flush=True)
        error = None
        try:
            reference.execute(record, output, model, "0,1,2,3,4,5,6,7")
        except BaseException as exc:
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            reference.export_evidence(output, error)
        print(f"[remaining] FINISHED {record['method']}", flush=True)
    completion = root / (f"remaining_completed_{stamp}.json" if append else "completed.json")
    completion.write_text(json.dumps({"methods": args.methods, "steps": args.steps,
        "status": "completed", "time_utc": datetime.now(timezone.utc).isoformat()}) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-size", choices=reference.MODEL_PROFILES, default="1.7b")
    parser.add_argument("--methods", nargs="+", choices=ALL_METHODS, default=list(METHODS))
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument('--rlsd-stability', action='store_true', help='Explicit 8B RLSD optimizer variant: lr3e-7, reference KL .02, validation format diagnostics. Other methods unchanged.')
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--append", action="store_true", help="Add absent method subdirectories to the same model's audited GRPO/SDAR cohort; preserve its files")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.steps < 1 or len(args.methods) != len(set(args.methods)):
        parser.error("Require positive steps and distinct methods")
    run(args)


if __name__ == "__main__":
    main()
