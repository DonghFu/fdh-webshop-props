"""Pinned ScienceWorld protocol with sequential method comparisons on 8 GPUs.

Task recipes are adapted from Self-Distillation-AgentRL 35a44f5; our Qwen3
1.7B/4B/8B, TP2 and local veRL stack differ from its Qwen3.5 study. No claim of
identical paper results. --dry-run resolves Hydra without GPU/model loading.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
METHODS = {
    "grpo": "verl.trainer.main_ppo", "gigpo": "verl.trainer.main_ppo",
    "rlsd": "verl.trainer.main_rlsd", "sdar": "verl.trainer.main_sdar",
    "stepopsd": "verl.trainer.main_step_opsd", "agentopsd": "verl.trainer.main_opsd",
    "esopd": "verl.trainer.main_es_opd",
}
DEFAULT_METHODS = ("grpo", "sdar")  # Preserve the previously working pair.
MODELS = {"1p7b": "Qwen3-1.7B", "4b": "Qwen3-4B", "8b": "Qwen3-8B"}


def command(size, method, output, data_root, steps=100, stage="full", seed=0,
            esopd_profile="reference", data_split="official", scienceworld_audit=False):
    if size not in MODELS or method not in METHODS or stage not in {"smoke", "full"} or steps < 1:
        raise ValueError((size, method, stage, steps))
    smoke = stage == "smoke"
    from benchmark.scienceworld_esopd_recipe import PROFILES
    if esopd_profile not in PROFILES or data_split not in {"official", "pilot128"}:
        raise ValueError("Unknown ScienceWorld ESOPD recipe or split")
    if (esopd_profile != "reference" or data_split != "official" or scienceworld_audit) and method != "esopd":
        raise ValueError("ESOPD recovery options apply only to method=esopd")
    if data_split == "pilot128" and smoke:
        raise ValueError("Pilot selection requires the complete held-out 128 tasks, not smoke evaluation")
    folder = Path(data_root) / "scienceworld_agentgym"
    model = Path(os.getenv("MODELS_ROOT", "/gemini/space/sqs1/models")) / MODELS[size]
    options = {
        "algorithm.adv_estimator": "grpo", "algorithm.use_kl_in_reward": False,
        "data.train_files": str(folder / "train_disjoint.parquet"),
        "data.val_files": str(folder / ("test_first_8.parquet" if smoke else "test.parquet")),
        "data.train_batch_size": 8 if smoke else 16, "data.val_batch_size": 8 if smoke else 32,
        "data.max_prompt_length": 4096, "data.max_response_length": 512,
        "data.filter_overlong_prompts": True, "data.truncation": "left", "data.return_raw_chat": True,
        "+data.apply_chat_template_kwargs.enable_thinking": False,
        "actor_rollout_ref.model.path": str(model), "actor_rollout_ref.model.use_remove_padding": True,
        "actor_rollout_ref.model.enable_gradient_checkpointing": True,
        "actor_rollout_ref.actor.optim.lr": 1e-6,
        "actor_rollout_ref.actor.optim.lr_warmup_steps_ratio": 0.,
        "actor_rollout_ref.actor.optim.weight_decay": .01,
        "actor_rollout_ref.actor.optim.warmup_style": "constant",
        "actor_rollout_ref.actor.grad_clip": 1.,
        "actor_rollout_ref.actor.ppo_epochs": 1,
        "actor_rollout_ref.actor.clip_ratio_low": .2,
        "actor_rollout_ref.actor.clip_ratio_high": .2,
        "actor_rollout_ref.actor.clip_ratio_c": 3.,
        "actor_rollout_ref.actor.loss_agg_mode": "token-mean",
        "actor_rollout_ref.actor.ppo_mini_batch_size": 64,
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu": 1,
        "actor_rollout_ref.actor.use_kl_loss": True, "actor_rollout_ref.actor.kl_loss_coef": .01,
        "actor_rollout_ref.actor.kl_loss_type": "low_var_kl", "actor_rollout_ref.actor.entropy_coeff": .001,
        "actor_rollout_ref.actor.fsdp_config.param_offload": False,
        "actor_rollout_ref.actor.fsdp_config.optimizer_offload": False,
        "+actor_rollout_ref.actor.fsdp_config.model_dtype": "fp32",
        "actor_rollout_ref.actor.use_invalid_action_penalty": True,
        "actor_rollout_ref.actor.invalid_action_penalty_coef": .1,
        "actor_rollout_ref.rollout.name": "vllm", "actor_rollout_ref.rollout.tensor_model_parallel_size": 2,
        "actor_rollout_ref.rollout.n": 1,
        "actor_rollout_ref.rollout.dtype": "bfloat16",
        "actor_rollout_ref.rollout.temperature": 1.,
        "actor_rollout_ref.rollout.top_p": 1., "actor_rollout_ref.rollout.top_k": -1,
        "actor_rollout_ref.rollout.gpu_memory_utilization": .4,
        "actor_rollout_ref.rollout.enable_chunked_prefill": False,
        "actor_rollout_ref.rollout.enforce_eager": True, "actor_rollout_ref.rollout.free_cache_engine": True,
        "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu": 1,
        "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu": 1,
        "actor_rollout_ref.ref.fsdp_config.param_offload": True,
        "+actor_rollout_ref.ref.fsdp_config.model_dtype": "bf16",
        "actor_rollout_ref.rollout.val_kwargs.temperature": .4,
        "actor_rollout_ref.rollout.val_kwargs.do_sample": True,
        "actor_rollout_ref.rollout.val_kwargs.top_p": 1.,
        "actor_rollout_ref.rollout.val_kwargs.top_k": -1,
        "actor_rollout_ref.rollout.val_kwargs.n": 1,
        "env.env_name": "scienceworld", "env.seed": seed, "env.history_length": 2,
        "env.max_steps": 20, "env.rollout.n": 8,
        "env.resources_per_worker.num_cpus": .1,
        "+env.scienceworld.reward_mode": "score", "+env.scienceworld.java_options": "-Xmx512m",
        "trainer.n_gpus_per_node": 8, "trainer.nnodes": 1, "ray_init.num_cpus": 64,
        "trainer.critic_warmup": 0, "trainer.logger": ["console"],
        "trainer.project_name": "scienceworld_comparison", "trainer.experiment_name": Path(output).name,
        "trainer.total_training_steps": 1 if smoke else steps, "trainer.total_epochs": 1 if smoke else steps,
        "trainer.test_freq": 1 if smoke else 5, "trainer.val_before_train": True,
        "trainer.save_freq": 1 if smoke else 10, "trainer.max_actor_ckpt_to_keep": 2,
        "trainer.resume_mode": "disable", "trainer.default_local_dir": str(output),
        "+trainer.log_progress": True, "+trainer.report_episode_metrics": True,
        "++actor_rollout_ref.actor.checkpoint.serial_rank_saves": True,
    }
    if method == "gigpo":
        options.update({"algorithm.adv_estimator": "gigpo", "algorithm.gamma": .95,
            "algorithm.gigpo.step_advantage_w": 1., "algorithm.gigpo.mode": "mean_std_norm"})
    elif method == "rlsd":
        options.update({"+algorithm.rlsd.rlsd_lambda": .5, "+algorithm.rlsd.warmdown_steps": 100,
            "+algorithm.rlsd.clip_eps": .2, "+algorithm.rlsd.skills_dir": str(ROOT / "skills/scienceworld"),
            "+algorithm.rlsd.skill_all": False})
    elif method == "sdar":
        options.update({"+algorithm.sdar.sdar_coef": .01, "+algorithm.sdar.gate_beta": 5.,
            "+algorithm.sdar.skills_dir": str(ROOT / "skills/scienceworld"), "+algorithm.sdar.skill_all": False})
    elif method == "stepopsd":
        options.update({"+algorithm.step_opsd.mix_lambda": .2, "+algorithm.step_opsd.warmdown_steps": 50,
            "+algorithm.step_opsd.clip_eps": .2, "+algorithm.step_opsd.stale_refresh_steps": 10})
    elif method == "agentopsd":
        options.update({"+algorithm.opsd.v0_prior": .5, "+algorithm.opsd.belief_mult": True,
            "+algorithm.opsd.mult_lambda": .5, "+algorithm.opsd.mult_band": .2,
            "+algorithm.opsd.granularity": "turn", "+algorithm.opsd.signed": True,
            "+algorithm.opsd.belief_decay_gamma": .95, "+algorithm.opsd.warmdown_steps": -1,
            # ScienceWorld rewards include partial and negative scores. The
            # Bayesian success prior uses deduplicated strict episode outcomes.
            "+algorithm.opsd.group_prior_source": "episode_success",
            "+algorithm.opsd.skills_dir": str(ROOT / "skills/scienceworld"), "+algorithm.opsd.skill_all": False})
    elif method == "esopd":
        from es_opd.validation import configure_preset
        options.update({"algorithm.es_opd." + key: value
                        for key, value in configure_preset({}, "fkl_route_v2").items()})
        options.update({"algorithm.es_opd.skills_dir": str(ROOT / "skills/scienceworld"),
            "algorithm.es_opd.skill_all": False, "algorithm.es_opd.teacher_source": "skills",
            "algorithm.es_opd.reuse_distribution_forward": True,
            "algorithm.es_opd.policy_global_token_mean": True,
            "algorithm.es_opd.forward_micro_batch_size": 1})
        options.update({"algorithm.es_opd." + k: v for k, v in PROFILES[esopd_profile].items()})
        options["algorithm.es_opd.scienceworld_audit"] = scienceworld_audit
    if data_split == "pilot128":
        options["data.train_files"] = str(folder / "esopd_pilot_train.parquet")
        options["data.val_files"] = str(folder / "esopd_pilot_dev.parquet")
    return [sys.executable, "-m", METHODS[method]] + [
        k + "=" + json.dumps(v, separators=(",", ":")) for k, v in options.items()]


def resolve(cmd):
    from hydra import compose, initialize_config_dir
    with initialize_config_dir(config_dir=str(ROOT / "verl/trainer/config"), version_base=None):
        config = compose(config_name="es_opd" if cmd[2] == METHODS["esopd"] else "ppo_trainer", overrides=cmd[3:])
    if cmd[2] == METHODS["esopd"]:
        from es_opd.validation import validate_config
        validate_config(config)
    return config


def resume_run(run, cfg, cmd):
    """Require the published, complete training state; never silently restart."""
    from omegaconf import OmegaConf
    if cmd[2] != METHODS["stepopsd"]:
        raise ValueError("ScienceWorld --resume currently verifies StepOPSD only; other methods' auxiliary state needs a separate audit")
    step = int((run / "latest_checkpointed_iteration.txt").read_text().strip())
    if not 0 < step < cfg.trainer.total_training_steps:
        raise ValueError(f"Checkpoint step {step} cannot resume to this budget: {run}")
    checkpoint = run / f"global_step_{step}"
    world = cfg.trainer.n_gpus_per_node * cfg.trainer.nnodes
    required = [checkpoint / "data.pt"] + [
        checkpoint / "actor" / f"{kind}_world_size_{world}_rank_{rank}.pt"
        for kind in ("model", "optim", "extra_state") for rank in range(world)]
    if cfg.algorithm.get("step_opsd") and cmd[2] == METHODS["stepopsd"]:
        if step % cfg.algorithm.step_opsd.stale_refresh_steps:
            raise ValueError(f"StepOPSD resume checkpoint must be on its stale refresh boundary: {checkpoint}")
    missing = [str(p) for p in required if not p.is_file() or p.stat().st_size == 0]
    if missing:
        raise FileNotFoundError("Incomplete ScienceWorld checkpoint:\n" + "\n".join(missing))
    resumed = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    resumed.trainer.resume_mode = "resume_path"
    resumed.trainer.resume_from_path = str(checkpoint)
    overrides = [arg for arg in cmd[3:] if arg.split("=", 1)[0].lstrip("+") not in
                 {"trainer.resume_mode", "trainer.resume_from_path"}]
    command = cmd[:3] + overrides + ["trainer.resume_mode=resume_path",
        "trainer.resume_from_path=" + json.dumps(str(checkpoint))]
    print(f"[scienceworld] RESUME {run.name} from {checkpoint}; target={cfg.trainer.total_training_steps}", flush=True)
    return command, resumed


def pending_runs(output, commands, configs, append=False, resume=False):
    """Skip completed budgets; explicitly resume matching failed runs only."""
    from omegaconf import OmegaConf
    if resume and not append:
        raise ValueError("--resume requires --append")
    if output.exists() and not append:
        raise FileExistsError(f"Use a fresh output directory or --append: {output}")
    if output.exists() and not (output / "scienceworld_preflight.json").is_file():
        raise ValueError(f"Existing output has no ScienceWorld preflight evidence: {output}")
    pending = []
    for (method, cmd), cfg in zip(commands, configs):
        run = output / method
        if run.exists():
            required = ("completed.json", "resolved.yaml", "latest_checkpointed_iteration.txt")
            complete = all((run / name).is_file() for name in required) and not (run / "failed.json").exists()
            if not complete and not resume:
                raise FileExistsError(f"Unfinished or unverified run {run}; no files overwritten. Use a new output for a restart.")
            saved = OmegaConf.to_container(OmegaConf.load(run / "resolved.yaml"), resolve=True)
            current = OmegaConf.to_container(cfg, resolve=True)
            if saved != current:
                raise ValueError(f"Saved configuration differs in {run}; cannot skip model/data/seed/budget mismatch")
            if not complete:
                if (run / "completed.json").exists():
                    raise ValueError(f"Conflicting completed/failed evidence in {run}; inspect before resuming")
                if not (run / "failed.json").is_file():
                    raise ValueError(f"Unfinished run has no failure marker and may still be active: {run}")
                cmd, resumed = resume_run(run, cfg, cmd)
                pending.append((method, cmd, resumed))
                continue
            completed = json.loads((run / "completed.json").read_text())
            if completed.get("method") != method:
                raise ValueError(f"Wrong completed method in {run}")
            if (run / "latest_checkpointed_iteration.txt").read_text().strip() != str(cfg.trainer.total_training_steps):
                raise ValueError(f"Checkpoint marker does not match completed budget in {run}")
            print(f"[scienceworld] SKIP verified completed {method}: {run}", flush=True)
        else:
            pending.append((method, cmd, cfg))
    return pending


def verify_preflight(existing, current):
    """Additional methods must use the original IDs and simulator bytecode."""
    for key in ("data", "simulator_catalog_verified"):
        if existing.get(key) != current.get(key):
            raise ValueError(f"ScienceWorld preflight changed: {key}")
    if (existing.get("packages", {}).get("scienceworld") != current.get("packages", {}).get("scienceworld")
            or sorted(existing.get("jars", {}).values()) != sorted(current.get("jars", {}).values())):
        raise ValueError("ScienceWorld simulator version/JAR changed")


def stream_training(cmd, output, append_log=False):
    environment = dict(os.environ, PYTHONUNBUFFERED="1", CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7",
                       PYTHONPATH=str(ROOT), NO_PROXY="127.0.0.1,localhost", no_proxy="127.0.0.1,localhost")
    with (output / "train.log").open("a" if append_log else "w") as log:
        if append_log:
            log.write(f"\n[scienceworld] RESUME attempt {datetime.now(timezone.utc).isoformat()}\n")
            log.flush()
        process = subprocess.Popen(cmd, cwd=ROOT, env=environment, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, bufsize=1)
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
            raise RuntimeError(f"Training exited {status}; see {output / 'train.log'}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--methods", choices=METHODS, nargs="+", default=list(DEFAULT_METHODS))
    p.add_argument("--stage", choices=("smoke", "full"), default="full")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data-root", type=Path, default=Path(os.getenv("SCIENCEWORLD_DATA_ROOT", "/gemini/space/sqs1/datasets")))
    p.add_argument("--output-root", type=Path)
    p.add_argument("--append", action="store_true", help="Append missing methods; skip only matching completed runs")
    p.add_argument("--resume", action="store_true", help="With --append, restore failed StepOPSD from complete published checkpoints; unmarked unfinished runs are refused")
    p.add_argument("--dry-run", action="store_true")
    from benchmark.scienceworld_esopd_recipe import PROFILES
    p.add_argument("--esopd-profile", choices=PROFILES, default="reference")
    p.add_argument("--data-split", choices=("official", "pilot128"), default="official")
    p.add_argument("--scienceworld-audit", action="store_true")
    args = p.parse_args()
    if args.resume and not args.append:
        p.error("--resume requires --append")
    if len(args.methods) != len(set(args.methods)):
        p.error("Duplicate method names")
    output = args.output_root or ROOT / "checkpoints" / f"scienceworld_{args.model}_{args.stage}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{os.getpid()}"
    output = output.resolve()
    commands = [(method, command(args.model, method, output / method, args.data_root, args.steps, args.stage, args.seed,
                                 args.esopd_profile, args.data_split, args.scienceworld_audit)) for method in args.methods]
    configs = [resolve(cmd) for _, cmd in commands]
    if args.dry_run:
        planned = [(m, c) for m, c, _ in pending_runs(output, commands, configs, args.append, True)] if args.resume else commands
        for _, cmd in planned:
            print(shlex.join(cmd))
        return
    pending = pending_runs(output, commands, configs, args.append, args.resume)
    if not pending:
        print("[scienceworld] All requested methods already completed", flush=True)
        return
    from benchmark.scienceworld_data import prepare
    from benchmark.scienceworld_probe import probe
    from benchmark.scienceworld_io import file_sha256, write_json
    from benchmark.search_matrix import check_idle_allocation
    from omegaconf import OmegaConf
    prepare(args.data_root, eval_size="8" if args.stage == "smoke" else "all")
    pilot_manifest = None
    if args.data_split == "pilot128":
        from benchmark.scienceworld_esopd_recipe import prepare_pilot
        pilot_manifest = prepare_pilot(args.data_root)
    model = Path(os.getenv("MODELS_ROOT", "/gemini/space/sqs1/models")) / MODELS[args.model]
    config = json.loads((model / "config.json").read_text())
    if config.get("model_type") != "qwen3":
        raise ValueError(f"Expected a Qwen3 foundation model at {model}")
    import torch
    if torch.cuda.device_count() != 8 or any("H100" not in torch.cuda.get_device_name(i) for i in range(8)):
        raise RuntimeError("Use a fresh allocation with eight visible H100 GPUs")
    check_idle_allocation()
    # CPU/JVM check runs before loading any training model.
    evidence = probe(args.data_root)
    preflight_path = output / "scienceworld_preflight.json"
    if preflight_path.is_file():
        verify_preflight(json.loads(preflight_path.read_text()), evidence)
    else:
        output.mkdir(parents=True, exist_ok=True)
        write_json(preflight_path, evidence)
    if pilot_manifest is not None:
        write_json(output / "esopd_pilot.manifest.json", pilot_manifest)
    for method, cmd, cfg in pending:
        run = output / method
        resuming = cfg.trainer.resume_mode == "resume_path"
        if resuming:
            record = run / "resume_attempts" / f"{datetime.now(timezone.utc):%Y%m%d_%H%M%S_%f}_{os.getpid()}"
            record.mkdir(parents=True)
            if (run / "failed.json").exists():
                (run / "failed.json").rename(record / "previous_failed.json")
        else:
            run.mkdir()
            record = run
        OmegaConf.save(cfg, record / "resolved.yaml", resolve=True)
        if method == "esopd":
            OmegaConf.save(cfg, record / "es_opd_resolved.yaml", resolve=True)
        (record / "launch.sh").write_text("#!/usr/bin/env bash\nset -eo pipefail\ncd " + shlex.quote(str(ROOT)) + "\n" + shlex.join(cmd) + "\n")
        write_json(record / "launch.json", {"command": cmd, "reference_revision": "35a44f5c5647b1785ad23ddf0ffbd196b695bf86",
            "model": str(model), "method": method, "stage": args.stage,
            "steps": cfg.trainer.total_training_steps, "seed": args.seed,
            "recipe": "scienceworld_common_envelope_v1",
            "esopd_profile": args.esopd_profile if method == "esopd" else None,
            "data_split": args.data_split,
            "kind": "pilot" if args.data_split == "pilot128" else "training",
            "protocol": "scienceworld_holdout128_v1" if args.data_split == "pilot128" else "scienceworld_pinned",
            "git_commit": os.getenv("SCIENCEWORLD_CODE_REVISION") or None,
            "launcher_sha256": file_sha256(Path(__file__)), "time_utc": datetime.now(timezone.utc).isoformat()})
        print(f"[scienceworld] START {args.model}/{method}; log={run / 'train.log'}", flush=True)
        try:
            if resuming:
                stream_training(cmd, run, append_log=True)
            else:
                stream_training(cmd, run)
            if (run / "latest_checkpointed_iteration.txt").read_text().strip() != str(cfg.trainer.total_training_steps):
                raise RuntimeError(f"Trainer exited without the final checkpoint marker in {run}")
        except BaseException as exc:
            write_json(run / "failed.json", {"error": str(exc)})
            raise
        write_json(run / "completed.json", {"method": method, "completed_at_utc": datetime.now(timezone.utc).isoformat()})
        print(f"[scienceworld] COMPLETED {args.model}/{method}", flush=True)


if __name__ == "__main__":
    main()
