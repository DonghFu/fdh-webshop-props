"""Portable launch configuration for the existing verl-agent environment."""

import argparse
import importlib
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

from es_opd.validation import configure_preset, validate_config

ROOT = Path(__file__).resolve().parents[1]


def make_overrides(args, extra):
    search = args.env == "search"
    train_size = 8 if args.smoke else (128 if search else 16)
    val_size = 16 if args.smoke else (512 if search else 128)
    default_data = Path("/gemini/space/sqs1/datasets/searchR1_processed_direct") if search else ROOT / "data/es_opd/text"
    if getattr(args, "v2", False) and not search:
        default_data = ROOT / "data/es_opd" / ("text_v2_smoke" if args.smoke else "text_v2")
    values = {
        "data.train_files": os.getenv("TRAIN_DATA", str(default_data / "train.parquet")),
        "data.val_files": os.getenv("VAL_DATA", str(default_data / "test.parquet")),
        "data.train_batch_size": train_size, "data.val_batch_size": val_size,
        "data.max_prompt_length": 2048 if args.env == "alfworld" else 4096,
        "data.max_response_length": 512, "data.filter_overlong_prompts": True,
        "data.truncation": "left" if search else "error", "data.return_raw_chat": True,
        "actor_rollout_ref.model.path": args.model,
        "actor_rollout_ref.model.use_remove_padding": True,
        "actor_rollout_ref.model.enable_gradient_checkpointing": True,
        "actor_rollout_ref.actor.optim.lr": 1e-6,
        "actor_rollout_ref.actor.ppo_mini_batch_size": 64 if args.env == "webshop" else 256,
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu": 1,
        "actor_rollout_ref.actor.use_kl_loss": True,
        "actor_rollout_ref.actor.kl_loss_coef": .001 if search else .01,
        "actor_rollout_ref.actor.kl_loss_type": "low_var_kl",
        "actor_rollout_ref.actor.entropy_coeff": 0.0,
        "actor_rollout_ref.actor.fsdp_config.param_offload": False,
        "actor_rollout_ref.actor.fsdp_config.optimizer_offload": False,
        "actor_rollout_ref.actor.invalid_action_penalty_coef": .01 if search else .1,
        "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu": 1,
        "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu": 1,
        "actor_rollout_ref.ref.fsdp_config.param_offload": True,
        "actor_rollout_ref.rollout.tensor_model_parallel_size": 2,
        "actor_rollout_ref.rollout.gpu_memory_utilization": .5,
        "actor_rollout_ref.rollout.enable_chunked_prefill": False,
        "actor_rollout_ref.rollout.enforce_eager": True,
        "actor_rollout_ref.rollout.free_cache_engine": True,
        "actor_rollout_ref.rollout.val_kwargs.temperature": .4,
        "actor_rollout_ref.rollout.val_kwargs.do_sample": True,
        "algorithm.use_kl_in_reward": False,
        "algorithm.es_opd.skills_dir": str(ROOT / "skills" / args.env),
        "env.env_name": {"alfworld": "alfworld/AlfredTWEnv", "search": "search", "webshop": "Webshop"}[args.env],
        "env.seed": args.seed, "env.rollout.n": 8,
        "env.max_steps": 4 if search else (8 if args.smoke else (50 if args.env == "alfworld" else 15)),
        "env.resources_per_worker.num_cpus": .1,
        "trainer.critic_warmup": 0, "trainer.logger": ["console"],
        "trainer.project_name": "es_opd_" + args.env,
        "trainer.experiment_name": args.name,
        "trainer.n_gpus_per_node": 8, "trainer.nnodes": 1,
        "trainer.ray_wait_register_center_timeout": 600,
        "trainer.save_freq": 1 if args.smoke else 50,
        "trainer.test_freq": 1 if args.smoke else 5,
        "trainer.total_training_steps": 2 if args.smoke else 150,
        "trainer.total_epochs": 150,
        "trainer.val_before_train": not args.smoke,
        "trainer.default_local_dir": str(ROOT / "checkpoints" / args.name),
        "trainer.resume_mode": "auto" if args.resume else "disable",
    }
    if search:
        values["env.history_length"] = 4
        values["env.search.search_url"] = os.getenv("SEARCH_URL", "http://127.0.0.1:8000/retrieve")
    if getattr(args, "v2", False):
        if args.env != "alfworld":
            raise ValueError("--v2 currently validates the fixed-panel ALFWorld experiment only")
        values.update({
            "algorithm.es_opd.reuse_distribution_forward": True,
            "algorithm.es_opd.policy_global_token_mean": True,
            "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu": 4,
            "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu": 8,
            "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu": 8,
            "algorithm.es_opd.forward_micro_batch_size": 4,
            "env.alfworld.fixed_eval": True,
            "env.alfworld.eval_panel_seed": 1000,
            "actor_rollout_ref.rollout.val_kwargs.do_sample": False,
            "trainer.test_freq": 1 if args.smoke else 10,
            "trainer.save_freq": 1 if args.smoke else 10,
        })
    values.update({"algorithm.es_opd." + k: v for k, v in configure_preset({}, args.preset).items()})
    if args.preset == "fkl_route_8b_stable":
        if not getattr(args, "v2", False) or args.env != "alfworld" or Path(args.model).name != "Qwen3-8B":
            raise ValueError("fkl_route_8b_stable requires --v2 --env alfworld and a Qwen3-8B model")
        # The stock ALFWorld format flag also requires <think> tags, while
        # enable_thinking=false pre-fills an empty block. Penalizing that flag
        # punishes many otherwise successful actions. The environment already
        # scores invalid actions, so remove the duplicate format penalty.
        values["actor_rollout_ref.actor.use_invalid_action_penalty"] = False
        values["actor_rollout_ref.actor.entropy_coeff"] = .005
        # Entropy with gradients adds a full-vocabulary backward pass; retain
        # eight-way data parallelism and halve only the per-GPU microbatch.
        values["actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu"] = 2
        # Qwen3's documented non-thinking sampling settings. Keep the fixed
        # evaluation panel greedy so old and new curves use the same protocol.
        values["actor_rollout_ref.rollout.temperature"] = .7
        values["actor_rollout_ref.rollout.top_p"] = .8
        values["actor_rollout_ref.rollout.top_k"] = 20
    fork_from = getattr(args, "fork_from", None)
    if fork_from:
        if args.resume:
            raise ValueError("Choose --fork-from or --resume, not both")
        source = Path(fork_from).resolve()
        if not (source / "es_opd_state.json").is_file() or not (source / "actor").is_dir():
            raise FileNotFoundError(f"Not a complete ES-OPD checkpoint: {source}")
        step = int(source.name.removeprefix("global_step_")) if source.name.startswith("global_step_") else -1
        state = json.loads((source / "es_opd_state.json").read_text())
        if step < 1 or state.get("schedule", {}).get("step") != step:
            raise ValueError(f"Fork checkpoint has an invalid or mismatched training step: {source}")
        shards = [source / "actor" / f"{kind}_world_size_8_rank_{rank}.pt"
                  for kind in ("model", "optim", "extra_state") for rank in range(8)]
        missing = [str(path) for path in [source / "data.pt", *shards] if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Fork checkpoint is missing {len(missing)} training-state files; first: {missing[0]}")
        values.update({"trainer.resume_mode": "resume_path", "trainer.resume_from_path": str(source),
                       "algorithm.es_opd.allow_late_stage_fork": True})
    overrides = [k + "=" + json.dumps(v, ensure_ascii=False) for k, v in values.items()]
    if "qwen3" in args.model.lower():
        overrides.append("+data.apply_chat_template_kwargs.enable_thinking=false")
    for arg in extra:
        if "=" not in arg or arg.startswith("--"):
            raise ValueError(f"Unknown argument {arg!r}; extra arguments must be Hydra key=value overrides")
    return overrides + extra


def verify_fork_config(config, fork_from):
    """A checkpoint fork may change only its late-stage objective and output path."""
    from omegaconf import OmegaConf

    saved_path = Path(fork_from).resolve().parent / "es_opd_resolved.yaml"
    if not saved_path.is_file():
        raise FileNotFoundError(f"Fork source is missing its resolved config: {saved_path}")
    saved = OmegaConf.to_container(OmegaConf.load(saved_path), resolve=True)
    current = OmegaConf.to_container(config, resolve=True)
    for item in (saved, current):
        for key, default in (("successful_episodes_only", False), ("abort_on_collapse", False),
                             ("collapse_min_best", .5), ("collapse_max_current", .1),
                             ("collapse_patience", 2)):
            item["algorithm"]["es_opd"].setdefault(key, default)
        for key in ("default_local_dir", "experiment_name", "resume_mode", "resume_from_path"):
            item["trainer"].pop(key, None)
        for key in ("late_stage_mode", "late_stage_start", "late_stage_end", "allow_late_stage_fork"):
            item["algorithm"]["es_opd"].pop(key, None)
    if saved != current:
        different = sorted(k for k in set(saved) | set(current) if saved.get(k) != current.get(k))
        raise ValueError(f"Fork source differs beyond the late-stage method: {different}; "
                         "use the original model, data and training settings")


def preflight(config, env):
    failures = []
    for package in ("torch", "ray", "vllm", "transformers", "datasets", "flash_attn", "tensordict"):
        try:
            module = importlib.import_module(package)
            print(f"[environment] {package}: {getattr(module, '__version__', 'installed')}")
        except Exception as exc:
            failures.append(f"{package}: {exc}")
    try:
        import torch
        if not torch.cuda.is_available() or torch.cuda.device_count() != 8:
            failures.append(f"This launch expects 8 visible CUDA GPUs; detected {torch.cuda.device_count()}")
        else:
            print("[GPU]", ", ".join(torch.cuda.get_device_name(i) for i in range(8)))
    except ImportError:
        pass
    model = Path(config.actor_rollout_ref.model.path)
    if not (model / "config.json").is_file():
        failures.append(f"Local model not found: {model}; set MODEL_PATH or --model")
    if env == "alfworld" and not Path(os.environ["ALFWORLD_DATA"]).is_dir():
        failures.append(f"ALFWORLD_DATA not found: {os.environ['ALFWORLD_DATA']}")
    if not Path(config.algorithm.es_opd.skills_dir).is_dir():
        failures.append(f"Skill folder not found: {config.algorithm.es_opd.skills_dir}")
    if failures:
        raise RuntimeError("Preflight failed:\n  " + "\n  ".join(failures))
    print("[preflight] Imports, GPU count, model and skill paths passed. Environment rollout is checked by --smoke.")


def prepare_data(config, env):
    from datasets import Dataset

    owned_dirs = {ROOT / "data/es_opd" / name for name in ("text", "text_v2", "text_v2_smoke")}

    for split, path, size in (("train", config.data.train_files, config.data.train_batch_size),
                              ("test", config.data.val_files, config.data.val_batch_size)):
        path = Path(path)
        if path.exists():
            continue
        if env == "search" or path.parent not in owned_dirs:
            raise FileNotFoundError(f"Missing dataset {path}; provide TRAIN_DATA and VAL_DATA")
        # Identical text-only placeholder schema to examples.data_preprocess.prepare;
        # ALFWorld/WebShop environments provide the real task. No Geometry3k download.
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = [{"data_source": "text", "prompt": [{"role": "user", "content": ""}],
                 "ability": "agent", "extra_info": {"split": split, "index": i}} for i in range(size)]
        Dataset.from_list(rows).to_parquet(str(path))
        print(f"[data] Created {path}: {size} environment placeholders")
    # A smoke run must not leave a 16-row validation file for the 128-row full run.
    import pyarrow.parquet as pq
    for key, size in (("train_files", config.data.train_batch_size), ("val_files", config.data.val_batch_size)):
        path = Path(config.data[key])
        if pq.read_metadata(path).num_rows < size:
            if path.parent in owned_dirs and env != "search":
                split = "train" if key == "train_files" else "test"
                rows = [{"data_source": "text", "prompt": [{"role": "user", "content": ""}],
                         "ability": "agent", "extra_info": {"split": split, "index": i}} for i in range(size)]
                Dataset.from_list(rows).to_parquet(str(path))
            else:
                raise ValueError(f"{path} has fewer rows than its configured batch size ({size})")
    if config.env.alfworld.get("fixed_eval", False):
        count = pq.read_metadata(config.data.val_files).num_rows
        if count != config.data.val_batch_size:
            raise ValueError("Fixed ALFWorld panel requires exactly one validation batch; "
                             "unset VAL_DATA to use the dedicated v2 placeholder file")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", choices=["alfworld", "search", "webshop"], default="alfworld")
    parser.add_argument("--preset", default="full")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model", default=os.getenv("MODEL_PATH", "/gemini/space/sqs1/models/Qwen2.5-3B-Instruct"))
    parser.add_argument("--name")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--v2", action="store_true", help="Fixed ALFWorld validation, exact policy reduction, and shared student forward")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--fork-from", help="Fork a late-stage experiment from an existing route checkpoint")
    parser.add_argument("--print-command", action="store_true")
    parser.add_argument("--check", action="store_true", help="Preflight and prepare data without training")
    args, extra = parser.parse_known_args()
    model_name = Path(args.model).name.replace(".", "_")
    args.name = args.name or f"{args.env}_{model_name}_{args.preset}_s{args.seed}" + ("_v2" if args.v2 else "") + ("_smoke" if args.smoke else "")
    os.chdir(ROOT)
    os.environ["PYTHONPATH"] = str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")
    os.environ.setdefault("ALFWORLD_DATA", "/gemini/space/sqs1/datasets/alfworld")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    overrides = make_overrides(args, extra)
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    with initialize_config_dir(config_dir=str(ROOT / "verl/trainer/config"), version_base=None):
        config = compose(config_name="es_opd", overrides=overrides)
    validate_config(config)
    if args.fork_from:
        verify_fork_config(config, args.fork_from)
    command = [sys.executable, "-u", "-m", "verl.trainer.main_es_opd", *overrides]
    print(shlex.join(command), flush=True)
    if args.print_command:
        return
    preflight(config, args.env)
    prepare_data(config, args.env)
    if args.check:
        return
    out = Path(config.trainer.default_local_dir)
    if out.exists() and any(out.iterdir()) and config.trainer.resume_mode == "disable":
        raise FileExistsError(f"Run directory is nonempty: {out}; use --resume or a new --name")
    if args.fork_from and out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Fork destination must be empty: {out}; use a new --name")
    out.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(config, out / "es_opd_resolved.yaml", resolve=True)
    provenance = {"python": sys.executable, "root": str(ROOT), "command": command,
                  "conda_env": os.getenv("CONDA_DEFAULT_ENV"), "preset": args.preset}
    (out / "launch.json").write_text(json.dumps(provenance, indent=2, ensure_ascii=False))
    print(f"[log] Training stdout/stderr (including startup errors): {out / 'train.log'}", flush=True)
    print(f"[log] Completed-iteration metrics: {out / 'iteration_metrics.jsonl'}", flush=True)
    with (out / "train.log").open("a") as log:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            status = process.wait()
        except KeyboardInterrupt:
            process.terminate()
            process.wait()
            raise
    raise SystemExit(status)


if __name__ == "__main__":
    main()
